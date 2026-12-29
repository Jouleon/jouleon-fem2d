//! Direct solver for the symmetric sparse systems of the field formulations: complete
//! A = L·D·Lᵀ factorisation by nested dissection and the multifrontal method.
//!
//! Pure Rust, no dependency, no threads, deterministic. It serves the real symmetric positive
//! definite systems (Laplace, F2, F4, F5, F6) and, with the same code, the complex symmetric
//! systems K + jω·M of F3 (no conjugation anywhere).
//!
//! **Use.** The factor is a preconditioner of the conjugate-gradient solvers of
//! [`crate::sparse`] (`RealPrecond::Direct`, `ComplexPrecond::Direct`). With the complete factor
//! CG usually stops after one iteration, after two or three on badly conditioned systems. So every
//! solution still has to pass the residual test of the iterative solver, rounding errors of the
//! factorisation are corrected by it, and the incomplete factorisation IC(0) remains the way back when the complete one does not fit the
//! memory limit ([`MAX_FACTOR_BYTES`]) or meets a bad pivot.
//!
//! **Ordering.** The graph of the matrix is cut by a small vertex separator into two halves
//! without a common edge, each half again, down to [`LEAF_SIZE`] unknowns (nested dissection).
//! The separator starts as one level of a breadth-first search from a pseudo-peripheral vertex
//! and is then made smaller by moving single vertices, in the manner of Fiduccia and Mattheyses
//! but on the vertex separator (Ashcraft, Liu). Unknowns are eliminated halves first, separator last. For a 2D mesh with n
//! unknowns the factor has O(n·log n) entries and costs O(n^1.5) operations.
//!
//! **Factorisation.** Every separator and every leaf is one dense *front*: its pivots and the
//! *border*, the later unknowns coupled to it or to its halves. The tree of the dissection is
//! the assembly tree: a front is the sum of its matrix entries and of the Schur complements of
//! its children; its pivots are eliminated by a dense blocked L·D·Lᵀ kernel and the Schur
//! complement of the border goes to the parent. There is no pivoting: it is not needed for
//! positive definite matrices, and for complex symmetric matrices with a positive definite real
//! and imaginary part the element growth is bounded by a small constant (George, Ikramov,
//! Kucherov). The bound does not depend on the size of the imaginary part, so it also holds in the limit of a
//! semidefinite one, as jω·M_σ is where the conductivity is 0.
//!
//! The code was written for Jouleon from the publications below, not from an existing solver.
//!
//! References: A. George, "Nested dissection of a regular finite element mesh", SIAM J. Numer.
//! Anal. 10 (1973) 345–363; A. George, J. W. H. Liu, "An automatic nested dissection algorithm
//! for irregular finite element problems", SIAM J. Numer. Anal. 15 (1978) 1053–1069; A. George,
//! J. W. H. Liu, "An implementation of a pseudoperipheral node finder", ACM Trans. Math. Softw. 5
//! (1979) 284–295; C. M. Fiduccia, R. M. Mattheyses, "A linear-time heuristic for improving
//! network partitions", 19th Design Automation Conf. (1982) 175–181; C. Ashcraft, J. W. H. Liu,
//! "Applications of the Dulmage–Mendelsohn decomposition and network flow to graph bisection improvement",
//! SIAM J. Matrix Anal. Appl. 19 (1998) 325–354; I. S. Duff, J. K. Reid,
//! "The multifrontal solution of indefinite sparse symmetric linear equations", ACM Trans. Math.
//! Softw. 9 (1983) 302–325; J. W. H. Liu, "The multifrontal method for sparse matrix solution:
//! theory and practice", SIAM Rev. 34 (1992) 82–109; A. George, Kh. D. Ikramov, A. B. Kucherov,
//! "On the growth factor in Gaussian elimination for generalized Higham matrices", Numer. Linear
//! Algebra Appl. 9 (2002) 107–114.

use std::sync::Arc;

use jouleon_core::Result;

use crate::sparse::Scalar;

/// Largest number of unknowns of a leaf of the dissection (count).
const LEAF_SIZE: usize = 8;

/// Work of one refinement pass of a separator as a multiple of the couplings of the set that it
/// cuts (count). Passes on 2D meshes stay below it; it keeps the ordering linear for patterns with
/// large separators or unknowns that are coupled to very many others.
const REFINE_WORK: usize = 32;

/// Columns eliminated together in the dense kernel (count).
const BLOCK: usize = 32;

/// Memory limit of the values of one factorisation in bytes: the factor and the largest working
/// storage at the same time. Above it the caller stays with the iterative solver. A mesh with
/// 200 000 unknowns needs about 60 entries per unknown (100 MB real, 200 MB complex), slowly
/// growing with the mesh.
#[cfg(not(any(target_os = "android", target_family = "wasm")))]
pub(crate) const MAX_FACTOR_BYTES: usize = 256 << 20;
/// Memory limit of the values of one factorisation in bytes; less than on the desktop, as phones and the
/// browser give an application less memory (about 100 000 real unknowns).
#[cfg(any(target_os = "android", target_family = "wasm"))]
pub(crate) const MAX_FACTOR_BYTES: usize = 48 << 20;

/// No parent (root of the assembly tree).
const NONE: usize = usize::MAX;

/// One dense front: the pivots `first..first + pivots` and the border, all as positions in the
/// elimination order.
#[derive(Debug, Clone, PartialEq)]
struct Front {
    first: usize,
    pivots: usize,
    /// Range of the border in [`Analysis::borders`] (ascending positions > the pivots).
    border: std::ops::Range<usize>,
    /// Number of child fronts (they are the last ones on the stack of Schur complements).
    children: usize,
    /// Start of the front's columns in the factor.
    offset: usize,
}

impl Front {
    fn size(&self) -> usize {
        self.pivots + self.border.len()
    }

    /// Multiply-add operations of the elimination (count): Σ (remaining size)²/2.
    fn work(&self) -> f64 {
        let size = self.size();
        (0..self.pivots)
            .map(|j| 0.5 * ((size - j) as f64).powi(2))
            .sum()
    }
}

/// Elimination order and structure of the factor of one matrix pattern. It holds no values, so
/// one analysis serves all matrices with this pattern (time steps, Newton steps, frequencies).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Analysis {
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    /// Unknown at every position of the elimination order.
    order: Vec<usize>,
    /// Position of every unknown.
    position: Vec<usize>,
    /// Children before parents.
    fronts: Vec<Front>,
    borders: Vec<usize>,
    /// Stored entries of the factor (count).
    entries: usize,
    /// Entries of the largest front (count).
    front_entries: usize,
    /// Largest number of entries of the Schur complements that wait for their parents (count).
    stack_entries: usize,
    /// Multiply-add operations of the factorisation (count).
    work: f64,
}

impl Analysis {
    /// Analyses the pattern (`row_ptr`, `cols`) in CSR form with ascending columns per row;
    /// `None` when it is not symmetric or the factorisation is beyond the address space.
    pub(crate) fn new(row_ptr: &[usize], cols: &[usize]) -> Option<Self> {
        if !is_symmetric(row_ptr, cols) {
            return None;
        }
        let n = row_ptr.len() - 1;
        let tree = Dissection::run(row_ptr, cols);
        let mut order = Vec::with_capacity(n);
        let mut position = vec![0; n];
        let mut fronts = Vec::with_capacity(tree.len());
        let mut borders: Vec<usize> = Vec::new();
        // Parents were created before their children, so the reverse creation order visits
        // children first; a postorder keeps every subtree contiguous.
        let mut child_lists: Vec<Vec<usize>> = vec![Vec::new(); tree.len()];
        let mut stack = Vec::new();
        for (k, node) in tree.iter().enumerate() {
            match node.parent {
                NONE => stack.push((k, false)),
                p => child_lists[p].push(k),
            }
        }
        while let Some((k, children_done)) = stack.pop() {
            if !children_done {
                stack.push((k, true));
                stack.extend(child_lists[k].iter().map(|&c| (c, false)));
                continue;
            }
            let first = order.len();
            for &v in &tree[k].pivots {
                position[v] = order.len();
                order.push(v);
            }
            fronts.push(Front {
                first,
                pivots: tree[k].pivots.len(),
                border: 0..0,
                children: child_lists[k].len(),
                offset: 0,
            });
        }
        // Fronts of the finished subtrees whose parent is not finished yet.
        let mut open: Vec<usize> = Vec::new();
        let mut mark = vec![NONE; n];
        let (mut entries, mut work) = (0_usize, 0.0);
        let (mut front_entries, mut stack, mut stack_entries) = (0, 0_usize, 0);
        for f in 0..fronts.len() {
            let (first, pivots, children) = (fronts[f].first, fronts[f].pivots, fronts[f].children);
            let end = first + pivots;
            let start = borders.len();
            let mut add = |p: usize, borders: &mut Vec<usize>| {
                if p >= end && mark[p] != f {
                    mark[p] = f;
                    borders.push(p);
                }
            };
            for c in open.split_off(open.len() - children) {
                stack -= square(fronts[c].border.len());
                for k in fronts[c].border.clone() {
                    add(borders[k], &mut borders);
                }
            }
            for &v in &order[first..end] {
                for &j in &cols[row_ptr[v]..row_ptr[v + 1]] {
                    add(position[j], &mut borders);
                }
            }
            borders[start..].sort_unstable();
            let front = &mut fronts[f];
            front.border = start..borders.len();
            front.offset = entries;
            let size = front.size();
            entries = entries.saturating_add(size.saturating_mul(pivots));
            front_entries = front_entries.max(square(size));
            stack = stack.checked_add(square(front.border.len()))?;
            stack_entries = stack_entries.max(stack);
            work += front.work();
            open.push(f);
        }
        Some(Self {
            row_ptr: row_ptr.to_vec(),
            cols: cols.to_vec(),
            order,
            position,
            fronts,
            borders,
            entries,
            front_entries,
            stack_entries,
            work,
        })
    }

    /// The analysis in `cache` when it belongs to this pattern, else a new one (stored there).
    pub(crate) fn cached(
        cache: &mut Option<Arc<Analysis>>,
        row_ptr: &[usize],
        cols: &[usize],
    ) -> Option<Arc<Analysis>> {
        if !cache
            .as_ref()
            .is_some_and(|a| a.row_ptr == row_ptr && a.cols == cols)
        {
            *cache = Self::new(row_ptr, cols).map(Arc::new);
        }
        cache.clone()
    }

    /// Memory of a factorisation with values of type `T` in bytes: the factor, the largest front
    /// and the waiting Schur complements.
    pub(crate) fn bytes<T>(&self) -> usize {
        self.entries
            .saturating_add(self.front_entries)
            .saturating_add(self.stack_entries)
            .saturating_mul(std::mem::size_of::<T>())
    }
}

/// n², at most `usize::MAX` (32-bit targets).
fn square(n: usize) -> usize {
    n.saturating_mul(n)
}

/// Whether every stored place (i, j) has its counterpart (j, i). Walking through the rows in
/// order meets the counterparts of row j in ascending order, so one pointer per row is enough.
fn is_symmetric(row_ptr: &[usize], cols: &[usize]) -> bool {
    let mut next = row_ptr.to_vec();
    (0..row_ptr.len() - 1).all(|i| {
        cols[row_ptr[i]..row_ptr[i + 1]].iter().all(|&j| {
            let k = next[j];
            next[j] += 1;
            k < row_ptr[j + 1] && cols[k] == i
        })
    })
}

/// Part of the separator tree: the unknowns eliminated together.
#[derive(Debug)]
struct Node {
    pivots: Vec<usize>,
    parent: usize,
}

/// Side of an unknown while a set is being cut.
const LOW: u8 = 0;
const HIGH: u8 = 1;
const CUT: u8 = 2;

/// Working storage of the nested dissection.
struct Dissection<'a> {
    row_ptr: &'a [usize],
    cols: &'a [usize],
    /// Set that an unknown belongs to (sets get increasing numbers).
    set: Vec<usize>,
    /// Stamp of the last search that reached an unknown.
    seen: Vec<usize>,
    stamp: usize,
    side: Vec<u8>,
    /// Stamp of the last refinement pass that moved an unknown out of the separator.
    moved: Vec<usize>,
}

impl Dissection<'_> {
    /// Separator tree of the graph; parents come before their children.
    fn run(row_ptr: &[usize], cols: &[usize]) -> Vec<Node> {
        let n = row_ptr.len() - 1;
        let mut d = Dissection {
            row_ptr,
            cols,
            set: vec![0; n],
            seen: vec![0; n],
            stamp: 0,
            side: vec![LOW; n],
            moved: vec![0; n],
        };
        let mut nodes = Vec::new();
        let mut todo = vec![((0..n).collect::<Vec<usize>>(), NONE)];
        let mut set_id = 0;
        while let Some((vertices, parent)) = todo.pop() {
            if vertices.is_empty() {
                continue;
            }
            if vertices.len() <= LEAF_SIZE {
                nodes.push(Node {
                    pivots: vertices,
                    parent,
                });
                continue;
            }
            set_id += 1;
            for &v in &vertices {
                d.set[v] = set_id;
            }
            let search = d.levels(vertices[0], set_id);
            if search.0.len() < vertices.len() {
                let parts = d.components(&vertices, set_id);
                todo.extend(parts.into_iter().map(|p| (p, parent)));
                continue;
            }
            d.cut(search, set_id);
            let take = |s: u8| -> Vec<usize> {
                vertices
                    .iter()
                    .copied()
                    .filter(|&v| d.side[v] == s)
                    .collect()
            };
            let (low, high) = (take(LOW), take(HIGH));
            if low.is_empty() || high.is_empty() {
                // No useful cut (dense coupling): one dense front.
                nodes.push(Node {
                    pivots: vertices,
                    parent,
                });
                continue;
            }
            let me = nodes.len();
            nodes.push(Node {
                pivots: take(CUT),
                parent,
            });
            todo.push((low, me));
            todo.push((high, me));
        }
        nodes
    }

    /// Neighbours of `v`, `v` itself included when stored.
    fn neighbours(&self, v: usize) -> &[usize] {
        &self.cols[self.row_ptr[v]..self.row_ptr[v + 1]]
    }

    /// Breadth-first search in set `id` from `root`: the reached unknowns in the order of the
    /// search, and the start of every level in it (with the end as the last entry).
    fn levels(&mut self, root: usize, id: usize) -> (Vec<usize>, Vec<usize>) {
        self.stamp += 1;
        let mut reached = vec![root];
        self.seen[root] = self.stamp;
        let mut starts = vec![0];
        let mut from = 0;
        while from < reached.len() {
            let to = reached.len();
            for k in from..to {
                for &w in &self.cols[self.row_ptr[reached[k]]..self.row_ptr[reached[k] + 1]] {
                    if self.set[w] == id && self.seen[w] != self.stamp {
                        self.seen[w] = self.stamp;
                        reached.push(w);
                    }
                }
            }
            starts.push(to);
            from = to;
        }
        (reached, starts)
    }

    /// Connected components of the set `id` = `vertices`; small ones are collected in groups of
    /// up to [`LEAF_SIZE`] unknowns.
    fn components(&mut self, vertices: &[usize], id: usize) -> Vec<Vec<usize>> {
        let before = self.stamp;
        let mut parts = Vec::new();
        let mut group = Vec::new();
        for &v in vertices {
            if self.seen[v] > before {
                continue;
            }
            let (part, _) = self.levels(v, id);
            if part.len() + group.len() <= LEAF_SIZE {
                group.extend(part);
            } else {
                parts.push(part);
            }
        }
        if !group.is_empty() {
            parts.push(group);
        }
        parts
    }

    /// Cuts the connected set `id`, given one breadth-first search ([`Self::levels`]) through
    /// it: afterwards `side` is LOW, HIGH or CUT for its unknowns and no edge joins LOW and
    /// HIGH.
    fn cut(&mut self, search: (Vec<usize>, Vec<usize>), id: usize) {
        // Pseudo-peripheral start: go to the far end while the search gets deeper.
        let (mut reached, mut starts) = search;
        for _ in 0..4 {
            let last = &reached[starts[starts.len() - 2]..];
            let degree = |v: usize| self.row_ptr[v + 1] - self.row_ptr[v];
            let Some(&far) = last.iter().min_by_key(|&&v| (degree(v), v)) else {
                break;
            };
            let next = self.levels(far, id);
            let deeper = next.1.len() > starts.len();
            (reached, starts) = next;
            if !deeper {
                break;
            }
        }
        // The level with the smallest size for the product of the halves it separates.
        let total = reached.len();
        let ratio = |m: usize| {
            let (low, high) = (starts[m], total - starts[m + 1]);
            (starts[m + 1] - starts[m]) as f64 / (low as f64 * high as f64)
        };
        let level = (1..starts.len() - 1).min_by(|&a, &b| ratio(a).total_cmp(&ratio(b)));
        let Some(level) = level.filter(|&m| starts[m + 1] < total) else {
            for &v in &reached {
                self.side[v] = CUT;
            }
            return;
        };
        for (k, &v) in reached.iter().enumerate() {
            self.side[v] = if k < starts[level] {
                LOW
            } else if k < starts[level + 1] {
                CUT
            } else {
                HIGH
            };
        }
        let mut separator = reached[starts[level]..starts[level + 1]].to_vec();
        let mut weight = [starts[level], total - starts[level + 1]];
        let couplings: usize = reached.iter().map(|&v| self.neighbours(v).len()).sum();
        for _ in 0..4 {
            if !self.refine(&mut separator, &mut weight, id, REFINE_WORK * couplings) {
                break;
            }
        }
    }

    /// One refinement pass: moves separator unknowns to one side, which pulls their neighbours
    /// on the other side into the separator, and keeps the best state seen. `weight` holds the
    /// sizes of LOW and HIGH. Ends after looking at `max_work` couplings. Returns whether the
    /// separator became smaller.
    fn refine(
        &mut self,
        separator: &mut Vec<usize>,
        weight: &mut [usize; 2],
        id: usize,
        max_work: usize,
    ) -> bool {
        let mut looked_at = 0;
        self.stamp += 1;
        let pass = self.stamp;
        let total = separator.len() + weight[0] + weight[1];
        let limit = (total * 3 / 5).max(weight[0].max(weight[1]));
        let start_size = separator.len();
        // (size, imbalance) of the best state and the number of changes that lead to it.
        let mut best = (start_size, weight[0].abs_diff(weight[1]), 0);
        let mut log: Vec<(usize, u8, u8)> = Vec::new();
        let patience = 20 + start_size / 4;
        let mut since_best = 0;
        while since_best < patience && looked_at < max_work {
            let mut choice: Option<(usize, usize, usize, u8)> = None;
            for (k, &v) in separator.iter().enumerate() {
                if self.moved[v] == pass {
                    continue;
                }
                let mut on = [0_usize; 2];
                looked_at += self.neighbours(v).len();
                for &w in self.neighbours(v) {
                    if self.set[w] == id && self.side[w] != CUT {
                        on[self.side[w] as usize] += 1;
                    }
                }
                for to in [LOW, HIGH] {
                    let pulled = on[1 - to as usize];
                    let w_to = weight[to as usize] + 1;
                    if w_to > limit {
                        continue;
                    }
                    if choice.is_none_or(|(p, w, _, _)| (pulled, w_to) < (p, w)) {
                        choice = Some((pulled, w_to, k, to));
                    }
                }
            }
            let Some((_, _, k, to)) = choice else {
                break;
            };
            let v = separator.swap_remove(k);
            self.side[v] = to;
            self.moved[v] = pass;
            weight[to as usize] += 1;
            log.push((v, CUT, to));
            let other = 1 - to;
            for e in self.row_ptr[v]..self.row_ptr[v + 1] {
                let w = self.cols[e];
                if self.set[w] == id && self.side[w] == other {
                    self.side[w] = CUT;
                    weight[other as usize] -= 1;
                    separator.push(w);
                    log.push((w, other, CUT));
                }
            }
            let state = (separator.len(), weight[0].abs_diff(weight[1]));
            if state < (best.0, best.1) {
                best = (state.0, state.1, log.len());
                since_best = 0;
            } else {
                since_best += 1;
            }
        }
        for (v, from, to) in log.drain(best.2..).rev() {
            for (s, add) in [(to, false), (from, true)] {
                if s != CUT {
                    let w = &mut weight[s as usize];
                    *w = if add { *w + 1 } else { *w - 1 };
                }
            }
            self.side[v] = from;
            if from == CUT {
                separator.push(v);
            }
        }
        separator.retain(|&v| self.side[v] == CUT);
        separator.sort_unstable();
        separator.dedup();
        best.0 < start_size
    }
}

/// Complete factor A = L·D·Lᵀ of one matrix (unit lower triangular L in the elimination order
/// of the analysis).
#[derive(Debug, Clone)]
pub(crate) struct Factor<T> {
    analysis: Arc<Analysis>,
    /// Columns of all fronts, column-major with the front size as the stride; the diagonal
    /// holds D, the part above it is unused.
    values: Vec<T>,
    /// Largest front size (length of the work vector of [`Factor::apply`]).
    largest: usize,
}

impl<T: Scalar> Factor<T> {
    /// Factorises the matrix with the pattern of `analysis` and the entry `value(k)` at the
    /// k-th stored place. `report` is called at most 50 times with the fraction
    /// done in [0, 1] and the number of the call (from 1) and can end the factorisation with an
    /// error (cancel).
    ///
    /// Returns `None` when a pivot is not usable ([`Scalar::pivot_definite`]); the caller then uses an
    /// iterative method.
    pub(crate) fn new(
        analysis: &Arc<Analysis>,
        value: impl Fn(usize) -> T,
        report: &mut dyn FnMut(f64, usize) -> Result<()>,
    ) -> Result<Option<Self>> {
        let a = &**analysis;
        let largest = a.fronts.iter().map(Front::size).max().unwrap_or(0);
        let mut values = vec![T::ZERO; a.entries];
        let mut dense: Vec<T> = Vec::with_capacity(a.front_entries);
        // Schur complements (lower triangle, column-major, square storage) of the finished
        // subtrees, the latest one on top, and the fronts they belong to.
        let mut schur: Vec<T> = Vec::with_capacity(a.stack_entries);
        let mut open: Vec<usize> = Vec::new();
        // Place in the current front of the positions of its pivots and border.
        let mut local = vec![0; a.order.len()];
        let mut magnitude: Vec<f64> = Vec::new();
        let (mut done, mut told, mut calls) = (0.0, 0.0, 0);
        for (index, f) in a.fronts.iter().enumerate() {
            let size = f.size();
            let border = &a.borders[f.border.clone()];
            dense.clear();
            dense.resize(size * size, T::ZERO);
            for (k, &p) in border.iter().enumerate() {
                local[p] = f.pivots + k;
            }
            for k in 0..f.pivots {
                local[f.first + k] = k;
            }
            magnitude.clear();
            for j in 0..f.pivots {
                let v = a.order[f.first + j];
                let mut diagonal = 0.0;
                for (k, &col) in
                    (a.row_ptr[v]..a.row_ptr[v + 1]).zip(&a.cols[a.row_ptr[v]..a.row_ptr[v + 1]])
                {
                    let p = a.position[col];
                    if p < f.first + j {
                        continue;
                    }
                    let x = value(k);
                    if p == f.first + j {
                        diagonal = x.magnitude();
                    }
                    let at = &mut dense[j * size + local[p]];
                    *at = *at + x;
                }
                magnitude.push(diagonal);
            }
            for c in open.split_off(open.len() - f.children).into_iter().rev() {
                let child = &a.borders[a.fronts[c].border.clone()];
                let m = child.len();
                let base = schur.len() - m * m;
                // The border of a child lies in the pivots and the border of its parent.
                for (j, &pj) in child.iter().enumerate() {
                    let column = &mut dense[local[pj] * size..][..size];
                    let from = &schur[base + j * m..][..m];
                    for (&pi, &x) in child[j..].iter().zip(&from[j..]) {
                        let at = &mut column[local[pi]];
                        *at = *at + x;
                    }
                }
                schur.truncate(base);
            }
            if !eliminate(&mut dense, size, f.pivots, &magnitude) {
                return Ok(None);
            }
            values[f.offset..f.offset + size * f.pivots].copy_from_slice(&dense[..size * f.pivots]);
            for j in f.pivots..size {
                schur.extend_from_slice(&dense[j * size + f.pivots..(j + 1) * size]);
            }
            open.push(index);
            done += f.work();
            if done >= told + 0.02 * a.work {
                told = done;
                calls += 1;
                report((done / a.work).min(1.0), calls)?;
            }
        }
        Ok(Some(Self {
            analysis: analysis.clone(),
            values,
            largest,
        }))
    }

    /// x ← (L·D·Lᵀ)⁻¹·x in place (numbering of the matrix, not of the elimination).
    pub(crate) fn apply(&self, x: &mut [T]) {
        let a = &*self.analysis;
        let mut y: Vec<T> = a.order.iter().map(|&v| x[v]).collect();
        let mut work = vec![T::ZERO; self.largest];
        for f in &a.fronts {
            let size = f.size();
            let border = &a.borders[f.border.clone()];
            let (pivot, rest) = work[..size].split_at_mut(f.pivots);
            pivot.copy_from_slice(&y[f.first..f.first + f.pivots]);
            rest.fill(T::ZERO);
            for j in 0..f.pivots {
                let v = work[j];
                let column = &self.values[f.offset + j * size..][..size];
                subtract_scaled(&mut work[j + 1..size], &column[j + 1..], v);
            }
            y[f.first..f.first + f.pivots].copy_from_slice(&work[..f.pivots]);
            for (&p, &v) in border.iter().zip(&work[f.pivots..size]) {
                y[p] = y[p] + v;
            }
        }
        for f in a.fronts.iter().rev() {
            let size = f.size();
            let border = &a.borders[f.border.clone()];
            for (w, &p) in work[f.pivots..size].iter_mut().zip(border) {
                *w = y[p];
            }
            for j in (0..f.pivots).rev() {
                let column = &self.values[f.offset + j * size..][..size];
                work[j] =
                    y[f.first + j] / column[j] - product(&column[j + 1..], &work[j + 1..size]);
            }
            y[f.first..f.first + f.pivots].copy_from_slice(&work[..f.pivots]);
        }
        for (&v, &value) in a.order.iter().zip(&y) {
            x[v] = value;
        }
    }
}

/// y ← y − c·x.
fn subtract_scaled<T: Scalar>(y: &mut [T], x: &[T], c: T) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y = *y - c * x;
    }
}

/// Σ x_i·y_i, summed in four interleaved partial sums (lets the compiler use vector registers).
fn product<T: Scalar>(x: &[T], y: &[T]) -> T {
    let (x4, x_rest) = x.as_chunks::<4>();
    let (y4, y_rest) = y.as_chunks::<4>();
    let mut s = [T::ZERO; 4];
    for (a, b) in x4.iter().zip(y4) {
        for k in 0..4 {
            s[k] = s[k] + a[k] * b[k];
        }
    }
    let rest = x_rest
        .iter()
        .zip(y_rest)
        .fold(T::ZERO, |t, (&a, &b)| t + a * b);
    (s[0] + s[1]) + (s[2] + s[3]) + rest
}

/// Eliminates the first `pivots` unknowns of the dense symmetric matrix `m` (`size`×`size`,
/// column-major, lower triangle): afterwards the first `pivots` columns hold L with D on the
/// diagonal and the rest the Schur complement. `magnitude` is |a_jj| of the matrix before any
/// elimination. Returns false when a pivot is not usable.
fn eliminate<T: Scalar>(m: &mut [T], size: usize, pivots: usize, magnitude: &[f64]) -> bool {
    let mut from = 0;
    while from < pivots {
        let to = (from + BLOCK).min(pivots);
        // The block itself, column by column.
        for j in from..to {
            let (left, right) = m.split_at_mut(j * size);
            let column = &mut right[..size];
            for k in from..j {
                let source = &left[k * size..][..size];
                let c = source[j] * source[k];
                subtract_scaled(&mut column[j..], &source[j..], c);
            }
            // Below the diagonal the column still holds L·D of this pivot until here.
            let d = column[j];
            if !d.pivot_definite(magnitude[j]) {
                return false;
            }
            for v in &mut column[j + 1..] {
                *v = *v / d;
            }
        }
        // All later columns, four columns of the block at a time.
        let (block, later) = m.split_at_mut(to * size);
        let block = &block[from * size..];
        for j in to..size {
            let target = &mut later[(j - to) * size..][j..size];
            let mut k = 0;
            let width = to - from;
            let factor = |k: usize| block[k * size + j] * block[k * size + from + k];
            let part = |k: usize| &block[k * size + j..(k + 1) * size];
            while k + 4 <= width {
                let c = [factor(k), factor(k + 1), factor(k + 2), factor(k + 3)];
                let (s0, s1, s2, s3) = (part(k), part(k + 1), part(k + 2), part(k + 3));
                for ((((t, &a), &b), &c2), &d) in target.iter_mut().zip(s0).zip(s1).zip(s2).zip(s3)
                {
                    *t = *t - ((a * c[0] + b * c[1]) + (c2 * c[2] + d * c[3]));
                }
                k += 4;
            }
            while k < width {
                subtract_scaled(target, part(k), factor(k));
                k += 1;
            }
        }
        from = to;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use jouleon_core::Error;
    use num_complex::Complex64;
    use proptest::prelude::*;

    /// Matrix in CSR form from its entries (row, column) → value.
    struct Csr<T> {
        row_ptr: Vec<usize>,
        cols: Vec<usize>,
        vals: Vec<T>,
    }

    /// Symmetric matrix from a list of edges with their coupling −w; the diagonal is the sum of
    /// the couplings plus `shift`: strictly diagonally dominant, so positive definite.
    fn from_edges<T: Scalar>(n: usize, edges: &[(usize, usize, T)], shift: T) -> Csr<T> {
        let mut rows = vec![std::collections::BTreeMap::new(); n];
        for (i, row) in rows.iter_mut().enumerate() {
            row.insert(i, shift);
        }
        for &(i, j, w) in edges.iter().filter(|e| e.0 != e.1) {
            for (a, b) in [(i, j), (j, i)] {
                let off = rows[a].entry(b).or_insert(T::ZERO);
                *off = *off - w;
                let d = rows[a].entry(a).or_insert(T::ZERO);
                *d = *d + w;
            }
        }
        let mut m = Csr {
            row_ptr: vec![0],
            cols: Vec::new(),
            vals: Vec::new(),
        };
        for row in rows {
            for (j, v) in row {
                m.cols.push(j);
                m.vals.push(v);
            }
            m.row_ptr.push(m.cols.len());
        }
        m
    }

    impl<T: Scalar> Csr<T> {
        fn mul(&self, x: &[T]) -> Vec<T> {
            (0..x.len())
                .map(|i| {
                    (self.row_ptr[i]..self.row_ptr[i + 1])
                        .fold(T::ZERO, |s, k| s + self.vals[k] * x[self.cols[k]])
                })
                .collect()
        }

        fn factor(&self) -> Option<Factor<T>> {
            let a = Arc::new(Analysis::new(&self.row_ptr, &self.cols).unwrap());
            Factor::new(&a, |k| self.vals[k], &mut |_, _| Ok(())).unwrap()
        }

        /// Largest error of the solution for the exact vector `x`, relative to max |x|.
        fn error(&self, x: &[T]) -> f64 {
            let mut y = self.mul(x);
            self.factor().expect("factor").apply(&mut y);
            let size = x.iter().fold(0.0_f64, |m, v| m.max(v.magnitude()));
            y.iter()
                .zip(x)
                .fold(0.0_f64, |m, (&a, &b)| m.max((a - b).magnitude()))
                / size
        }
    }

    /// Edges of an m×m grid with one diagonal per cell (the graph of a P1 mesh).
    fn grid_edges(m: usize) -> Vec<(usize, usize)> {
        let at = |i: usize, j: usize| i * m + j;
        let mut e = Vec::new();
        for i in 0..m {
            for j in 0..m {
                if i + 1 < m {
                    e.push((at(i, j), at(i + 1, j)));
                }
                if j + 1 < m {
                    e.push((at(i, j), at(i, j + 1)));
                }
                if i + 1 < m && j + 1 < m {
                    e.push((at(i, j), at(i + 1, j + 1)));
                }
            }
        }
        e
    }

    /// Coefficient of edge `k`: 1 or 1/2000 in blocks (iron next to air).
    fn contrast(k: usize) -> f64 {
        if (k / 40).is_multiple_of(2) {
            1.0
        } else {
            5e-4
        }
    }

    #[test]
    fn chain_has_the_closed_form_solution() {
        // tridiag(−1, 2, −1)·x = 1 with x_i = i·(n + 1 − i)/2 (second difference of a
        // quadratic). The matrix has the unit row sum at both ends only.
        let n = 1000;
        let mut m = from_edges(n, &(1..n).map(|i| (i - 1, i, 1.0)).collect::<Vec<_>>(), 0.0);
        for (i, k) in [(0, 0), (n - 1, m.vals.len() - 1)] {
            assert_eq!(m.cols[k], i);
            m.vals[k] = 2.0;
        }
        let mut x = vec![1.0; n];
        m.factor().unwrap().apply(&mut x);
        for (k, v) in x.iter().enumerate() {
            let i = (k + 1) as f64;
            let exact = i * ((n + 1) as f64 - i) / 2.0;
            assert!((v - exact).abs() < 1e-9 * exact, "{k}: {v} vs {exact}");
        }
    }

    #[test]
    fn grid_with_material_contrast_is_solved_exactly() {
        let m = 60;
        let edges: Vec<_> = grid_edges(m)
            .into_iter()
            .enumerate()
            .map(|(k, (i, j))| (i, j, contrast(k)))
            .collect();
        let a = from_edges(m * m, &edges, 1e-6);
        let x: Vec<f64> = (0..m * m).map(|i| 1.0 + (i % 7) as f64).collect();
        // Condition number about 1/1e-6 times the contrast: 1e-16·1e8 with reserve.
        assert!(a.error(&x) < 1e-7, "{}", a.error(&x));
    }

    #[test]
    fn complex_symmetric_grid_is_solved_exactly() {
        // K + jω·M: real couplings, imaginary part on a part of the diagonal only.
        let m = 40;
        let edges: Vec<_> = grid_edges(m)
            .into_iter()
            .enumerate()
            .map(|(k, (i, j))| (i, j, Complex64::new(contrast(k), 0.0)))
            .collect();
        let mut a = from_edges(m * m, &edges, Complex64::new(1e-4, 0.0));
        for i in (0..m * m).filter(|i| i % m < m / 2) {
            let d = (a.row_ptr[i]..a.row_ptr[i + 1])
                .find(|&k| a.cols[k] == i)
                .unwrap();
            a.vals[d] += Complex64::new(0.0, 50.0);
        }
        let x: Vec<Complex64> = (0..m * m)
            .map(|i| Complex64::new(1.0 + (i % 5) as f64, -((i % 3) as f64)))
            .collect();
        assert!(a.error(&x) < 1e-9, "{}", a.error(&x));
    }

    #[test]
    fn separators_keep_the_factor_sparse() {
        // Grid of m×m unknowns, m = 150: nested dissection of a square grid gives
        // 31/4·m²·log2(m) entries plus lower order terms (George 1973); a band solver needs m³.
        let m = 150;
        let edges: Vec<_> = grid_edges(m).iter().map(|&(i, j)| (i, j, 1.0)).collect();
        let a = from_edges(m * m, &edges, 1.0);
        let s = Analysis::new(&a.row_ptr, &a.cols).unwrap();
        let m = m as f64;
        assert!(
            (s.entries as f64) < 7.75 * m * m * m.log2(),
            "{}",
            s.entries
        );
        assert!((s.entries as f64) < 0.35 * m.powi(3), "{}", s.entries);
    }

    #[test]
    fn special_patterns() {
        // Diagonal matrix, star (one unknown coupled to all others), dense matrix and separate
        // parts: x is reproduced.
        let x: Vec<f64> = (0..300).map(|i| (i as f64).sin() + 2.0).collect();
        let star: Vec<_> = (1..300).map(|i| (0, i, 1.0)).collect();
        let dense: Vec<_> = (0..300)
            .flat_map(|i| (0..i).map(move |j| (i, j, 1.0)))
            .collect();
        let parts: Vec<_> = grid_edges(10)
            .iter()
            .flat_map(|&(i, j)| (0..3).map(move |p| (100 * p + i, 100 * p + j, 1.0)))
            .collect();
        for (name, edges) in [
            ("diagonal", vec![]),
            ("star", star),
            ("dense", dense),
            ("parts", parts),
        ] {
            let e = from_edges(300, &edges, 0.5).error(&x);
            assert!(e < 1e-11, "{name}: {e}");
        }
        let a = from_edges::<f64>(0, &[], 1.0);
        a.factor().unwrap().apply(&mut []);
        // A path whose unknowns are also coupled to 20 hubs has no useful cut. The analysis finds
        // that out in linear time, and the factor is above the memory limit.
        let n = 10_000;
        let hubs: Vec<_> = (0..20)
            .flat_map(|h| (20..n).map(move |i| (h, i, 1.0)))
            .chain((21..n).map(|i| (i - 1, i, 1.0)))
            .collect();
        let a = from_edges(n, &hubs, 0.5);
        let s = Analysis::new(&a.row_ptr, &a.cols).unwrap();
        assert!(s.bytes::<f64>() > MAX_FACTOR_BYTES);
        // Many isolated unknowns must not cost n² operations.
        let n = 200_000;
        assert!(from_edges(n, &[], 2.0).error(&vec![1.0; n]) == 0.0);
    }

    #[test]
    fn bad_matrices_are_refused() {
        // Indefinite: eigenvalues of [[1, 2], [2, 1]] are 3 and −1.
        let a = Csr {
            row_ptr: vec![0, 2, 4],
            cols: vec![0, 1, 0, 1],
            vals: vec![1.0, 2.0, 2.0, 1.0],
        };
        assert!(a.factor().is_none());
        // Singular: a grid without any fixed unknown (row sums 0).
        let edges: Vec<_> = grid_edges(12).iter().map(|&(i, j)| (i, j, 1.0)).collect();
        assert!(from_edges(144, &edges, 0.0).factor().is_none());
        // Unsymmetric pattern: (0, 1) without (1, 0), and the other way round.
        assert!(Analysis::new(&[0, 2, 3], &[0, 1, 1]).is_none());
        assert!(Analysis::new(&[0, 1, 3], &[0, 0, 1]).is_none());
        assert!(Analysis::new(&[0, 2, 4, 6], &[0, 1, 1, 2, 0, 2]).is_none());
    }

    fn grid20() -> Vec<(usize, usize, f64)> {
        grid_edges(20).iter().map(|&(i, j)| (i, j, 1.0)).collect()
    }

    #[test]
    fn progress_and_cancel() {
        let a = from_edges(400, &grid20(), 1.0);
        let s = Arc::new(Analysis::new(&a.row_ptr, &a.cols).unwrap());
        let mut seen = Vec::new();
        Factor::new(&s, |k| a.vals[k], &mut |done, call| {
            seen.push((done, call));
            Ok(())
        })
        .unwrap()
        .unwrap();
        assert!(seen.len() > 5 && seen.len() <= 50, "{}", seen.len());
        assert!(seen
            .windows(2)
            .all(|w| w[0].0 < w[1].0 && w[0].1 + 1 == w[1].1));
        assert!(seen[0].1 == 1 && seen[seen.len() - 1].0 <= 1.0);
        let r = Factor::new(&s, |k| a.vals[k], &mut |_, call| {
            assert!(call <= 3, "called after the stop");
            if call == 3 {
                Err(Error::Cancelled)
            } else {
                Ok(())
            }
        });
        assert_eq!(r.err(), Some(Error::Cancelled));
    }

    #[test]
    fn analysis_is_reused_for_the_same_pattern_only() {
        let a = from_edges(400, &grid20(), 1.0);
        let b = from_edges(400, &grid20()[1..], 1.0);
        let mut cache = None;
        let first = Analysis::cached(&mut cache, &a.row_ptr, &a.cols).unwrap();
        assert!(Arc::ptr_eq(
            &first,
            &Analysis::cached(&mut cache, &a.row_ptr, &a.cols).unwrap()
        ));
        let other = Analysis::cached(&mut cache, &b.row_ptr, &b.cols).unwrap();
        assert!(
            !Arc::ptr_eq(&first, &other) && *other == Analysis::new(&b.row_ptr, &b.cols).unwrap()
        );
    }

    #[test]
    fn memory_of_a_factorisation() {
        let a = from_edges(400, &grid20(), 1.0);
        let mut s = Analysis::new(&a.row_ptr, &a.cols).unwrap();
        assert!(s.bytes::<f64>() < MAX_FACTOR_BYTES);
        assert_eq!(s.bytes::<Complex64>(), 2 * s.bytes::<f64>());
        // Working storage: at least the largest front, at most the sum of all.
        let sizes = s.fronts.iter().map(|f| f.size() * f.size());
        assert_eq!(s.front_entries, sizes.clone().max().unwrap());
        assert!(s.stack_entries > 0 && s.stack_entries < sizes.sum());
        s.entries = usize::MAX;
        assert_eq!(s.bytes::<f64>(), usize::MAX);
    }

    proptest! {
        /// Random sparse graphs (also unconnected ones): the factor solves the system, and every
        /// unknown is eliminated exactly once.
        #[test]
        fn random_graphs(
            n in 1_usize..220,
            edges in proptest::collection::vec((0_usize..220, 0_usize..220, 0.01_f64..10.0), 0..500),
            shift in 0.1_f64..5.0,
        ) {
            let edges: Vec<_> = edges.into_iter().map(|(i, j, w)| (i % n, j % n, w)).collect();
            let a = from_edges(n, &edges, shift);
            let s = Analysis::new(&a.row_ptr, &a.cols).unwrap();
            let mut order = s.order.clone();
            order.sort_unstable();
            prop_assert_eq!(order, (0..n).collect::<Vec<_>>());
            let x: Vec<f64> = (0..n).map(|i| 1.0 + (i % 11) as f64).collect();
            prop_assert!(a.error(&x) < 1e-10);
        }
    }

    /// Benchmark, run with `cargo test --release direct::tests::timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark, prints times"]
    fn timing() {
        for m in [70, 140, 300, 450] {
            let n = m * m;
            let edges: Vec<_> = grid_edges(m).iter().map(|&(i, j)| (i, j, 1.0)).collect();
            let a = from_edges(n, &edges, 1e-3);
            let start = std::time::Instant::now();
            let s = Arc::new(Analysis::new(&a.row_ptr, &a.cols).unwrap());
            let analysed = start.elapsed();
            let f = Factor::new(&s, |k| a.vals[k], &mut |_, _| Ok(()))
                .unwrap()
                .unwrap();
            let factorised = start.elapsed();
            f.apply(&mut vec![1.0; n]);
            println!(
                "n {n}: {:.1} entries per unknown ({:.1} with the working storage), {:.2e} operations, largest front {}, analysis \
                 {analysed:.1?}, factorisation {:.1?}, solution {:.1?}",
                s.entries as f64 / n as f64,
                s.bytes::<f64>() as f64 / (8 * n) as f64,
                s.work,
                f.largest,
                factorised - analysed,
                start.elapsed() - factorised
            );
        }
    }
}
