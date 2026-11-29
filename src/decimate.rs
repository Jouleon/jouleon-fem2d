//! Mesh coarsening for display maps (BETA-FEM-01): the one rule behind
//! [`crate::FieldMap::decimate`] and [`crate::field_map::NodalField::decimate`].
//!
//! 1. **Un-refinement.** While the mesh has more triangles than the cap and carries uniform
//!    refinement levels, the four children 4p … 4p + 3 of every parent are merged back into
//!    the parent (exact, merge-free, region boundaries unchanged).
//! 2. **Edge collapse.** If the base mesh still exceeds the cap, the shortest edges are
//!    collapsed (half-edge collapse v → u onto an existing vertex) until the cap is met. A
//!    collapse is accepted only if the mesh stays a valid triangulation (link condition, no
//!    inverted or degenerate triangle) and, in the first stages, if region borders and the
//!    outer boundary keep their shape: an interior vertex may move onto any neighbour, a
//!    border vertex only along its border and only where the border is straight (stage 0:
//!    turning angle ≤ 3°, quality guard; stage 1: ≤ 20°, quality guard; stage 2: any angle on
//!    a border with two border edges). Stage 3 (only for very small caps) ignores borders.
//!    Every coarse triangle keeps its region, but in stage 3 a fine triangle can be assigned
//!    to a coarse triangle of another region.
//!
//! The coarse vertices are always a subset of the fine vertices, and every fine triangle is
//! assigned to exactly one coarse triangle (its own parent, or the triangle that took over a
//! collapsed triangle), so per-triangle values are merged as area-weighted means and nodal
//! values are taken at the kept vertices. The result depends only on the mesh, its regions,
//! the level count and the cap, never on the values, so a [`crate::FieldMap`] and a
//! [`crate::field_map::NodalField`] of the same mesh decimate onto the same coarse mesh.
//!
//! Reference: Hoppe, "Progressive meshes", SIGGRAPH 1996 (edge collapse, link condition).

use jouleon_core::{Error, Result};

use crate::geometry::{Point2, RegionId};

/// Smallest cap (triangle count) that [`coarsen`] accepts for a mesh above it: below it a
/// field map loses its regions and is useless for display.
pub const MIN_DECIMATE_TRIANGLES: usize = 64;

/// The coarse mesh and its relation to the fine one.
pub(crate) struct Coarse {
    /// Coarse vertices (m).
    pub nodes: Vec<Point2>,
    /// Coarse triangles (indices into `nodes`).
    pub triangles: Vec<[u32; 3]>,
    /// Region of every coarse triangle.
    pub regions: Vec<RegionId>,
    /// Uniform refinement levels left.
    pub levels: u32,
    /// Fine vertex index of every coarse vertex.
    pub vertex_source: Vec<usize>,
    /// Coarse triangle of every fine triangle.
    pub owner: Vec<usize>,
    /// Whether edges were collapsed (stage 2 of the rule).
    pub collapsed: bool,
}

fn bad() -> Error {
    Error::InvalidParameter(
        "field map: the triangles are not a uniform refinement of a coarser mesh".into(),
    )
}

fn signed_area(a: Point2, b: Point2, c: Point2) -> f64 {
    0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
}

/// Shape quality 4√3·A/(l1² + l2² + l3²) in (0, 1] (1 = equilateral), signed like A.
fn quality(a: Point2, b: Point2, c: Point2) -> f64 {
    let l2 = |p: Point2, q: Point2| (q.x - p.x).powi(2) + (q.y - p.y).powi(2);
    let s = l2(a, b) + l2(b, c) + l2(c, a);
    if s > 0.0 {
        4.0 * 3f64.sqrt() * signed_area(a, b, c) / s
    } else {
        0.0
    }
}

/// Coarsens the mesh to at most `cap` triangles (see the module docs).
///
/// Errors ([`Error::InvalidParameter`]): `cap` below [`MIN_DECIMATE_TRIANGLES`] for a mesh
/// that exceeds it, triangles without the child structure of
/// the claimed refinement levels, a cap that even stage 3 of the edge collapse cannot meet.
pub(crate) fn coarsen(
    nodes: &[Point2],
    triangles: &[[u32; 3]],
    regions: &[RegionId],
    levels: u32,
    cap: usize,
) -> Result<Coarse> {
    if cap < MIN_DECIMATE_TRIANGLES && triangles.len() > cap {
        return Err(Error::InvalidParameter(format!(
            "max_triangles = {cap} is below the smallest display cap \
             {MIN_DECIMATE_TRIANGLES} for a map of {} triangles",
            triangles.len()
        )));
    }
    if triangles
        .iter()
        .flatten()
        .any(|&i| i as usize >= nodes.len())
    {
        return Err(bad());
    }
    let mut tris = triangles.to_vec();
    let mut regs = regions.to_vec();
    let mut owner: Vec<usize> = (0..tris.len()).collect();
    let mut n_nodes = nodes.len();
    let mut levels = levels;
    while tris.len() > cap && levels > 0 {
        let (t, r, n0) = unrefine_once(&tris, &regs)?;
        for o in owner.iter_mut() {
            *o /= 4;
        }
        tris = t;
        regs = r;
        n_nodes = n0;
        levels -= 1;
    }
    let mut vertex_source: Vec<usize> = (0..n_nodes).collect();
    let collapsed = tris.len() > cap;
    if collapsed {
        let (t, r, forward) = collapse(&nodes[..n_nodes], &tris, &regs, cap)?;
        for o in owner.iter_mut() {
            *o = forward[*o];
        }
        // Keep only the vertices still in use, in their old order.
        let mut new_index = vec![u32::MAX; n_nodes];
        vertex_source.clear();
        for &v in t.iter().flatten() {
            if new_index[v as usize] == u32::MAX {
                new_index[v as usize] = 0;
            }
        }
        for (v, ni) in new_index.iter_mut().enumerate() {
            if *ni == 0 {
                *ni = vertex_source.len() as u32;
                vertex_source.push(v);
            }
        }
        tris = t
            .into_iter()
            .map(|tr| tr.map(|v| new_index[v as usize]))
            .collect();
        regs = r;
        levels = 0;
    }
    Ok(Coarse {
        nodes: vertex_source.iter().map(|&v| nodes[v]).collect(),
        triangles: tris,
        regions: regs,
        levels,
        vertex_source,
        owner,
        collapsed,
    })
}

/// One level of un-refinement: parent p has the children 4p … 4p + 3
/// [a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca] (the order of
/// [`crate::mesh::Mesh::refine_uniform`]); the parent vertices keep their indices
/// 0 … n0 − 1. Returns the parent triangles, their regions and n0.
fn unrefine_once(
    tris: &[[u32; 3]],
    regs: &[RegionId],
) -> Result<(Vec<[u32; 3]>, Vec<RegionId>, usize)> {
    let nt = tris.len();
    if !nt.is_multiple_of(4) {
        return Err(bad());
    }
    let np = nt / 4;
    let mut parents = Vec::with_capacity(np);
    let mut regions = Vec::with_capacity(np);
    let mut n0 = 0u32;
    for p in 0..np {
        let c = &tris[4 * p..4 * p + 4];
        let (a, ab, ca) = (c[0][0], c[0][1], c[0][2]);
        let (b, bc) = (c[1][1], c[1][2]);
        let cc = c[2][2];
        if c[1][0] != ab || c[2][0] != ca || c[2][1] != bc || c[3] != [ab, bc, ca] {
            return Err(bad());
        }
        let region = regs[4 * p];
        if (1..4).any(|k| regs[4 * p + k] != region) {
            return Err(bad());
        }
        n0 = n0.max(a).max(b).max(cc);
        parents.push([a, b, cc]);
        regions.push(region);
    }
    let n0 = n0 as usize + 1;
    // Midpoints are numbered after the old vertices.
    if parents.iter().flatten().any(|&i| (i as usize) >= n0) {
        return Err(bad());
    }
    Ok((parents, regions, n0))
}

/// Edge-collapse state.
struct State<'a> {
    nodes: &'a [Point2],
    tri: Vec<[usize; 3]>,
    reg: &'a [RegionId],
    alive: Vec<bool>,
    forward: Vec<usize>,
    /// Alive triangles around every vertex.
    around: Vec<Vec<usize>>,
    n_alive: usize,
    /// Sign of the area of the input triangles (+1 counter-clockwise).
    orient: f64,
}

impl State<'_> {
    fn has(&self, t: usize, v: usize) -> bool {
        self.tri[t].contains(&v)
    }

    /// Alive triangles that contain both v and w.
    fn edge_tris(&self, v: usize, w: usize) -> Vec<usize> {
        self.around[v]
            .iter()
            .copied()
            .filter(|&t| self.has(t, w))
            .collect()
    }

    fn is_feature(&self, v: usize, w: usize) -> bool {
        let e = self.edge_tris(v, w);
        e.len() != 2 || self.reg[e[0]] != self.reg[e[1]]
    }

    fn neighbours(&self, v: usize) -> Vec<usize> {
        let mut n: Vec<usize> = self.around[v]
            .iter()
            .flat_map(|&t| self.tri[t])
            .filter(|&w| w != v)
            .collect();
        n.sort_unstable();
        n.dedup();
        n
    }

    /// Tries the collapse v → u in `stage`; returns whether it was applied.
    fn try_collapse(&mut self, v: usize, u: usize, stage: u8) -> bool {
        let dying = self.edge_tris(v, u);
        if dying.is_empty() || dying.len() > 2 {
            return false;
        }
        let nv = self.neighbours(v);
        let nu = self.neighbours(u);
        // Link condition: the common neighbours are exactly the opposite vertices.
        let mut opposite: Vec<usize> = dying
            .iter()
            .map(|&t| {
                self.tri[t]
                    .into_iter()
                    .find(|&w| w != u && w != v)
                    .unwrap_or(v)
            })
            .collect();
        opposite.sort_unstable();
        let common: Vec<usize> = nv
            .iter()
            .copied()
            .filter(|w| nu.binary_search(w).is_ok())
            .collect();
        if common != opposite {
            return false;
        }
        if stage < 3 {
            let feats: Vec<usize> = nv
                .iter()
                .copied()
                .filter(|&w| self.is_feature(v, w))
                .collect();
            if !feats.is_empty() {
                if feats.len() != 2 || !feats.contains(&u) {
                    return false;
                }
                let p = self.nodes[v];
                let (a, b) = (self.nodes[feats[0]], self.nodes[feats[1]]);
                let (ax, ay, bx, by) = (a.x - p.x, a.y - p.y, b.x - p.x, b.y - p.y);
                let cos = (ax * bx + ay * by) / (ax.hypot(ay) * bx.hypot(by));
                let limit_deg: f64 = match stage {
                    0 => 3.0,
                    1 => 20.0,
                    _ => 180.0,
                };
                if stage < 2 && (cos.is_nan() || cos > -limit_deg.to_radians().cos()) {
                    return false;
                }
            }
        }
        // Geometry of the triangles that keep living with v replaced by u.
        let pu = self.nodes[u];
        for &t in &self.around[v] {
            if dying.contains(&t) {
                continue;
            }
            let old = self.tri[t].map(|w| self.nodes[w]);
            let new = self.tri[t].map(|w| if w == v { pu } else { self.nodes[w] });
            let a_old = self.orient * signed_area(old[0], old[1], old[2]);
            let a_new = self.orient * signed_area(new[0], new[1], new[2]);
            if a_new.is_nan() || a_new <= 1e-12 * a_old.abs() {
                return false;
            }
            if stage < 2 {
                let q_old = self.orient * quality(old[0], old[1], old[2]);
                let q_new = self.orient * quality(new[0], new[1], new[2]);
                if q_new < q_old.min(0.2) {
                    return false;
                }
            }
        }
        // Who takes over the dying triangles: the neighbour across (v, w), else across
        // (u, w), else any living triangle around v, preferring the same region.
        let mut recipients = Vec::with_capacity(dying.len());
        for &d in &dying {
            let w = self.tri[d]
                .into_iter()
                .find(|&x| x != u && x != v)
                .unwrap_or(v);
            let mut cands: Vec<usize> = Vec::new();
            for (p, q) in [(v, w), (u, w)] {
                cands.extend(
                    self.edge_tris(p, q)
                        .into_iter()
                        .filter(|t| !dying.contains(t)),
                );
            }
            cands.extend(
                self.around[v]
                    .iter()
                    .copied()
                    .filter(|t| !dying.contains(t)),
            );
            cands.extend(
                self.around[u]
                    .iter()
                    .copied()
                    .filter(|t| !dying.contains(t)),
            );
            let same = cands.iter().copied().find(|&t| self.reg[t] == self.reg[d]);
            match same.or(if stage >= 3 {
                cands.first().copied()
            } else {
                None
            }) {
                Some(r) => recipients.push(r),
                None => return false,
            }
        }
        // Apply.
        for (&d, &r) in dying.iter().zip(&recipients) {
            self.alive[d] = false;
            self.forward[d] = r;
            for w in self.tri[d] {
                self.around[w].retain(|&t| t != d);
            }
        }
        let moved = std::mem::take(&mut self.around[v]);
        for &t in &moved {
            for w in self.tri[t].iter_mut() {
                if *w == v {
                    *w = u;
                }
            }
            self.around[u].push(t);
        }
        self.n_alive -= dying.len();
        true
    }
}

/// Coarse triangles, their regions and the coarse triangle of every input triangle.
type Collapsed = (Vec<[u32; 3]>, Vec<RegionId>, Vec<usize>);

/// Edge collapse down to at most `cap` triangles. Returns the coarse triangles (old vertex
/// indices), their regions and the coarse triangle of every input triangle.
fn collapse(
    nodes: &[Point2],
    tris: &[[u32; 3]],
    regs: &[RegionId],
    cap: usize,
) -> Result<Collapsed> {
    let nt = tris.len();
    let mut around = vec![Vec::new(); nodes.len()];
    let tri: Vec<[usize; 3]> = tris.iter().map(|t| t.map(|v| v as usize)).collect();
    for (t, tr) in tri.iter().enumerate() {
        for &v in tr {
            around[v].push(t);
        }
    }
    let total: f64 = tri
        .iter()
        .map(|t| signed_area(nodes[t[0]], nodes[t[1]], nodes[t[2]]))
        .sum();
    let mut s = State {
        nodes,
        tri,
        reg: regs,
        alive: vec![true; nt],
        forward: (0..nt).collect(),
        around,
        n_alive: nt,
        orient: if total < 0.0 { -1.0 } else { 1.0 },
    };
    let mut stage = 0u8;
    while s.n_alive > cap {
        let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(3 * s.n_alive);
        for t in (0..nt).filter(|&t| s.alive[t]) {
            let tr = s.tri[t];
            for i in 0..3 {
                let (a, b) = (tr[i], tr[(i + 1) % 3]);
                let (a, b) = (a.min(b), a.max(b));
                let (p, q) = (nodes[a], nodes[b]);
                edges.push(((q.x - p.x).hypot(q.y - p.y), a, b));
            }
        }
        edges.sort_unstable_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        edges.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);
        let mut locked = vec![false; nodes.len()];
        let mut done = 0;
        for &(_, a, b) in &edges {
            if s.n_alive <= cap {
                break;
            }
            if locked[a] || locked[b] {
                continue;
            }
            let applied = if s.try_collapse(a, b, stage) {
                Some(b)
            } else if s.try_collapse(b, a, stage) {
                Some(a)
            } else {
                None
            };
            if applied.is_some() {
                done += 1;
                locked[a] = true;
                locked[b] = true;
            }
        }
        if done == 0 {
            if stage >= 3 {
                return Err(Error::InvalidParameter(format!(
                    "field map: cannot coarsen below {} triangles (cap {cap})",
                    s.n_alive
                )));
            }
            stage += 1;
        }
    }
    let mut new_index = vec![usize::MAX; nt];
    let mut out = Vec::with_capacity(s.n_alive);
    let mut out_regs = Vec::with_capacity(s.n_alive);
    for t in (0..nt).filter(|&t| s.alive[t]) {
        new_index[t] = out.len();
        out.push(s.tri[t].map(|v| v as u32));
        out_regs.push(regs[t]);
    }
    let forward = (0..nt)
        .map(|t| {
            let mut r = t;
            while !s.alive[r] {
                r = s.forward[r];
            }
            new_index[r]
        })
        .collect();
    Ok((out, out_regs, forward))
}
