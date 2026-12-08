//! Import of Gmsh `.msh` meshes (ASCII, format versions 4.1 and 2.2) from the file text.
//!
//! Only the file format is implemented here (no Gmsh code, which is GPL); the caller reads the
//! file and passes its text. Supported content:
//!
//! - `$MeshFormat` (required first section): version 4.1 or 2.2, file type 0 (ASCII). Binary
//!   files (file type 1) are an error.
//! - `$PhysicalNames`: names of physical groups (dimension, tag, name).
//! - `$Entities` (4.1): the physical tags of every curve and surface entity.
//! - `$Nodes`: node coordinates; x and y are multiplied by the caller's scale factor (e.g.
//!   1e-3 for a model drawn in mm), z must be the same for all used nodes (a plane mesh).
//! - `$Elements`: 3-node triangles (type 2) become mesh triangles, 2-node lines (type 1) become
//!   segment edges and named boundaries. Every other element type is skipped and counted in
//!   [`GmshImport::skipped_elements`].
//!
//! All other sections (`$NodeData`, `$Periodic`, …) are skipped.
//!
//! **Regions.** A triangle's region id (and material tag) is the tag of the first physical
//! group of its surface (4.1: from `$Entities`; 2.2: the first element tag). When no triangle
//! has a physical group, the elementary (entity) tag is used instead; a mix is an error.
//! A triangle written twice (2.2 writes an element once per physical group) is kept once, with
//! its first group. Line elements in a physical group form a [`GmshBoundary`]; every line
//! element must be an edge of a triangle.
//!
//! **Segment edges** of the result are the domain-boundary edges, the edges between triangles
//! of different regions and the edges of all line elements, so boundary conditions and
//! interface tags work as for a mesh from [`crate::mesh::mesh_geometry`].
//!
//! Reference: Gmsh reference manual, section "MSH file format" (version 4.1) and the legacy
//! "MSH file format version 2" (gmsh.info/doc/texinfo/gmsh.html).

use std::collections::{BTreeMap, HashMap, HashSet};

use jouleon_core::{Error, Result};

use crate::geometry::{MaterialId, Point2, RegionId};
use crate::mesh::Mesh;

/// The file format version of an imported mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GmshVersion {
    /// MSH 2.2 (legacy).
    V2_2,
    /// MSH 4.1.
    V4_1,
}

/// A 2D physical group (or, without physical groups, a surface entity) imported as a region.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshRegion {
    /// Region id (= material tag) of its triangles in [`GmshImport::mesh`]: the physical tag
    /// (or the entity tag when the file has no physical groups).
    pub id: RegionId,
    /// Name from `$PhysicalNames`, if any.
    pub name: Option<String>,
}

/// A 1D physical group: named boundary edges.
#[derive(Debug, Clone, PartialEq)]
pub struct GmshBoundary {
    /// Physical tag of the group.
    pub tag: u32,
    /// Name from `$PhysicalNames`, if any.
    pub name: Option<String>,
    /// Mesh edges (vertex indices into [`GmshImport::mesh`], smaller first, sorted, unique).
    pub edges: Vec<[usize; 2]>,
}

impl GmshBoundary {
    /// The boundary's edges as a thermal boundary selection
    /// ([`crate::thermal::BoundarySelection::Edges`], F6 on the imported mesh).
    pub fn thermal_selection(&self) -> crate::thermal::BoundarySelection {
        crate::thermal::BoundarySelection::Edges(self.edges.clone())
    }

    /// Vertex indices (sorted, unique) of the boundary's edges.
    pub fn vertices(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.edges.iter().flatten().copied().collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// Result of [`parse_msh`].
#[derive(Debug, Clone, PartialEq)]
pub struct GmshImport {
    /// The mesh (coordinates in m after scaling, triangles counter-clockwise; only the nodes
    /// used by triangles, in file order).
    pub mesh: Mesh,
    /// File format version.
    pub version: GmshVersion,
    /// Regions, sorted by id.
    pub regions: Vec<GmshRegion>,
    /// 1D physical groups, sorted by tag.
    pub boundaries: Vec<GmshBoundary>,
    /// Skipped element types as (Gmsh element type number, count), sorted by type.
    pub skipped_elements: Vec<(u32, usize)>,
}

impl GmshImport {
    /// Prepares the mesh for an axisymmetric solve (x = r, y = z): vertices with
    /// |x| ≤ 1e-9·(extent of the mesh) are put on the axis x = 0 (CAD round-off), any other
    /// x < 0 is an error. Only coordinates change, no topology.
    ///
    /// Errors ([`Error::InvalidParameter`]): a vertex left of the axis.
    pub fn snap_to_axis(&mut self) -> Result<()> {
        let v = &mut self.mesh.vertices;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in v.iter() {
            lo = [lo[0].min(p.x), lo[1].min(p.y)];
            hi = [hi[0].max(p.x), hi[1].max(p.y)];
        }
        let tol = 1e-9 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
        for (k, p) in v.iter_mut().enumerate() {
            if p.x.abs() <= tol {
                p.x = 0.0;
            } else if p.x < 0.0 {
                return invalid(format!(
                    "node {k} at r = {} m lies left of the axis; an axisymmetric mesh needs \
                     x = r >= 0",
                    p.x
                ));
            }
        }
        Ok(())
    }

    /// Region id of the 2D physical group named `name`.
    pub fn region_id(&self, name: &str) -> Option<RegionId> {
        self.regions
            .iter()
            .find(|r| r.name.as_deref() == Some(name))
            .map(|r| r.id)
    }

    /// The 1D physical group named `name`.
    pub fn boundary(&self, name: &str) -> Option<&GmshBoundary> {
        self.boundaries
            .iter()
            .find(|b| b.name.as_deref() == Some(name))
    }
}

fn invalid<T>(msg: String) -> Result<T> {
    Err(Error::InvalidParameter(format!("msh: {msg}")))
}

/// Non-empty, trimmed lines with their 1-based line numbers.
struct Lines<'a> {
    inner: std::iter::Peekable<std::iter::Enumerate<std::str::Lines<'a>>>,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            inner: text.lines().enumerate().peekable(),
        }
    }

    fn next_line(&mut self) -> Option<(usize, &'a str)> {
        for (i, l) in self.inner.by_ref() {
            let t = l.trim();
            if !t.is_empty() {
                return Some((i + 1, t));
            }
        }
        None
    }

    fn need(&mut self, what: &str) -> Result<(usize, &'a str)> {
        self.next_line().map_or_else(
            || invalid(format!("unexpected end of file, expected {what}")),
            Ok,
        )
    }

    /// Next line split into whitespace tokens.
    fn tokens(&mut self, what: &str) -> Result<(usize, Vec<&'a str>)> {
        let (n, l) = self.need(what)?;
        Ok((n, l.split_whitespace().collect()))
    }

    fn end(&mut self, section: &str) -> Result<()> {
        let (n, l) = self.need(&format!("$End{section}"))?;
        if l != format!("$End{section}") {
            return invalid(format!(
                "line {n}: expected $End{section}, got '{}'",
                short(l)
            ));
        }
        Ok(())
    }
}

fn short(s: &str) -> String {
    s.chars().take(40).collect()
}

fn num<T: std::str::FromStr>(tokens: &[&str], k: usize, line: usize, what: &str) -> Result<T> {
    let t = tokens
        .get(k)
        .map_or_else(|| invalid(format!("line {line}: missing {what}")), Ok)?;
    t.parse::<T>().map_err(|_| {
        Error::InvalidParameter(format!("msh: line {line}: invalid {what} '{}'", short(t)))
    })
}

fn tag_u32(t: i64, line: usize, what: &str) -> Result<u32> {
    match u32::try_from(t) {
        Ok(v) if v > 0 => Ok(v),
        _ => invalid(format!("line {line}: {what} {t} must be in 1..=4294967295")),
    }
}

/// An element read from the file before regions are resolved.
struct RawElement {
    line: usize,
    nodes: Vec<u64>,
    /// Physical tags (empty: none).
    physical: Vec<i64>,
    /// Elementary (entity) tag.
    entity: i64,
}

#[derive(Default)]
struct Raw {
    names: HashMap<(i32, i64), String>,
    /// (dim, entity tag) → physical tags (4.1 `$Entities`).
    entities: HashMap<(i32, i64), Vec<i64>>,
    nodes: Vec<(u64, f64, f64, f64)>,
    triangles: Vec<RawElement>,
    lines: Vec<RawElement>,
    skipped: BTreeMap<u32, usize>,
}

/// Parses the text of a Gmsh `.msh` file (ASCII 4.1 or 2.2) into a mesh with regions and named
/// boundaries; x and y are multiplied by `scale` (dimensionless factor to m, finite and > 0,
/// e.g. 1e-3 for mm).
///
/// Errors ([`Error::InvalidParameter`], with the line number where it applies): scale out of
/// range, missing or unsupported `$MeshFormat` (version other than 4.1 / 2.2, binary file),
/// malformed or truncated sections, non-finite coordinates, duplicate node tags, an element
/// that refers to an unknown node, no triangles, a degenerate triangle, an edge shared by more
/// than two triangles, a line element that is not a triangle edge, nodes with different z,
/// triangles with and without physical groups mixed, a tag outside 1..=u32::MAX. Never
/// panics on malformed input.
pub fn parse_msh(text: &str, scale: f64) -> Result<GmshImport> {
    if !(scale > 0.0 && scale.is_finite()) {
        return invalid(format!("scale must be finite and > 0, got {scale}"));
    }
    let mut lines = Lines::new(text);
    let (n, first) = lines.need("$MeshFormat")?;
    if first != "$MeshFormat" {
        return invalid(format!(
            "line {n}: the file must start with $MeshFormat, got '{}'",
            short(first)
        ));
    }
    let (n, t) = lines.tokens("the mesh format line")?;
    let version = match t.first().copied() {
        Some("4.1") => GmshVersion::V4_1,
        Some("2.2") => GmshVersion::V2_2,
        other => {
            return invalid(format!(
                "line {n}: unsupported format version '{}' (supported: 4.1, 2.2 ASCII)",
                short(other.unwrap_or(""))
            ))
        }
    };
    let file_type: i32 = num(&t, 1, n, "file type")?;
    if file_type != 0 {
        return invalid(format!(
            "line {n}: binary .msh files are not supported; save the mesh as ASCII"
        ));
    }
    lines.end("MeshFormat")?;

    let mut raw = Raw::default();
    while let Some((n, l)) = lines.next_line() {
        let Some(section) = l.strip_prefix('$') else {
            return invalid(format!("line {n}: expected a section, got '{}'", short(l)));
        };
        match (section, version) {
            ("PhysicalNames", _) => read_physical_names(&mut lines, &mut raw)?,
            ("Entities", GmshVersion::V4_1) => read_entities(&mut lines, &mut raw)?,
            ("Nodes", GmshVersion::V4_1) => read_nodes_41(&mut lines, &mut raw)?,
            ("Nodes", GmshVersion::V2_2) => read_nodes_22(&mut lines, &mut raw)?,
            ("Elements", GmshVersion::V4_1) => read_elements_41(&mut lines, &mut raw)?,
            ("Elements", GmshVersion::V2_2) => read_elements_22(&mut lines, &mut raw)?,
            ("MeshFormat", _) => return invalid(format!("line {n}: second $MeshFormat")),
            _ => skip_section(&mut lines, section, n)?,
        }
    }
    build(raw, version, scale)
}

fn skip_section(lines: &mut Lines<'_>, section: &str, start: usize) -> Result<()> {
    let end = format!("$End{section}");
    while let Some((_, l)) = lines.next_line() {
        if l == end {
            return Ok(());
        }
    }
    invalid(format!(
        "line {start}: section ${} has no {}",
        short(section),
        short(&end)
    ))
}

fn read_physical_names(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the number of physical names")?;
    let count: usize = num(&t, 0, n, "number of physical names")?;
    for _ in 0..count {
        let (n, l) = lines.need("a physical name")?;
        let t: Vec<&str> = l.splitn(3, char::is_whitespace).collect();
        let dim: i32 = num(&t, 0, n, "physical dimension")?;
        let tag: i64 = num(&t, 1, n, "physical tag")?;
        let name = t.get(2).map(|s| s.trim().trim_matches('"')).unwrap_or("");
        raw.names.insert((dim, tag), name.to_string());
    }
    lines.end("PhysicalNames")
}

fn read_entities(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the entity counts")?;
    let counts: Vec<usize> = (0..4)
        .map(|k| num(&t, k, n, "entity count"))
        .collect::<Result<_>>()?;
    for (dim, &count) in counts.iter().enumerate() {
        // Points: tag x y z numPhysicalTags …; others: tag minX minY minZ maxX maxY maxZ
        // numPhysicalTags ….
        let at = if dim == 0 { 4 } else { 7 };
        for _ in 0..count {
            let (n, t) = lines.tokens("an entity")?;
            let tag: i64 = num(&t, 0, n, "entity tag")?;
            let np: usize = num(&t, at, n, "number of physical tags")?;
            if np > t.len() {
                return invalid(format!("line {n}: too few physical tags"));
            }
            let phys = (0..np)
                .map(|k| num(&t, at + 1 + k, n, "physical tag"))
                .collect::<Result<Vec<i64>>>()?;
            raw.entities.insert((dim as i32, tag), phys);
        }
    }
    lines.end("Entities")
}

fn coords(t: &[&str], n: usize, at: usize) -> Result<(f64, f64, f64)> {
    let x: f64 = num(t, at, n, "x coordinate")?;
    let y: f64 = num(t, at + 1, n, "y coordinate")?;
    let z: f64 = num(t, at + 2, n, "z coordinate")?;
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return invalid(format!("line {n}: non-finite node coordinate"));
    }
    Ok((x, y, z))
}

fn read_nodes_41(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the node header")?;
    let blocks: usize = num(&t, 0, n, "number of node blocks")?;
    for _ in 0..blocks {
        let (n, t) = lines.tokens("a node block header")?;
        let count: usize = num(&t, 3, n, "number of nodes in block")?;
        let mut tags = Vec::new();
        for _ in 0..count {
            let (n, t) = lines.tokens("a node tag")?;
            tags.push(num::<u64>(&t, 0, n, "node tag")?);
        }
        for tag in tags {
            let (n, t) = lines.tokens("node coordinates")?;
            let (x, y, z) = coords(&t, n, 0)?;
            raw.nodes.push((tag, x, y, z));
        }
    }
    lines.end("Nodes")
}

fn read_nodes_22(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the number of nodes")?;
    let count: usize = num(&t, 0, n, "number of nodes")?;
    for _ in 0..count {
        let (n, t) = lines.tokens("a node")?;
        let tag: u64 = num(&t, 0, n, "node tag")?;
        let (x, y, z) = coords(&t, n, 1)?;
        raw.nodes.push((tag, x, y, z));
    }
    lines.end("Nodes")
}

/// Stores one element of type `ty` with `nodes`; types other than 1 and 2 are counted.
fn push_element(
    raw: &mut Raw,
    ty: u32,
    line: usize,
    nodes: &[&str],
    phys: Vec<i64>,
    entity: i64,
) -> Result<()> {
    let need = match ty {
        1 => 2,
        2 => 3,
        _ => {
            *raw.skipped.entry(ty).or_insert(0) += 1;
            return Ok(());
        }
    };
    if nodes.len() != need {
        return invalid(format!(
            "line {line}: element type {ty} needs {need} nodes, got {}",
            nodes.len()
        ));
    }
    let nodes = (0..need)
        .map(|k| num::<u64>(nodes, k, line, "node tag"))
        .collect::<Result<Vec<u64>>>()?;
    let e = RawElement {
        line,
        nodes,
        physical: phys,
        entity,
    };
    if ty == 2 {
        raw.triangles.push(e);
    } else {
        raw.lines.push(e);
    }
    Ok(())
}

fn read_elements_41(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the element header")?;
    let blocks: usize = num(&t, 0, n, "number of element blocks")?;
    for _ in 0..blocks {
        let (n, t) = lines.tokens("an element block header")?;
        let dim: i32 = num(&t, 0, n, "entity dimension")?;
        let entity: i64 = num(&t, 1, n, "entity tag")?;
        let ty: u32 = num(&t, 2, n, "element type")?;
        let count: usize = num(&t, 3, n, "number of elements in block")?;
        let phys = raw
            .entities
            .get(&(dim, entity))
            .cloned()
            .unwrap_or_default();
        for _ in 0..count {
            let (n, t) = lines.tokens("an element")?;
            num::<u64>(&t, 0, n, "element tag")?;
            push_element(raw, ty, n, &t[1..], phys.clone(), entity)?;
        }
    }
    lines.end("Elements")
}

fn read_elements_22(lines: &mut Lines<'_>, raw: &mut Raw) -> Result<()> {
    let (n, t) = lines.tokens("the number of elements")?;
    let count: usize = num(&t, 0, n, "number of elements")?;
    for _ in 0..count {
        let (n, t) = lines.tokens("an element")?;
        num::<u64>(&t, 0, n, "element tag")?;
        let ty: u32 = num(&t, 1, n, "element type")?;
        let ntags: usize = num(&t, 2, n, "number of tags")?;
        if ntags > t.len().saturating_sub(3) {
            return invalid(format!("line {n}: too few element tags"));
        }
        let tags = (0..ntags)
            .map(|k| num::<i64>(&t, 3 + k, n, "element tag"))
            .collect::<Result<Vec<i64>>>()?;
        let phys = match tags.first() {
            Some(&p) if p != 0 => vec![p],
            _ => Vec::new(),
        };
        let entity = tags.get(1).copied().unwrap_or(0);
        push_element(raw, ty, n, &t[3 + ntags..], phys, entity)?;
    }
    lines.end("Elements")
}

fn build(raw: Raw, version: GmshVersion, scale: f64) -> Result<GmshImport> {
    if raw.triangles.is_empty() {
        return invalid("no 3-node triangles (element type 2) in the file".into());
    }
    let mut index: HashMap<u64, usize> = HashMap::with_capacity(raw.nodes.len());
    for (i, &(tag, ..)) in raw.nodes.iter().enumerate() {
        if index.insert(tag, i).is_some() {
            return invalid(format!("duplicate node tag {tag}"));
        }
    }
    let lookup = |tag: u64, line: usize| -> Result<usize> {
        index
            .get(&tag)
            .copied()
            .map_or_else(|| invalid(format!("line {line}: unknown node {tag}")), Ok)
    };

    // Regions: physical groups if any triangle has one, else entity tags.
    let with_phys = raw
        .triangles
        .iter()
        .filter(|e| !e.physical.is_empty())
        .count();
    if with_phys != 0 && with_phys != raw.triangles.len() {
        let e = raw.triangles.iter().find(|e| e.physical.is_empty());
        return invalid(format!(
            "line {}: triangle without a physical group while others have one",
            e.map_or(0, |e| e.line)
        ));
    }
    let use_phys = with_phys > 0;

    let mut used = vec![usize::MAX; raw.nodes.len()];
    let mut tri_nodes: Vec<[usize; 3]> = Vec::with_capacity(raw.triangles.len().min(1 << 20));
    let mut tri_region: Vec<u32> = Vec::with_capacity(tri_nodes.capacity());
    let mut seen: HashSet<[usize; 3]> = HashSet::new();
    for e in &raw.triangles {
        let mut t = [0usize; 3];
        for (k, &tag) in e.nodes.iter().enumerate() {
            t[k] = lookup(tag, e.line)?;
        }
        let mut key = t;
        key.sort_unstable();
        if key[0] == key[1] || key[1] == key[2] {
            return invalid(format!("line {}: triangle with a repeated node", e.line));
        }
        if !seen.insert(key) {
            continue;
        }
        let tag = if use_phys { e.physical[0] } else { e.entity };
        tri_region.push(tag_u32(tag, e.line, "region tag")?);
        tri_nodes.push(t);
        for v in t {
            used[v] = 0;
        }
    }
    let mut vertices = Vec::new();
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, &(_, x, y, z)) in raw.nodes.iter().enumerate() {
        if used[i] != usize::MAX {
            used[i] = vertices.len();
            let p = Point2::new(x * scale, y * scale);
            if !(p.x.is_finite() && p.y.is_finite()) {
                return invalid("scaled node coordinate is not finite".into());
            }
            vertices.push(p);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
    }
    let (mut lo, mut hi) = (vertices[0], vertices[0]);
    for p in &vertices {
        lo = Point2::new(lo.x.min(p.x), lo.y.min(p.y));
        hi = Point2::new(hi.x.max(p.x), hi.y.max(p.y));
    }
    let diameter = (hi.x - lo.x).hypot(hi.y - lo.y);
    if (z_max - z_min) * scale > 1e-9 * diameter {
        return invalid(format!(
            "nodes span z = {z_min} … {z_max}; only plane meshes (constant z) are supported"
        ));
    }

    let mut triangles = Vec::with_capacity(tri_nodes.len());
    for (k, t) in tri_nodes.iter().enumerate() {
        let [a, b, c] = t.map(|v| used[v]);
        let (pa, pb, pc) = (vertices[a], vertices[b], vertices[c]);
        let area2 = (pb.x - pa.x) * (pc.y - pa.y) - (pc.x - pa.x) * (pb.y - pa.y);
        if area2.is_nan() || area2 == 0.0 {
            return invalid(format!("triangle {k} has zero area"));
        }
        triangles.push(if area2 > 0.0 { [a, b, c] } else { [a, c, b] });
    }

    // Edges: count the triangles per edge and note whether its triangles differ in region.
    let mut edges: HashMap<[usize; 2], (usize, u32, bool)> = HashMap::new();
    for (t, tri) in triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            let e = edges
                .entry([a.min(b), a.max(b)])
                .or_insert((0, tri_region[t], false));
            e.0 += 1;
            if e.1 != tri_region[t] {
                e.2 = true;
            }
        }
    }
    if let Some((e, _)) = edges.iter().find(|(_, v)| v.0 > 2) {
        return invalid(format!(
            "mesh edge {}-{} is shared by more than two triangles (overlapping triangles)",
            e[0], e[1]
        ));
    }
    let mut segment_edges: Vec<[usize; 2]> = edges
        .iter()
        .filter(|(_, v)| v.0 == 1 || v.2)
        .map(|(e, _)| *e)
        .collect();

    let mut boundaries: BTreeMap<u32, Vec<[usize; 2]>> = BTreeMap::new();
    for e in &raw.lines {
        let a = lookup(e.nodes[0], e.line)?;
        let b = lookup(e.nodes[1], e.line)?;
        let (a, b) = (used[a], used[b]);
        let key = [a.min(b), a.max(b)];
        if a == usize::MAX || b == usize::MAX || !edges.contains_key(&key) {
            return invalid(format!(
                "line {}: line element is not an edge of a triangle",
                e.line
            ));
        }
        segment_edges.push(key);
        for &p in &e.physical {
            boundaries
                .entry(tag_u32(p, e.line, "physical tag")?)
                .or_default()
                .push(key);
        }
    }
    segment_edges.sort_unstable();
    segment_edges.dedup();

    let mut region_tags: Vec<u32> = tri_region.clone();
    region_tags.sort_unstable();
    region_tags.dedup();
    let regions = region_tags
        .into_iter()
        .map(|tag| GmshRegion {
            id: RegionId(tag),
            name: if use_phys {
                raw.names.get(&(2, i64::from(tag))).cloned()
            } else {
                None
            },
        })
        .collect();
    let boundaries = boundaries
        .into_iter()
        .map(|(tag, mut edges)| {
            edges.sort_unstable();
            edges.dedup();
            GmshBoundary {
                tag,
                name: raw.names.get(&(1, i64::from(tag))).cloned(),
                edges,
            }
        })
        .collect();

    Ok(GmshImport {
        mesh: Mesh {
            vertices,
            triangle_materials: tri_region.iter().map(|&r| MaterialId(r)).collect(),
            triangle_regions: tri_region.iter().map(|&r| RegionId(r)).collect(),
            triangles,
            segment_edges,
        },
        version,
        regions,
        boundaries,
        skipped_elements: raw.skipped.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_to_axis_moves_round_off_and_rejects_negative_r() {
        let msh = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n3\n1 -1e-15 0 0\n2 1 0 0\n\
                   3 0 1 0\n$EndNodes\n$Elements\n1\n1 2 2 7 1 1 2 3\n$EndElements\n";
        let mut imp = parse_msh(msh, 1.0).unwrap();
        imp.snap_to_axis().unwrap();
        assert_eq!(imp.mesh.vertices[0].x, 0.0);
        assert_eq!(imp.mesh.vertices[1].x, 1.0);
        let mut bad = parse_msh(&msh.replace("-1e-15", "-0.1"), 1.0).unwrap();
        assert!(format!("{:?}", bad.snap_to_axis().unwrap_err()).contains("axis"));
    }

    #[test]
    fn rejects_binary_and_unknown_versions() {
        let e = parse_msh("$MeshFormat\n4.1 1 8\n$EndMeshFormat\n", 1.0).unwrap_err();
        assert!(format!("{e:?}").contains("binary"));
        let e = parse_msh("$MeshFormat\n4.0 0 8\n$EndMeshFormat\n", 1.0).unwrap_err();
        assert!(format!("{e:?}").contains("version"));
        assert!(parse_msh("", 1.0).is_err());
        assert!(parse_msh("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", 0.0).is_err());
        let e = parse_msh("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n", 1.0).unwrap_err();
        assert!(format!("{e:?}").contains("no 3-node triangles"));
    }
}
