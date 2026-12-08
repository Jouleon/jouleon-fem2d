//! Import of 2D drawings from DXF files (ASCII, file text only) as closed shapes for the free
//! geometry editor ([`crate::custom`]).
//!
//! The caller reads the file and passes its text; nothing here does I/O. The parser is written
//! from the format description (no third-party DXF code). A DXF file is a sequence of line
//! pairs: an integer group code and its value.
//!
//! **Read content.** From the `HEADER` section only `$INSUNITS` (group 70) is read. From the
//! `ENTITIES` section (all other sections, e.g. `BLOCKS`, are skipped):
//!
//! - `LINE`: start (10, 20), end (11, 21).
//! - `ARC`: centre (10, 20), radius (40), start and end angle (50, 51) in degrees; the arc runs
//!   counter-clockwise from start to end (equal angles: a full circle).
//! - `CIRCLE`: centre (10, 20), radius (40).
//! - `LWPOLYLINE`: flags (70, bit 1 = closed), vertices (repeated 10, 20) with a bulge (42) per
//!   vertex: the segment to the next vertex is an arc with the included angle 4·atan(bulge),
//!   positive = counter-clockwise.
//! - `POLYLINE` + `VERTEX` … `SEQEND`: 2D polylines with the same flag and bulge semantics.
//!   3D polylines and meshes (flag bits 8, 16, 64) are skipped and counted; vertices with flag
//!   bit 16 (spline frame control points) are ignored.
//!
//! The layer of an entity is group 8 (default `"0"`). z coordinates are ignored. Entities in
//! paper space (group 67 = 1) are ignored and not counted. `ARC`, `CIRCLE`, `LWPOLYLINE` and
//! `POLYLINE` coordinates are in the object coordinate system (OCS) of the extrusion direction
//! (210, 220, 230): a direction of −z mirrors x; an entity with a tilted extrusion direction is
//! skipped and counted under its type. Every other entity type (`TEXT`, `HATCH`, `DIMENSION`,
//! `SPLINE`, `ELLIPSE`, `INSERT`, …) is skipped and counted in
//! [`DxfImport::skipped_entities`].
//!
//! **Arcs** (arc entities and bulge segments) become polygon chords: an arc with the included
//! angle θ gets ceil(|θ| / [`DxfOptions::max_chord_angle_rad`]) equal segments (at least 1;
//! a ratio within 10⁻⁹ of an integer is rounded down to it, so a half circle at 2π/64 gets
//! exactly 32). The arc end points are exact (bulge) or evaluated from the angles (`ARC`).
//!
//! **Loops.** Closed polylines and circles are loops on their own. `LINE`, `ARC` and open
//! polylines are joined into closed loops at end points that lie within the join tolerance of
//! each other (the first end point found is the joined position). A clean loop has exactly two
//! entity ends at every node; more than two is an error (branching node). A chain that does not
//! close is skipped and counted in [`DxfImport::open_chains`]. An entity whose points all lie
//! within the tolerance of each other (zero length) is dropped. The layer of a chained loop is
//! the layer of its first entity in the file.
//!
//! **Shapes.** Every loop becomes one [`DxfShape`], in the file order of the loop's first
//! entity. `CIRCLE` entities become [`ShapeGeometry::Circle`] (segments left to the editor);
//! every other loop becomes a [`ShapeGeometry::Polygon`]: consecutive points within the join
//! tolerance are merged, it is oriented counter-clockwise, has no repeated closing vertex, must
//! be simple (no self-intersection or self-touching) and must have a non-zero area
//! (|A| > 10⁻¹² · (largest bounding-box side)²). All coordinates are multiplied by
//! [`DxfOptions::scale`], so the output is in m. Overlap or nesting between different loops is
//! not checked here; the free-geometry model does that when it is built.
//!
//! Reference: Autodesk, "DXF Reference" (AutoCAD 2012 and later), sections "HEADER Section
//! Group Codes" (`$INSUNITS`), "ENTITIES Section" (LINE, ARC, CIRCLE, LWPOLYLINE, POLYLINE,
//! VERTEX) and "Object Coordinate Systems (OCS)" (arbitrary axis algorithm).

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use jouleon_core::{Error, Result};

use crate::custom::ShapeGeometry;

/// Largest number of segments a full circle may get from [`DxfOptions::max_chord_angle_rad`]
/// (bounds memory use).
const MAX_SEGMENTS_FULL_CIRCLE: f64 = 1.0e6;

/// Import options.
#[derive(Debug, Clone, PartialEq)]
pub struct DxfOptions {
    /// Length of one drawing unit in m (finite, > 0); e.g. 1e-3 for a drawing in mm. See
    /// [`DxfImport::suggested_scale`] for the value from the file header. Default 1.
    pub scale: f64,
    /// Arc discretisation: largest included angle of one polygon segment, rad, in
    /// [2π·10⁻⁶, π/2] (the lower bound limits a full circle to 10⁶ segments). Default 2π/64.
    pub max_chord_angle_rad: f64,
    /// Join tolerance for end points and duplicate points, in drawing units (finite, ≥ 0);
    /// 0 selects 10⁻⁹ × drawing extent (the largest side of the bounding box of all imported
    /// points). Default 0.
    pub join_tolerance: f64,
}

impl Default for DxfOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            max_chord_angle_rad: 2.0 * PI / 64.0,
            join_tolerance: 0.0,
        }
    }
}

/// One closed shape imported from the drawing.
#[derive(Debug, Clone, PartialEq)]
pub struct DxfShape {
    /// Layer name (group 8) of the entity, or of the first entity of a chained loop.
    pub layer: String,
    /// Geometry in m: [`ShapeGeometry::Circle`] (with `segments: None`) for `CIRCLE` entities,
    /// otherwise [`ShapeGeometry::Polygon`], counter-clockwise, without a repeated closing
    /// vertex and without duplicate consecutive points.
    pub geometry: ShapeGeometry,
}

/// Result of [`parse_dxf`].
#[derive(Debug, Clone, PartialEq)]
pub struct DxfImport {
    /// Closed shapes in file order (of the first entity of each loop).
    pub shapes: Vec<DxfShape>,
    /// `$INSUNITS` header value (drawing unit code), if present.
    pub insunits: Option<i32>,
    /// Length of one drawing unit in m from `$INSUNITS`: 1 in 0.0254, 2 ft 0.3048, 3 mi
    /// 1609.344, 4 mm 10⁻³, 5 cm 10⁻², 6 m 1, 7 km 10³, 8 µin 2.54·10⁻⁸, 9 mil 2.54·10⁻⁵,
    /// 10 yd 0.9144, 11 Å 10⁻¹⁰, 12 nm 10⁻⁹, 13 µm 10⁻⁶, 14 dm 0.1, 15 dam 10, 16 hm 100;
    /// `None` for 0 (unitless), other codes or no header value. Not applied: pass it as
    /// [`DxfOptions::scale`] if wanted.
    pub suggested_scale: Option<f64>,
    /// Number of chains of `LINE`/`ARC`/open-polyline entities that did not close (skipped).
    pub open_chains: usize,
    /// Skipped entity types in the `ENTITIES` section (unsupported types, 3D polylines,
    /// tilted extrusion directions) with their counts, sorted by type name.
    pub skipped_entities: Vec<(String, usize)>,
}

fn invalid<T>(msg: String) -> Result<T> {
    Err(Error::InvalidParameter(format!("dxf: {msg}")))
}

fn short(s: &str) -> String {
    s.chars().take(40).collect()
}

/// Length of one drawing unit in m for an `$INSUNITS` code.
fn unit_scale(code: i32) -> Option<f64> {
    match code {
        1 => Some(0.0254),
        2 => Some(0.3048),
        3 => Some(1609.344),
        4 => Some(1e-3),
        5 => Some(1e-2),
        6 => Some(1.0),
        7 => Some(1e3),
        8 => Some(2.54e-8),
        9 => Some(2.54e-5),
        10 => Some(0.9144),
        11 => Some(1e-10),
        12 => Some(1e-9),
        13 => Some(1e-6),
        14 => Some(0.1),
        15 => Some(10.0),
        16 => Some(100.0),
        _ => None,
    }
}

/// One group code / value pair; `line` is the 1-based line number of the value.
#[derive(Debug, Clone, Copy)]
struct Pair<'a> {
    code: i32,
    value: &'a str,
    line: usize,
}

impl Pair<'_> {
    fn f64(&self) -> Result<f64> {
        match self.value.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => invalid(format!(
                "line {}: invalid number '{}' (group code {})",
                self.line,
                short(self.value),
                self.code
            )),
        }
    }

    fn int(&self) -> Result<i64> {
        self.value.parse::<i64>().or_else(|_| {
            invalid(format!(
                "line {}: invalid integer '{}' (group code {})",
                self.line,
                short(self.value),
                self.code
            ))
        })
    }
}

fn tokenize(text: &str) -> Result<Vec<Pair<'_>>> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.starts_with("AutoCAD Binary DXF") {
        return invalid("binary DXF is not supported (save the drawing as ASCII DXF)".into());
    }
    let lines: Vec<&str> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    let mut pairs = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let code_str = lines[i].trim();
        if code_str.is_empty() && lines[i..].iter().all(|l| l.trim().is_empty()) {
            break;
        }
        let Ok(code) = code_str.parse::<i32>() else {
            return invalid(format!(
                "line {}: invalid group code '{}'",
                i + 1,
                short(code_str)
            ));
        };
        let Some(value) = lines.get(i + 1) else {
            return invalid(format!("line {}: group code {code} without a value", i + 1));
        };
        let value = value.trim();
        pairs.push(Pair {
            code,
            value,
            line: i + 2,
        });
        if code == 0 && value == "EOF" {
            break;
        }
        i += 2;
    }
    Ok(pairs)
}

/// An entity of the `ENTITIES` section: its type and the pairs after the type.
struct Entity<'a> {
    kind: String,
    pairs: Vec<Pair<'a>>,
}

impl<'a> Entity<'a> {
    fn first(&self, code: i32) -> Option<&Pair<'a>> {
        self.pairs.iter().find(|p| p.code == code)
    }

    fn f64_or(&self, code: i32, default: f64) -> Result<f64> {
        self.first(code).map_or(Ok(default), Pair::f64)
    }

    fn int_or(&self, code: i32, default: i64) -> Result<i64> {
        self.first(code).map_or(Ok(default), Pair::int)
    }

    fn layer(&self) -> String {
        self.first(8)
            .map_or_else(|| "0".to_string(), |p| p.value.to_string())
    }

    fn paper_space(&self) -> Result<bool> {
        Ok(self.int_or(67, 0)? == 1)
    }

    /// Sign of x of the OCS (1 for +z, −1 for −z), `None` for a tilted extrusion direction.
    fn ocs_x_sign(&self) -> Result<Option<f64>> {
        let nx = self.f64_or(210, 0.0)?;
        let ny = self.f64_or(220, 0.0)?;
        let nz = self.f64_or(230, 1.0)?;
        let n = (nx * nx + ny * ny + nz * nz).sqrt();
        if n == 0.0 {
            return Ok(Some(1.0));
        }
        if nx.abs() <= 1e-9 * n && ny.abs() <= 1e-9 * n {
            Ok(Some(if nz < 0.0 { -1.0 } else { 1.0 }))
        } else {
            Ok(None)
        }
    }

    fn radius(&self) -> Result<f64> {
        let Some(p) = self.first(40) else {
            return invalid(format!("{} without a radius (group code 40)", self.kind));
        };
        let r = p.f64()?;
        if r <= 0.0 {
            return invalid(format!(
                "line {}: {} radius {r} must be > 0",
                p.line, self.kind
            ));
        }
        Ok(r)
    }
}

/// Header value and the entities of the `ENTITIES` section.
fn sections<'a>(pairs: &[Pair<'a>]) -> Result<(Option<i32>, Vec<Entity<'a>>)> {
    let mut insunits = None;
    let mut entities: Vec<Entity<'a>> = Vec::new();
    let mut section: Option<&str> = None;
    let mut header_var: &str = "";
    let mut k = 0;
    while k < pairs.len() {
        let p = pairs[k];
        k += 1;
        if p.code == 0 {
            match p.value {
                "EOF" => break,
                "SECTION" => {
                    let name = match pairs.get(k) {
                        Some(n) if n.code == 2 => {
                            k += 1;
                            n.value
                        }
                        _ => {
                            return invalid(format!(
                                "line {}: SECTION without a name (group code 2)",
                                p.line
                            ))
                        }
                    };
                    section = Some(name);
                    header_var = "";
                    continue;
                }
                "ENDSEC" => {
                    section = None;
                    continue;
                }
                _ => {}
            }
        }
        match section {
            Some("HEADER") => {
                if p.code == 9 {
                    header_var = p.value;
                } else if p.code == 70 && header_var == "$INSUNITS" {
                    let v = p.int()?;
                    insunits = Some(i32::try_from(v).or_else(|_| {
                        invalid(format!("line {}: $INSUNITS {v} out of range", p.line))
                    })?);
                }
            }
            Some("ENTITIES") => {
                if p.code == 0 {
                    entities.push(Entity {
                        kind: p.value.to_ascii_uppercase(),
                        pairs: Vec::new(),
                    });
                } else if let Some(e) = entities.last_mut() {
                    e.pairs.push(p);
                }
            }
            _ => {}
        }
    }
    Ok((insunits, entities))
}

/// Number of equal segments for an arc with the included angle `angle` (rad, ≥ 0).
fn arc_segments(angle: f64, max_angle: f64) -> usize {
    // Bounded by the option validation: angle < 2π + ε, max_angle ≥ 2π·10⁻⁶.
    ((angle / max_angle - 1e-9).ceil().max(1.0)) as usize
}

/// Appends the points of the bulge arc from `p0` to `p1` (without `p0`, with exactly `p1`).
fn bulge_points(p0: [f64; 2], p1: [f64; 2], bulge: f64, max_angle: f64, out: &mut Vec<[f64; 2]>) {
    let (dx, dy) = (p1[0] - p0[0], p1[1] - p0[1]);
    let c = dx.hypot(dy);
    if bulge != 0.0 && c > 0.0 {
        let theta = 4.0 * bulge.atan();
        // Centre: on the left of the chord for a counter-clockwise arc (θ > 0, |θ| < π).
        let d = 0.5 * c / (0.5 * theta).tan();
        let center = [
            0.5 * (p0[0] + p1[0]) - dy / c * d,
            0.5 * (p0[1] + p1[1]) + dx / c * d,
        ];
        let r = (p0[0] - center[0]).hypot(p0[1] - center[1]);
        let a0 = (p0[1] - center[1]).atan2(p0[0] - center[0]);
        let n = arc_segments(theta.abs(), max_angle);
        for k in 1..n {
            let a = a0 + theta * k as f64 / n as f64;
            out.push([center[0] + r * a.cos(), center[1] + r * a.sin()]);
        }
    }
    out.push(p1);
}

/// Points of a polyline from its vertices (x, y, bulge) in the OCS; closed: the last point
/// returns to the first and is not repeated.
fn polyline_points(verts: &[(f64, f64, f64)], closed: bool, max_angle: f64) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    let Some(&(x0, y0, _)) = verts.first() else {
        return out;
    };
    out.push([x0, y0]);
    let m = verts.len();
    let segments = if closed { m } else { m - 1 };
    for i in 0..segments {
        let (xa, ya, bulge) = verts[i];
        let (xb, yb, _) = verts[(i + 1) % m];
        bulge_points([xa, ya], [xb, yb], bulge, max_angle, &mut out);
    }
    if closed && out.len() > 1 {
        out.pop();
    }
    out
}

/// A loop before validation, in drawing units.
enum RawLoop {
    Polygon(Vec<[f64; 2]>),
    Circle { center: [f64; 2], radius: f64 },
}

/// Geometry gathered from the entities, in drawing units (WCS).
#[derive(Default)]
struct Gathered {
    /// Open pieces to chain: (file order, layer, points).
    pieces: Vec<(usize, String, Vec<[f64; 2]>)>,
    /// Loops on their own: (file order, layer, loop).
    loops: Vec<(usize, String, RawLoop)>,
    skipped: BTreeMap<String, usize>,
}

impl Gathered {
    fn skip(&mut self, kind: &str) {
        *self.skipped.entry(kind.to_string()).or_insert(0) += 1;
    }

    fn polyline(&mut self, order: usize, layer: String, pts: Vec<[f64; 2]>, closed: bool) {
        if closed {
            self.loops.push((order, layer, RawLoop::Polygon(pts)));
        } else {
            self.pieces.push((order, layer, pts));
        }
    }
}

fn mirror(pts: &mut [[f64; 2]], sx: f64) {
    for p in pts {
        p[0] *= sx;
    }
}

fn gather(entities: &[Entity<'_>], max_angle: f64) -> Result<Gathered> {
    let mut g = Gathered::default();
    let mut k = 0;
    while k < entities.len() {
        let e = &entities[k];
        k += 1;
        let order = k;
        let mut vertices: Vec<&Entity<'_>> = Vec::new();
        if e.kind == "POLYLINE" {
            while k < entities.len() && entities[k].kind == "VERTEX" {
                vertices.push(&entities[k]);
                k += 1;
            }
            if k < entities.len() && entities[k].kind == "SEQEND" {
                k += 1;
            }
        }
        if e.paper_space()? {
            continue;
        }
        let ocs = match e.kind.as_str() {
            "ARC" | "CIRCLE" | "LWPOLYLINE" | "POLYLINE" => match e.ocs_x_sign()? {
                Some(sx) => sx,
                None => {
                    g.skip(&e.kind);
                    continue;
                }
            },
            _ => 1.0,
        };
        match e.kind.as_str() {
            "LINE" => {
                let p0 = [e.f64_or(10, 0.0)?, e.f64_or(20, 0.0)?];
                let p1 = [e.f64_or(11, 0.0)?, e.f64_or(21, 0.0)?];
                g.pieces.push((order, e.layer(), vec![p0, p1]));
            }
            "ARC" => {
                let (cx, cy) = (e.f64_or(10, 0.0)?, e.f64_or(20, 0.0)?);
                let r = e.radius()?;
                let start = e.f64_or(50, 0.0)?;
                let end = e.f64_or(51, 0.0)?;
                let mut sweep_deg = (end - start).rem_euclid(360.0);
                if sweep_deg == 0.0 {
                    sweep_deg = 360.0;
                }
                let a0 = start.to_radians();
                let theta = sweep_deg.to_radians();
                let n = arc_segments(theta, max_angle);
                let mut pts: Vec<[f64; 2]> = (0..=n)
                    .map(|j| {
                        let a = a0 + theta * j as f64 / n as f64;
                        [cx + r * a.cos(), cy + r * a.sin()]
                    })
                    .collect();
                mirror(&mut pts, ocs);
                g.pieces.push((order, e.layer(), pts));
            }
            "CIRCLE" => {
                let center = [ocs * e.f64_or(10, 0.0)?, e.f64_or(20, 0.0)?];
                let radius = e.radius()?;
                g.loops
                    .push((order, e.layer(), RawLoop::Circle { center, radius }));
            }
            "LWPOLYLINE" => {
                let closed = e.int_or(70, 0)? & 1 == 1;
                let mut verts: Vec<(f64, f64, f64)> = Vec::new();
                for p in &e.pairs {
                    match p.code {
                        10 => verts.push((p.f64()?, 0.0, 0.0)),
                        20 | 42 => {
                            let v = p.f64()?;
                            let Some(last) = verts.last_mut() else {
                                return invalid(format!(
                                    "line {}: LWPOLYLINE group code {} before the first vertex \
                                     (group code 10)",
                                    p.line, p.code
                                ));
                            };
                            if p.code == 20 {
                                last.1 = v;
                            } else {
                                last.2 = v;
                            }
                        }
                        _ => {}
                    }
                }
                let mut pts = polyline_points(&verts, closed, max_angle);
                mirror(&mut pts, ocs);
                g.polyline(order, e.layer(), pts, closed);
            }
            "POLYLINE" => {
                let flags = e.int_or(70, 0)?;
                if flags & (8 | 16 | 64) != 0 {
                    g.skip("POLYLINE");
                    continue;
                }
                let mut verts: Vec<(f64, f64, f64)> = Vec::new();
                for v in vertices {
                    if v.paper_space()? || v.int_or(70, 0)? & 16 != 0 {
                        continue;
                    }
                    verts.push((v.f64_or(10, 0.0)?, v.f64_or(20, 0.0)?, v.f64_or(42, 0.0)?));
                }
                let closed = flags & 1 == 1;
                let mut pts = polyline_points(&verts, closed, max_angle);
                mirror(&mut pts, ocs);
                g.polyline(order, e.layer(), pts, closed);
            }
            other => g.skip(other),
        }
    }
    Ok(g)
}

/// End-point nodes, merged within the tolerance through a uniform grid.
struct Nodes {
    tol: f64,
    cell: f64,
    grid: HashMap<(i64, i64), Vec<usize>>,
    pos: Vec<[f64; 2]>,
}

impl Nodes {
    fn new(tol: f64) -> Self {
        Self {
            tol,
            cell: if tol > 0.0 { tol } else { 1.0 },
            grid: HashMap::new(),
            pos: Vec::new(),
        }
    }

    fn key(&self, p: [f64; 2]) -> (i64, i64) {
        // `as` saturates for huge ratios; the distance test below keeps the result correct.
        (
            (p[0] / self.cell).floor() as i64,
            (p[1] / self.cell).floor() as i64,
        )
    }

    fn node(&mut self, p: [f64; 2]) -> usize {
        let (ix, iy) = self.key(p);
        for dx in -1i64..=1 {
            for dy in -1i64..=1 {
                let key = (ix.saturating_add(dx), iy.saturating_add(dy));
                if let Some(list) = self.grid.get(&key) {
                    for &n in list {
                        let q = self.pos[n];
                        if (p[0] - q[0]).hypot(p[1] - q[1]) <= self.tol {
                            return n;
                        }
                    }
                }
            }
        }
        let id = self.pos.len();
        self.pos.push(p);
        self.grid.entry((ix, iy)).or_default().push(id);
        id
    }
}

fn close(a: [f64; 2], b: [f64; 2], tol: f64) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) <= tol
}

/// Removes consecutive points within `tol` (keeps the first of each run).
fn dedup(pts: &mut Vec<[f64; 2]>, tol: f64) {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts.iter() {
        if out.last().is_none_or(|&q| !close(p, q, tol)) {
            out.push(p);
        }
    }
    *pts = out;
}

/// Joins the open pieces into loops: (file order, layer, points) and the open-chain count.
#[allow(clippy::type_complexity)]
fn chain(
    pieces: Vec<(usize, String, Vec<[f64; 2]>)>,
    tol: f64,
) -> Result<(Vec<(usize, String, RawLoop)>, usize)> {
    let mut nodes = Nodes::new(tol);
    let mut ends: Vec<(usize, usize)> = Vec::new();
    let mut kept: Vec<(usize, String, Vec<[f64; 2]>)> = Vec::new();
    for (order, layer, mut pts) in pieces {
        dedup(&mut pts, tol);
        if pts.len() < 2 {
            continue; // zero length
        }
        let last = pts.len() - 1;
        let a = nodes.node(pts[0]);
        let b = nodes.node(pts[last]);
        pts[0] = nodes.pos[a];
        pts[last] = nodes.pos[b];
        ends.push((a, b));
        kept.push((order, layer, pts));
    }
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nodes.pos.len()];
    for (i, &(a, b)) in ends.iter().enumerate() {
        adj[a].push((i, false));
        adj[b].push((i, true));
    }
    if let Some((n, list)) = adj.iter().enumerate().find(|(_, l)| l.len() > 2) {
        let p = nodes.pos[n];
        return invalid(format!(
            "branching node at ({}, {}) (drawing units): {} entity ends meet there (layer '{}')",
            p[0],
            p[1],
            list.len(),
            kept[list[0].0].1
        ));
    }
    let next = |node: usize, used: &[bool]| adj[node].iter().copied().find(|&(j, _)| !used[j]);
    let mut used = vec![false; kept.len()];
    let mut loops = Vec::new();
    let mut open = 0;
    for i in 0..kept.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let (start, mut cur) = ends[i];
        let mut pts = kept[i].2.clone();
        let closed = loop {
            if cur == start {
                break true;
            }
            let Some((j, at_end)) = next(cur, &used) else {
                break false;
            };
            used[j] = true;
            let piece = &kept[j].2;
            if at_end {
                pts.extend(piece.iter().rev().skip(1));
                cur = ends[j].0;
            } else {
                pts.extend(piece.iter().skip(1));
                cur = ends[j].1;
            }
        };
        if closed {
            pts.pop(); // the start point again
            loops.push((kept[i].0, kept[i].1.clone(), RawLoop::Polygon(pts)));
        } else {
            // Walk the chain backwards from the start so it is counted once.
            let mut cur = start;
            while let Some((j, at_end)) = next(cur, &used) {
                used[j] = true;
                cur = if at_end { ends[j].0 } else { ends[j].1 };
            }
            open += 1;
        }
    }
    Ok((loops, open))
}

fn signed_area(v: &[[f64; 2]]) -> f64 {
    let n = v.len();
    0.5 * (0..n)
        .map(|i| {
            let (a, b) = (v[i], v[(i + 1) % n]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// `p` (collinear with a–b) lies on the closed segment a–b.
fn on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Closed segments p1–p2 and p3–p4 share at least one point.
fn segments_meet(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]) -> bool {
    let d1 = orient(p3, p4, p1);
    let d2 = orient(p3, p4, p2);
    let d3 = orient(p1, p2, p3);
    let d4 = orient(p1, p2, p4);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    (d1 == 0.0 && on_segment(p3, p4, p1))
        || (d2 == 0.0 && on_segment(p3, p4, p2))
        || (d3 == 0.0 && on_segment(p1, p2, p3))
        || (d4 == 0.0 && on_segment(p1, p2, p4))
}

/// The closed polygon `v` (≥ 3 distinct consecutive vertices) is simple: non-adjacent edges
/// share no point and adjacent edges do not fold back onto each other.
fn is_simple(v: &[[f64; 2]]) -> bool {
    let n = v.len();
    for i in 0..n {
        let (a, b, c) = (v[i], v[(i + 1) % n], v[(i + 2) % n]);
        let fold = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0.0;
        if orient(a, b, c) == 0.0 && fold {
            return false;
        }
    }
    if n <= 3 {
        return true;
    }
    let edge = |i: usize| (v[i], v[(i + 1) % n]);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        let (a, b) = edge(i);
        let (c, d) = edge(j);
        a[0].min(b[0]).total_cmp(&c[0].min(d[0]))
    });
    for (p, &i) in order.iter().enumerate() {
        let (a, b) = edge(i);
        let x_max = a[0].max(b[0]);
        let (y_min, y_max) = (a[1].min(b[1]), a[1].max(b[1]));
        for &j in &order[p + 1..] {
            let (c, d) = edge(j);
            if c[0].min(d[0]) > x_max {
                break;
            }
            if j == (i + 1) % n || i == (j + 1) % n {
                continue;
            }
            if c[1].max(d[1]) < y_min || c[1].min(d[1]) > y_max {
                continue;
            }
            if segments_meet(a, b, c, d) {
                return false;
            }
        }
    }
    true
}

/// Validates a polygon loop (drawing units) and returns it scaled to m, counter-clockwise.
fn finish_polygon(
    mut pts: Vec<[f64; 2]>,
    tol: f64,
    scale: f64,
    layer: &str,
    number: usize,
) -> Result<Vec<[f64; 2]>> {
    dedup(&mut pts, tol);
    while pts.len() > 1 && close(pts[0], pts[pts.len() - 1], tol) {
        pts.pop();
    }
    for p in &mut pts {
        p[0] *= scale;
        p[1] *= scale;
    }
    let zero = || {
        invalid(format!(
            "loop {number} on layer '{layer}' has zero area ({} distinct points)",
            pts.len()
        ))
    };
    if pts.len() < 3 {
        return zero();
    }
    let area = signed_area(&pts);
    let (mut lo, mut hi) = (pts[0], pts[0]);
    for p in &pts {
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let flat = 1e-12 * ext * ext;
    if !is_simple(&pts) {
        // A loop on one straight line folds back on itself: report it as zero area.
        let (p0, far) = (pts[0], pts[pts.len() / 2]);
        if pts.iter().all(|&p| orient(p0, far, p).abs() <= flat) {
            return zero();
        }
        return invalid(format!(
            "loop {number} on layer '{layer}' intersects itself (not a simple polygon)"
        ));
    }
    if area.abs() <= flat {
        return zero();
    }
    if area < 0.0 {
        pts.reverse();
    }
    Ok(pts)
}

/// Parses the text of an ASCII DXF file into closed shapes in m (see the module
/// documentation for the supported entities, chaining and validation).
///
/// `text`: the whole file content (`\n` or `\r\n` line endings). `options`: scale (m per
/// drawing unit), arc discretisation and join tolerance.
///
/// Errors ([`Error::InvalidParameter`], with the 1-based line number where it applies):
/// options out of range, binary DXF, an invalid group code or number, a missing value, a
/// non-positive radius, a branching node (named by its position in drawing units), a loop
/// with zero area or a self-intersecting loop (named by layer and 1-based loop number in
/// [`DxfImport::shapes`] order).
pub fn parse_dxf(text: &str, options: &DxfOptions) -> Result<DxfImport> {
    let scale = options.scale;
    if !(scale.is_finite() && scale > 0.0) {
        return invalid(format!("scale {scale} must be finite and > 0 (m per unit)"));
    }
    let max_angle = options.max_chord_angle_rad;
    if !(2.0 * PI / MAX_SEGMENTS_FULL_CIRCLE..=0.5 * PI).contains(&max_angle) {
        return invalid(format!(
            "max_chord_angle_rad {max_angle} must be in [2π·1e-6, π/2]"
        ));
    }
    let join = options.join_tolerance;
    if !(join.is_finite() && join >= 0.0) {
        return invalid(format!(
            "join_tolerance {join} must be finite and >= 0 (drawing units)"
        ));
    }

    let pairs = tokenize(text)?;
    let (insunits, entities) = sections(&pairs)?;
    let Gathered {
        pieces,
        mut loops,
        skipped,
    } = gather(&entities, max_angle)?;

    let tol = if join > 0.0 {
        join
    } else {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        let mut add = |p: [f64; 2]| {
            lo = [lo[0].min(p[0]), lo[1].min(p[1])];
            hi = [hi[0].max(p[0]), hi[1].max(p[1])];
        };
        for (_, _, pts) in &pieces {
            pts.iter().for_each(|&p| add(p));
        }
        for (_, _, l) in &loops {
            match l {
                RawLoop::Polygon(pts) => pts.iter().for_each(|&p| add(p)),
                RawLoop::Circle { center, radius } => {
                    add([center[0] - radius, center[1] - radius]);
                    add([center[0] + radius, center[1] + radius]);
                }
            }
        }
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        if ext.is_finite() && ext > 0.0 {
            1e-9 * ext
        } else {
            0.0
        }
    };

    let (chained, open_chains) = chain(pieces, tol)?;
    loops.extend(chained);
    loops.sort_by_key(|(order, _, _)| *order);

    let mut shapes = Vec::with_capacity(loops.len());
    for (k, (_, layer, l)) in loops.into_iter().enumerate() {
        let geometry = match l {
            RawLoop::Circle { center, radius } => ShapeGeometry::Circle {
                center: [center[0] * scale, center[1] * scale],
                radius: radius * scale,
                segments: None,
            },
            RawLoop::Polygon(pts) => ShapeGeometry::Polygon {
                vertices: finish_polygon(pts, tol, scale, &layer, k + 1)?,
            },
        };
        shapes.push(DxfShape { layer, geometry });
    }

    Ok(DxfImport {
        shapes,
        insunits,
        suggested_scale: insunits.and_then(unit_scale),
        open_chains,
        skipped_entities: skipped.into_iter().collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal DXF with an ENTITIES section holding `body` (pairs, one item per line).
    fn dxf(body: &str) -> String {
        format!("0\nSECTION\n2\nENTITIES\n{body}0\nENDSEC\n0\nEOF\n")
    }

    fn line(layer: &str, a: [f64; 2], b: [f64; 2]) -> String {
        format!(
            "0\nLINE\n8\n{layer}\n10\n{}\n20\n{}\n30\n0.0\n11\n{}\n21\n{}\n31\n0.0\n",
            a[0], a[1], b[0], b[1]
        )
    }

    fn arc(c: [f64; 2], r: f64, start_deg: f64, end_deg: f64) -> String {
        format!(
            "0\nARC\n8\n0\n10\n{}\n20\n{}\n40\n{r}\n50\n{start_deg}\n51\n{end_deg}\n",
            c[0], c[1]
        )
    }

    fn polygon(s: &DxfShape) -> &[[f64; 2]] {
        match &s.geometry {
            ShapeGeometry::Polygon { vertices } => vertices,
            g => panic!("expected a polygon, got {g:?}"),
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    /// Area of the regular n-gon inscribed in a circle of radius r: n/2 · r² · sin(2π/n).
    fn inscribed(n: usize, r: f64) -> f64 {
        0.5 * n as f64 * r * r * (2.0 * PI / n as f64).sin()
    }

    fn parse(text: &str) -> DxfImport {
        parse_dxf(text, &DxfOptions::default()).unwrap()
    }

    fn err_text(text: &str) -> String {
        match parse_dxf(text, &DxfOptions::default()) {
            Err(Error::InvalidParameter(m)) => m,
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
    }

    #[test]
    fn dxf_square_from_shuffled_lines() {
        let s = 7.0;
        let body = [
            line("core", [s, s], [s, 0.0]),
            line("other", [0.0, 0.0], [0.0, s]),
            line("x", [s, 0.0], [0.0, 0.0]),
            line("y", [s, s], [0.0, s]),
        ]
        .concat();
        let opts = DxfOptions {
            scale: 1e-3,
            ..DxfOptions::default()
        };
        let imp = parse_dxf(&dxf(&body), &opts).unwrap();
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "core");
        let v = polygon(&imp.shapes[0]);
        assert_eq!(v.len(), 4);
        let side = s * 1e-3;
        assert!(rel(signed_area(v), side * side) < 1e-12);
        assert_eq!(imp.open_chains, 0);
        assert!(imp.skipped_entities.is_empty());
        assert_eq!(imp.insunits, None);
        assert_eq!(imp.suggested_scale, None);
    }

    #[test]
    fn dxf_circle_entity() {
        let body = "0\nCIRCLE\n8\nwire\n10\n2.5\n20\n-1.0\n30\n0\n40\n0.75\n";
        let opts = DxfOptions {
            scale: 1e-3,
            ..DxfOptions::default()
        };
        let imp = parse_dxf(&dxf(body), &opts).unwrap();
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "wire");
        match imp.shapes[0].geometry {
            ShapeGeometry::Circle {
                center,
                radius,
                segments,
            } => {
                assert!(rel(center[0], 2.5e-3) < 1e-15);
                assert!(rel(center[1], -1.0e-3) < 1e-15);
                assert!(rel(radius, 0.75e-3) < 1e-15);
                assert_eq!(segments, None);
            }
            ref g => panic!("expected a circle, got {g:?}"),
        }
    }

    #[test]
    fn dxf_circle_with_negative_extrusion_is_mirrored() {
        // OCS of the normal (0, 0, −1): x_wcs = −x_ocs (arbitrary axis algorithm).
        let body = "0\nCIRCLE\n10\n2.0\n20\n1.0\n40\n0.5\n210\n0\n220\n0\n230\n-1\n";
        let imp = parse(&dxf(body));
        match imp.shapes[0].geometry {
            ShapeGeometry::Circle { center, .. } => assert_eq!(center, [-2.0, 1.0]),
            ref g => panic!("expected a circle, got {g:?}"),
        }
    }

    #[test]
    fn dxf_slot_from_lines_and_arcs() {
        // Straight part l, width w, half circles of radius w/2 at both ends.
        let (l, w) = (10.0, 4.0);
        let r = 0.5 * w;
        let body = [
            line("slot", [0.0, 0.0], [l, 0.0]),
            arc([0.0, r], r, 90.0, 270.0),
            line("slot", [l, w], [0.0, w]),
            arc([l, r], r, -90.0, 90.0),
        ]
        .concat();
        let imp = parse(&dxf(&body));
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "slot");
        let v = polygon(&imp.shapes[0]);
        // Default chord angle 2π/64: n = 64 segments for a full circle, 32 per half.
        let n = 64;
        assert_eq!(v.len(), 4 + 2 * (n / 2 - 1));
        let deficit = r * r * (PI - 0.5 * n as f64 * (2.0 * PI / n as f64).sin());
        let expected = w * l + PI * r * r - deficit;
        assert!(rel(signed_area(v), expected) < 1e-12);
    }

    #[test]
    fn dxf_lwpolyline_bulge_circle() {
        let r = 3.0;
        let body = format!(
            "0\nLWPOLYLINE\n8\nbulge\n90\n2\n70\n1\n10\n{r}\n20\n0\n42\n1.0\n10\n{}\n20\n0\n42\n1.0\n",
            -r
        );
        let imp = parse(&dxf(&body));
        let v = polygon(&imp.shapes[0]);
        assert_eq!(v.len(), 64);
        assert!(rel(signed_area(v), inscribed(64, r)) < 1e-12);
        // The arc through the top: positive bulge from (r, 0) to (−r, 0) is counter-clockwise.
        assert!(v.iter().any(|p| (p[1] - r).abs() < 1e-12));
    }

    #[test]
    fn dxf_polyline_vertex_rectangle() {
        let body = "0\nPOLYLINE\n8\nrect\n66\n1\n10\n0\n20\n0\n30\n0\n70\n1\n\
                    0\nVERTEX\n8\nrect\n10\n0\n20\n0\n\
                    0\nVERTEX\n8\nrect\n10\n5\n20\n0\n\
                    0\nVERTEX\n8\nrect\n10\n5\n20\n2\n\
                    0\nVERTEX\n8\nrect\n10\n0\n20\n2\n\
                    0\nSEQEND\n8\nrect\n";
        let imp = parse(&dxf(body));
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "rect");
        let v = polygon(&imp.shapes[0]);
        assert_eq!(v, &[[0.0, 0.0], [5.0, 0.0], [5.0, 2.0], [0.0, 2.0]]);
        assert!(imp.skipped_entities.is_empty());
    }

    #[test]
    fn dxf_3d_polyline_skipped() {
        let body = "0\nPOLYLINE\n70\n9\n0\nVERTEX\n10\n0\n20\n0\n0\nVERTEX\n10\n1\n20\n0\n\
                    0\nVERTEX\n10\n1\n20\n1\n0\nSEQEND\n";
        let imp = parse(&dxf(body));
        assert!(imp.shapes.is_empty());
        assert_eq!(imp.skipped_entities, vec![("POLYLINE".to_string(), 1)]);
    }

    #[test]
    fn dxf_insunits_mm() {
        let text = format!(
            "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1015\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n{}",
            dxf(&line("0", [0.0, 0.0], [1.0, 0.0]))
        );
        let imp = parse(&text);
        assert_eq!(imp.insunits, Some(4));
        assert_eq!(imp.suggested_scale, Some(1e-3));
        assert_eq!(imp.open_chains, 1);
    }

    #[test]
    fn dxf_skipped_entities_counted_and_sorted() {
        let body = "0\nTEXT\n8\n0\n10\n0\n20\n0\n40\n1\n1\nhello\n\
                    0\nSPLINE\n8\n0\n70\n8\n\
                    0\nTEXT\n8\n0\n10\n1\n20\n1\n40\n1\n1\nworld\n";
        let imp = parse(&dxf(body));
        assert!(imp.shapes.is_empty());
        assert_eq!(
            imp.skipped_entities,
            vec![("SPLINE".to_string(), 1), ("TEXT".to_string(), 2)]
        );
    }

    #[test]
    fn dxf_open_chain_counted() {
        // An L made of two lines (open), started in its middle piece order, plus a closed
        // triangle.
        let body = [
            line("0", [1.0, 0.0], [1.0, 1.0]),
            line("0", [0.0, 0.0], [1.0, 0.0]),
            line("t", [5.0, 0.0], [6.0, 0.0]),
            line("t", [6.0, 0.0], [5.0, 1.0]),
            line("t", [5.0, 1.0], [5.0, 0.0]),
        ]
        .concat();
        let imp = parse(&dxf(&body));
        assert_eq!(imp.open_chains, 1);
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "t");
        assert!(rel(signed_area(polygon(&imp.shapes[0])), 0.5) < 1e-12);
    }

    #[test]
    fn dxf_branching_node_is_error() {
        let body = [
            line("0", [0.0, 0.0], [1.0, 0.0]),
            line("0", [1.0, 0.0], [1.0, 1.0]),
            line("0", [1.0, 1.0], [0.0, 0.0]),
            line("0", [1.0, 0.0], [2.0, 0.0]),
        ]
        .concat();
        let m = err_text(&dxf(&body));
        assert!(m.contains("branching node at (1, 0)"), "{m}");
    }

    #[test]
    fn dxf_crlf_line_endings_and_padded_codes() {
        let s = 2.0;
        let body = [
            line("0", [0.0, 0.0], [s, 0.0]),
            line("0", [s, 0.0], [s, s]),
            line("0", [s, s], [0.0, s]),
            line("0", [0.0, s], [0.0, 0.0]),
        ]
        .concat();
        let lf = dxf(&body);
        // CRLF and group codes right-aligned in three columns as many writers do.
        let crlf: String = lf
            .split('\n')
            .enumerate()
            .map(|(i, l)| {
                if i % 2 == 0 && !l.is_empty() {
                    format!("{l:>3}\r\n")
                } else {
                    format!("{l}\r\n")
                }
            })
            .collect();
        let imp = parse(&crlf);
        assert_eq!(imp.shapes.len(), 1);
        assert!(rel(signed_area(polygon(&imp.shapes[0])), s * s) < 1e-12);
    }

    #[test]
    fn dxf_paper_space_entity_ignored() {
        let body = format!(
            "0\nCIRCLE\n67\n1\n8\n0\n10\n0\n20\n0\n40\n1\n0\nTEXT\n67\n1\n1\nnote\n{}",
            "0\nCIRCLE\n8\nmodel\n10\n0\n20\n0\n40\n2\n"
        );
        let imp = parse(&dxf(&body));
        assert_eq!(imp.shapes.len(), 1);
        assert_eq!(imp.shapes[0].layer, "model");
        assert!(imp.skipped_entities.is_empty());
    }

    #[test]
    fn dxf_malformed_number_names_line() {
        // Lines: 1 "0", 2 "SECTION", 3 "2", 4 "ENTITIES", 5 "0", 6 "LINE", 7 "8", 8 "0",
        // 9 "10", 10 "1.2.3".
        let m = err_text(&dxf("0\nLINE\n8\n0\n10\n1.2.3\n20\n0\n11\n1\n21\n0\n"));
        assert!(m.contains("line 10"), "{m}");
        assert!(m.contains("1.2.3"), "{m}");
    }

    #[test]
    fn dxf_clockwise_input_is_counter_clockwise() {
        // Closed LWPOLYLINE given clockwise: (0,0) → (0,3) → (4,3) → (4,0).
        let body = "0\nLWPOLYLINE\n8\ncw\n90\n4\n70\n1\n10\n0\n20\n0\n10\n0\n20\n3\n\
                    10\n4\n20\n3\n10\n4\n20\n0\n";
        let imp = parse(&dxf(body));
        let v = polygon(&imp.shapes[0]);
        assert!(rel(signed_area(v), 12.0) < 1e-12);
        assert_eq!(v.len(), 4);
    }

    #[test]
    fn dxf_self_intersection_names_layer_and_loop() {
        // Bow-tie (0,0) → (3,2) → (3,0) → (0,2): edges 1 and 3 cross at (1.8, 1.2).
        let body = "0\nCIRCLE\n8\nok\n10\n10\n20\n10\n40\n1\n\
                    0\nLWPOLYLINE\n8\nbow\n90\n4\n70\n1\n10\n0\n20\n0\n10\n3\n20\n2\n\
                    10\n3\n20\n0\n10\n0\n20\n2\n";
        let m = err_text(&dxf(body));
        assert!(m.contains("loop 2 on layer 'bow'"), "{m}");
        assert!(m.contains("intersects itself"), "{m}");
    }

    #[test]
    fn dxf_zero_area_loop_is_error() {
        let body = "0\nLWPOLYLINE\n8\nflat\n90\n3\n70\n1\n10\n0\n20\n0\n10\n1\n20\n0\n\
                    10\n2\n20\n0\n";
        let m = err_text(&dxf(body));
        assert!(m.contains("zero area"), "{m}");
    }

    #[test]
    fn dxf_full_circle_arc_and_join_tolerance() {
        // An ARC with equal start and end angle is a full circle; a square drawn with one gap
        // of 0.01 units closes only with a join tolerance ≥ 0.01.
        let r = 1.5;
        let imp = parse(&dxf(&arc([0.0, 0.0], r, 30.0, 30.0)));
        let v = polygon(&imp.shapes[0]);
        assert_eq!(v.len(), 64);
        assert!(rel(signed_area(v), inscribed(64, r)) < 1e-12);

        let gap = 0.01;
        let body = [
            line("0", [0.0, 0.0], [1.0, 0.0]),
            line("0", [1.0, gap], [1.0, 1.0]),
            line("0", [1.0, 1.0], [0.0, 1.0]),
            line("0", [0.0, 1.0], [0.0, 0.0]),
        ]
        .concat();
        assert_eq!(parse(&dxf(&body)).open_chains, 1);
        let opts = DxfOptions {
            join_tolerance: 0.02,
            ..DxfOptions::default()
        };
        let imp = parse_dxf(&dxf(&body), &opts).unwrap();
        assert_eq!(imp.open_chains, 0);
        assert_eq!(imp.shapes.len(), 1);
    }

    #[test]
    fn dxf_options_validated() {
        let text = dxf("");
        for opts in [
            DxfOptions {
                scale: 0.0,
                ..DxfOptions::default()
            },
            DxfOptions {
                scale: f64::NAN,
                ..DxfOptions::default()
            },
            DxfOptions {
                max_chord_angle_rad: 0.0,
                ..DxfOptions::default()
            },
            DxfOptions {
                max_chord_angle_rad: 2.0,
                ..DxfOptions::default()
            },
            DxfOptions {
                join_tolerance: -1.0,
                ..DxfOptions::default()
            },
            DxfOptions {
                join_tolerance: f64::INFINITY,
                ..DxfOptions::default()
            },
        ] {
            assert!(parse_dxf(&text, &opts).is_err(), "{opts:?}");
        }
        assert!(parse_dxf(&text, &DxfOptions::default()).is_ok());
    }

    #[test]
    fn dxf_entities_outside_entities_section_ignored() {
        let text = format!(
            "0\nSECTION\n2\nBLOCKS\n0\nBLOCK\n2\nb\n{}0\nENDBLK\n0\nENDSEC\n{}",
            "0\nCIRCLE\n10\n0\n20\n0\n40\n1\n",
            dxf("")
        );
        let imp = parse(&text);
        assert!(imp.shapes.is_empty());
        assert!(imp.skipped_entities.is_empty());
    }
}
