//! Verification of the Gmsh `.msh` import (V12-FEM-03): hand-written unit squares split into
//! two physical surfaces (v4.1 and v2.2) with exact areas and tags, and robustness against
//! malformed input (never a panic).

use jouleon_fem2d::gmsh::{parse_msh, GmshVersion};
use jouleon_fem2d::RegionId;
use proptest::prelude::*;

/// Unit square split at x = 0.5 into the physical surfaces "left" (tag 1) and "right" (tag 2),
/// bottom edge in the physical curve "bottom" (tag 3), plus one point element (type 15) that
/// the import skips. Node 5 is written before node 4 on purpose (tags need not be ordered).
const SQUARE_V41: &str = r#"$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
3
1 3 "bottom"
2 1 "left"
2 2 "right"
$EndPhysicalNames
$Entities
1 1 2 0
1 0 0 0 0
1 0 0 0 1 0 0 1 3 2 1 2
1 0 0 0 0.5 1 0 1 1 4 1 2 3 4
2 0.5 0 0 1 1 0 1 2 4 5 6 7 8
$EndEntities
$Nodes
2 6 1 6
2 1 0 4
1
2
5
4
0 0 0
0.5 0 0
0.5 1 0
0 1 0
2 2 0 2
3
6
1 0 0
1 1 0
$EndNodes
$Elements
4 7 1 7
1 1 1 2
1 1 2
2 2 3
2 1 2 2
3 1 2 5
4 1 5 4
2 2 2 2
5 2 3 6
6 2 5 6
0 1 15 1
7 1
$EndElements
$NodeData
1
"ignored"
$EndNodeData
"#;

/// The same square (1 m side) in MSH 2.2, coordinates in mm (imported with scale 1e-3). Triangle 6 is
/// written clockwise; the import orients it counter-clockwise.
const SQUARE_V22: &str = r#"$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
3
1 3 "bottom"
2 1 "left"
2 2 "right"
$EndPhysicalNames
$Nodes
6
1 0 0 0
2 500 0 0
3 1000 0 0
4 0 1000 0
5 500 1000 0
6 1000 1000 0
$EndNodes
$Elements
7
1 1 2 3 1 1 2
2 1 2 3 1 2 3
3 2 2 1 1 1 2 5
4 2 2 1 1 1 5 4
5 2 2 2 2 2 3 6
6 2 2 2 2 2 6 5
7 15 2 0 1 1
$EndElements
"#;

#[test]
fn v41_square_has_exact_areas_and_tags() {
    let m = parse_msh(SQUARE_V41, 1.0).unwrap();
    assert_eq!(m.version, GmshVersion::V4_1);
    assert_eq!(m.mesh.vertices.len(), 6);
    assert_eq!(m.mesh.triangles.len(), 4);
    let left = m.region_id("left").unwrap();
    let right = m.region_id("right").unwrap();
    assert_eq!((left, right), (RegionId(1), RegionId(2)));
    assert_eq!(m.mesh.region_area(left), 0.5);
    assert_eq!(m.mesh.region_area(right), 0.5);
    assert_eq!(m.mesh.area(), 1.0);
    assert!((0..4).all(|t| m.mesh.triangle_area(t) > 0.0));
    assert_eq!(m.skipped_elements, vec![(15, 1)]);
    // Bottom: 3 vertices on y = 0.
    let bottom = m.boundary("bottom").unwrap();
    assert_eq!(bottom.tag, 3);
    let v = bottom.vertices();
    assert_eq!(v.len(), 3);
    assert!(v.iter().all(|&i| m.mesh.vertices[i].y == 0.0));
    // Segment edges: 6 outer boundary edges + 1 interface edge at x = 0.5.
    assert_eq!(m.mesh.segment_edges.len(), 7);
    // The mesh works with the rest of the crate: uniform refinement keeps the areas.
    let fine = m.mesh.refine_uniform().unwrap();
    assert_eq!(fine.region_area(left), 0.5);
}

#[test]
fn physical_curve_carries_a_thermal_boundary() {
    // "bottom" (y = 0) at 20 °C through its 1D physical group, the top edge y = 1 at 30 °C by
    // segment, adiabatic sides: T = 20 + 10·y exactly (linear, P1-exact), and the heat flow
    // λ·ΔT/H·width = 2·10 = 20 W/m enters at the top and leaves at the bottom.
    use jouleon_fem2d::thermal::{
        solve_thermal, BoundarySelection, ThermalBoundary, ThermalCondition, ThermalProblem,
    };
    use jouleon_fem2d::Point2;
    let m = parse_msh(SQUARE_V41, 1.0).unwrap();
    let mut lambda: Vec<_> = m
        .mesh
        .triangle_materials
        .iter()
        .map(|&id| (id, 2.0))
        .collect();
    lambda.sort_by_key(|x| x.0 .0);
    lambda.dedup();
    let bcs = [
        ThermalBoundary {
            selection: m.boundary("bottom").unwrap().thermal_selection(),
            condition: ThermalCondition::FixedTemperature { t_c: 20.0 },
        },
        ThermalBoundary {
            selection: BoundarySelection::Segment {
                from: Point2::new(0.0, 1.0),
                to: Point2::new(1.0, 1.0),
            },
            condition: ThermalCondition::FixedTemperature { t_c: 30.0 },
        },
    ];
    let s = solve_thermal(&ThermalProblem {
        mesh: &m.mesh,
        lambda: &lambda,
        q: &[],
        q_triangle: None,
        boundaries: &bcs,
    })
    .unwrap();
    for (p, t) in m.mesh.vertices.iter().zip(&s.t_c) {
        assert!((t - (20.0 + 10.0 * p.y)).abs() < 1e-9);
    }
    assert!((s.boundary_heat_w_per_m[0] - 20.0).abs() < 1e-9);
}

#[test]
fn v22_square_in_mm_has_exact_areas_and_tags() {
    let m = parse_msh(SQUARE_V22, 1e-3).unwrap();
    assert_eq!(m.version, GmshVersion::V2_2);
    let left = m.region_id("left").unwrap();
    let right = m.region_id("right").unwrap();
    // 1000 mm × 1000 mm = 1 m²; 500·1e-3 and 1000·1e-3 are exact in binary floating point.
    assert_eq!(m.mesh.region_area(left), 0.5);
    assert_eq!(m.mesh.region_area(right), 0.5);
    assert!((0..4).all(|t| m.mesh.triangle_area(t) > 0.0));
    assert_eq!(m.skipped_elements, vec![(15, 1)]);
    assert_eq!(m.boundary("bottom").unwrap().edges.len(), 2);
    assert_eq!(m.mesh.segment_edges.len(), 7);
    assert_eq!(m.mesh.triangle_materials[0].0, m.mesh.triangle_regions[0].0);
}

#[test]
fn entity_tags_are_regions_without_physical_groups() {
    // Physical tag 0 on every triangle: the elementary tags (1 and 7) become the regions.
    let text = SQUARE_V22
        .replace("3 2 2 1 1 1 2 5", "3 2 2 0 1 1 2 5")
        .replace("4 2 2 1 1 1 5 4", "4 2 2 0 1 1 5 4")
        .replace("5 2 2 2 2 2 3 6", "5 2 2 0 7 2 3 6")
        .replace("6 2 2 2 2 2 6 5", "6 2 2 0 7 2 6 5");
    let m = parse_msh(&text, 1.0).unwrap();
    let ids: Vec<u32> = m.regions.iter().map(|r| r.id.0).collect();
    assert_eq!(ids, vec![1, 7]);
    assert!(m.regions.iter().all(|r| r.name.is_none()));
    assert_eq!(m.mesh.region_area(RegionId(7)), 500.0 * 1000.0);
}

#[test]
fn malformed_files_give_errors() {
    let cases = [
        (
            SQUARE_V22.replace("6 1000 1000 0", "6 1000 nan 0"),
            "non-finite",
        ),
        (
            SQUARE_V22.replace("5 2 2 2 2 2 3 6", "5 2 2 2 2 2 3 9"),
            "unknown node 9",
        ),
        (SQUARE_V22.replace("$EndNodes", ""), "expected $EndNodes"),
        (SQUARE_V22.replace("4 0 1000 0", "4 0 1000 5"), "plane"),
        (
            SQUARE_V22
                .replace("3 1000 0 0", "3 500 0 0")
                .replace("6 1000 1000 0", "6 500 1000 0"),
            "zero area",
        ),
        (
            SQUARE_V22.replace("2 1 2 3 1 2 3", "2 1 2 3 1 1 6"),
            "not an edge",
        ),
        (
            SQUARE_V22.replace("5 2 2 2 2", "5 2 2 0 2"),
            "without a physical group",
        ),
        (SQUARE_V22.replace("2.2 0 8", "2.2 1 8"), "binary"),
        (
            SQUARE_V41[..SQUARE_V41.find("5 2 3 6").unwrap()].to_string(),
            "unexpected end",
        ),
    ];
    for (text, needle) in cases {
        let e = format!("{:?}", parse_msh(&text, 1.0).unwrap_err());
        assert!(e.contains(needle), "expected '{needle}' in {e}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Truncation at any point never panics.
    #[test]
    fn truncated_files_never_panic(cut in 0usize..2000, v41 in any::<bool>()) {
        let text = if v41 { SQUARE_V41 } else { SQUARE_V22 };
        let cut = cut.min(text.len());
        let _ = parse_msh(&text[..cut], 1.0);
    }

    /// Replacing a piece of the file by garbage never panics.
    #[test]
    fn garbage_never_panics(
        at in 0usize..2000,
        len in 0usize..40,
        garbage in "[ -~\n]{0,40}",
        v41 in any::<bool>(),
    ) {
        let text = if v41 { SQUARE_V41 } else { SQUARE_V22 };
        let at = at.min(text.len());
        let end = (at + len).min(text.len());
        let s = format!("{}{}{}", &text[..at], garbage, &text[end..]);
        let _ = parse_msh(&s, 1.0);
    }

    /// Replacing one token by a random number (huge counts, negative tags, …) never panics.
    #[test]
    fn random_numbers_never_panic(k in 0usize..200, value in any::<i64>(), v41 in any::<bool>()) {
        let text = if v41 { SQUARE_V41 } else { SQUARE_V22 };
        let mut tokens: Vec<String> = text.split(' ').map(str::to_string).collect();
        let k = k % tokens.len();
        tokens[k] = value.to_string();
        let _ = parse_msh(&tokens.join(" "), 1.0);
    }

    /// Arbitrary text never panics.
    #[test]
    fn arbitrary_text_never_panics(s in "\\PC{0,200}") {
        let _ = parse_msh(&s, 1.0);
        let _ = parse_msh(&format!("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n{s}"), 1.0);
        let _ = parse_msh(&format!("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n{s}"), 1.0);
    }
}
