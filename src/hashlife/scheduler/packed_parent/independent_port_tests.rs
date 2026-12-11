use crate::RequiredExt;

#[test]
fn labelled_corner_port_cannot_be_replaced_by_equal_population_edge_port() {
    // The fixed tile has two live neighbors of its north-west cell. Both
    // inputs contain one live exterior bit, but only the corner is adjacent
    // to that cell; D4 preserves corner-versus-edge and cannot map the ports.
    let tile = (1_u64 << 1) | (1_u64 << 8);
    let mut corner = [0_u8; 36];
    let mut edge = [0_u8; 36];
    corner[0] = 1;
    edge[4] = 1;
    assert_eq!(corner.iter().sum::<u8>(), edge.iter().sum::<u8>());
    let corner_result =
        super::separator::separator_step_8(tile, 1, corner).or_invariant("valid corner labels");
    let edge_result =
        super::separator::separator_step_8(tile, 1, edge).or_invariant("valid edge labels");
    assert_eq!(corner_result & 1, 1);
    assert_eq!(edge_result & 1, 0);
    assert_ne!(corner_result, edge_result);
}

#[test]
fn projective_port_permutation_is_not_a_physical_life_symmetry() {
    use crate::bitgrid::BitGrid;

    // The 24 labels run clockwise from the top-left corner of a 7×7 square.
    let perimeter = |label: usize| -> (i64, i64) {
        match label {
            0..=6 => (i64::try_from(label).or_invariant("label"), 0),
            7..=12 => (6, i64::try_from(label - 6).or_invariant("label")),
            13..=18 => (i64::try_from(18 - label).or_invariant("label"), 6),
            19..=23 => (0, i64::try_from(24 - label).or_invariant("label")),
            _ => crate::invariant_failure!("perimeter label out of range"),
        }
    };
    // h(z) = (8z + 15)/(8z + 18) on P¹(F23), with 23 as infinity.
    let h = |label: usize| -> usize {
        if label == 23 {
            return 1;
        }
        let denominator = (8 * label + 18) % 23;
        if denominator == 0 {
            return 23;
        }
        let inverse = (1..23)
            .find(|candidate| denominator * candidate % 23 == 1)
            .or_invariant("nonzero field element has an inverse");
        ((8 * label + 15) * inverse) % 23
    };
    let input_labels = [23, 0, 1];
    assert_eq!(input_labels.map(h), [1, 20, 0]);
    let input = BitGrid::from_cells(&input_labels.map(perimeter));
    let transported = BitGrid::from_cells(&input_labels.map(|label| perimeter(h(label))));
    assert!(crate::life::step_grid(&input).get(0, 0));
    let (x, y) = perimeter(h(0));
    assert_eq!((x, y), (0, 4));
    assert!(!crate::life::step_grid(&transported).get(x, y));
}
