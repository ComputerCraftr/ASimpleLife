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

#[test]
fn literal_shared_seam_replays_separate_degree_two_from_mod_two() {
    use crate::bitgrid::BitGrid;

    let fixtures = [
        (
            [
                "11121211112",
                "11111111111",
                "11112122221",
                "11211121111",
                "11121212212",
                "11112211211",
                "21111111112",
                "11211111121",
                "12211111122",
            ],
            25_u32,
            [[4_u32, 7], [7, 4]],
            16_u8,
            [44, 44],
        ),
        (
            [
                "11121221211",
                "11112111121",
                "21112111111",
                "22111111111",
                "12111112112",
                "11211111111",
                "11121211111",
                "11122121121",
                "12112111111",
            ],
            2_u32,
            [[3_u32, 7], [5, 7]],
            11_u8,
            [0, 33],
        ),
    ];
    for (rows, modulus, weights, witness, expected_disagreements) in fixtures {
        let mut disagreements = [0, 0];
        let mut legal = 0;
        for assignment in 0_u16..256 {
            if (assignment & 1) != ((assignment >> 1) & 1) {
                continue;
            }
            legal += 1;
            let mut cells = Vec::new();
            for (y, row) in rows.iter().enumerate() {
                for (x, value) in row.bytes().enumerate() {
                    if value == b'2' && !(x == 5 && (1..=8).contains(&y)) {
                        cells.push((
                            i64::try_from(x).or_invariant("x"),
                            i64::try_from(y).or_invariant("y"),
                        ));
                    }
                }
            }
            for bit in 0..8 {
                if assignment & (1 << bit) != 0 {
                    cells.push((5, i64::from(bit) + 1));
                }
            }
            let mut grid = BitGrid::from_cells(&cells);
            for _ in 0..4 {
                grid = crate::life::step_grid(&grid);
            }
            let outputs = [u32::from(grid.get(4, 4)), u32::from(grid.get(6, 4))];
            let mut coefficients = [[0_u32; 2]; 2];
            for (column, weight) in weights.iter().enumerate() {
                let value = outputs[0] * weight[0] + outputs[1] * weight[1];
                coefficients[0][column] = value % modulus;
                coefficients[1][column] = (value * value.saturating_sub(1) / 2) % modulus;
            }
            for order in 0..2 {
                disagreements[order] +=
                    usize::from(coefficients[order][0] != coefficients[order][1]);
            }
            if assignment == u16::from(witness) {
                assert_eq!(outputs, [1, 0]);
                assert_eq!(
                    coefficients[1],
                    if modulus == 25 { [6, 21] } else { [1, 0] }
                );
            }
            if modulus == 2 && assignment == 48 {
                assert_eq!(outputs, [0, 0], "supplied v=48 is not the literal witness");
            }
        }
        assert_eq!(legal, 128);
        assert_eq!(disagreements, expected_disagreements);
    }
}
