use super::{
    D4Symmetry, Error, INPUTS, OUTPUTS, Ordering, PACKED_WORDS, PackedH2, RING, TOPOLOGY, bounds,
    map_input, map_output,
};

// Independent padded-grid simulation; ring indexing is rebuilt here.
fn oracle(bits: u64, inputs: &[bool; INPUTS]) -> [u8; OUTPUTS] {
    let mut ring = [(0usize, 0usize); RING];
    let mut count = 0;
    for y in 0..10 {
        for x in 0..10 {
            if x == 0 || y == 0 || x == 9 || y == 9 {
                ring[count] = (x, y);
                count += 1;
            }
        }
    }
    let mut grid = [[false; 10]; 10];
    for y in 0..8 {
        for x in 0..8 {
            grid[y + 1][x + 1] = bits >> (y * 8 + x) & 1 != 0;
        }
    }
    let mut result = [0; OUTPUTS];
    for tick in 0..2 {
        for (r, &(x, y)) in ring.iter().enumerate() {
            let mut sum = 0;
            for (yy, row) in grid.iter().enumerate().skip(1).take(8) {
                for (xx, &v) in row.iter().enumerate().skip(1).take(8) {
                    if xx.abs_diff(x) <= 1 && yy.abs_diff(y) <= 1 {
                        sum += u8::from(v);
                    }
                }
            }
            result[tick * RING + r] = sum;
        }
        for (r, &(x, y)) in ring.iter().enumerate() {
            grid[y][x] = inputs[tick * RING + r];
        }
        let mut next = [[false; 10]; 10];
        for y in 1..=8 {
            for x in 1..=8 {
                let mut sum = 0;
                for (yy, row) in grid.iter().enumerate().skip(y - 1).take(3) {
                    for (xx, &v) in row.iter().enumerate().skip(x - 1).take(3) {
                        if xx != x || yy != y {
                            sum += u8::from(v);
                        }
                    }
                }
                next[y][x] = sum == 3 || grid[y][x] && sum == 2;
            }
        }
        grid = next;
    }
    for y in 0..8 {
        for x in 0..8 {
            result[72 + y * 8 + x] = u8::from(grid[y + 1][x + 1]);
        }
    }
    result
}
fn random(seed: &mut u64) -> u64 {
    *seed = seed.rotate_left(7).wrapping_add(1);
    *seed
}

fn local_ring_index(x: usize, y: usize) -> usize {
    if y == 0 {
        x
    } else if y == 9 {
        26 + x
    } else {
        10 + (y - 1) * 2 + usize::from(x == 9)
    }
}

// A scalar, nonrecursive local oracle; coordinates include a one-cell border.
fn local_first(bits: u64, inputs: &[bool; INPUTS], x: usize, y: usize) -> bool {
    let mut count = 0;
    for yy in y - 1..=y + 1 {
        for xx in x - 1..=x + 1 {
            if xx == x && yy == y {
                continue;
            }
            count += u8::from(if (1..=8).contains(&xx) && (1..=8).contains(&yy) {
                bits & (1 << ((yy - 1) * 8 + xx - 1)) != 0
            } else {
                inputs[local_ring_index(xx, yy)]
            });
        }
    }
    let alive = bits & (1 << ((y - 1) * 8 + x - 1)) != 0;
    count == 3 || alive && count == 2
}

fn local_oracle(bits: u64, inputs: &[bool; INPUTS], output: usize) -> u8 {
    if output < 72 {
        let index = output % RING;
        let (x, y) = if index < 10 {
            (index, 0)
        } else if index < 26 {
            (
                if (index - 10) & 1 == 0 { 0 } else { 9 },
                (index - 10) / 2 + 1,
            )
        } else {
            (index - 26, 9)
        };
        let mut count = 0;
        for yy in y.saturating_sub(1)..=(y + 1).min(9) {
            for xx in x.saturating_sub(1)..=(x + 1).min(9) {
                if (1..=8).contains(&xx) && (1..=8).contains(&yy) {
                    count += u8::from(if output < RING {
                        bits & (1 << ((yy - 1) * 8 + xx - 1)) != 0
                    } else {
                        local_first(bits, inputs, xx, yy)
                    });
                }
            }
        }
        count
    } else {
        let c = output - 72;
        let x = c % 8 + 1;
        let y = c / 8 + 1;
        let alive = local_first(bits, inputs, x, y);
        let mut count = 0;
        for yy in y - 1..=y + 1 {
            for xx in x - 1..=x + 1 {
                if xx == x && yy == y {
                    continue;
                }
                count += u8::from(if (1..=8).contains(&xx) && (1..=8).contains(&yy) {
                    local_first(bits, inputs, xx, yy)
                } else {
                    inputs[RING + local_ring_index(xx, yy)]
                });
            }
        }
        u8::from(count == 3 || alive && count == 2)
    }
}
fn tile(bits: u64, s: D4Symmetry) -> u64 {
    let mut result = 0;
    for c in 0..64 {
        let (x, y) = s.inverse().transform_coords(c % 8, c / 8, 7);
        if bits & (1 << c) != 0 {
            result |= 1 << (y * 8 + x);
        }
    }
    result
}

#[test]
fn exhaustive_local_oracle_and_bounds() -> Result<(), Error> {
    assert_eq!(std::mem::size_of::<PackedH2>(), 6400);
    let mut contract = PackedH2::new();
    assert_eq!(
        contract.build(0, bounds().build_work - 1),
        Err(Error::WorkLimit)
    );
    let mut seed = 0x123456789abcdef;
    for bits in [0, !0, 0xa521037de48c169b, random(&mut seed)] {
        let work = contract.build(bits, bounds().build_work)?;
        assert!(work.word_ops <= bounds().build_work);
        for (o, out) in TOPOLOGY.outputs.iter().enumerate() {
            for row in 0..1usize << out.len {
                let mut inputs = [false; INPUTS];
                for i in 0..out.len {
                    inputs[out.support[i]] = row & (1 << i) != 0;
                }
                let low = (contract.words[out.offset + row / 64] >> (row % 64)) & 1;
                let high = if out.planes == 2 {
                    (contract.words[out.offset + out.words + row / 64] >> (row % 64)) & 1
                } else {
                    0
                };
                assert_eq!(
                    u8::from(low != 0) | (u8::from(high != 0) << 1),
                    local_oracle(bits, &inputs, o),
                    "output {o}, row {row}"
                );
            }
        }
        for _ in 0..50 {
            let inputs = std::array::from_fn(|_| random(&mut seed) & 1 != 0);
            assert_eq!(contract.evaluate(&inputs), oracle(bits, &inputs));
        }
    }
    Ok(())
}

#[test]
fn symmetry_canonical_and_stabilizer() -> Result<(), Error> {
    let mut a = PackedH2::new();
    let mut b = PackedH2::new();
    let bits = 0x9c3401a5e2067b18;
    a.build(bits, bounds().build_work)?;
    assert_eq!(
        a.canonical(bounds().canonical_work - 1),
        Err(Error::WorkLimit)
    );
    let canonical = a.canonical(bounds().canonical_work)?;
    assert!(canonical.work.word_ops <= bounds().canonical_work);
    for (symmetry_index, s) in D4Symmetry::ALL.into_iter().enumerate() {
        for c in 0..64 {
            let (x, y) = s.inverse().transform_coords(c % 8, c / 8, 7);
            assert_eq!(map_output(s, 72 + c), Some(72 + y * 8 + x));
        }
        for i in 0..INPUTS {
            assert_eq!(
                map_input(s.inverse(), map_input(s, i).ok_or(Error::WorkLimit)?),
                Some(i)
            );
        }
        for i in 0..OUTPUTS {
            assert_eq!(
                map_output(s.inverse(), map_output(s, i).ok_or(Error::WorkLimit)?),
                Some(i)
            );
        }
        b.build(tile(bits, s), bounds().build_work)?;
        let (equal, work) = a.compare(&b, s, D4Symmetry::Identity, bounds().compare_work)?;
        assert_eq!(equal, Ordering::Equal);
        assert!(work.word_ops <= bounds().compare_work);
        let cb = b.canonical(bounds().canonical_work)?;
        let (packed, packed_work) =
            a.canonical_packed_metered(canonical.symmetry, bounds().materialize_work)?;
        assert!(packed_work.word_ops <= bounds().materialize_work);
        assert_eq!(packed, b.canonical_packed(cb.symmetry));
        assert_eq!(packed.words().len(), PACKED_WORDS);
        assert_eq!(
            a.compare(&b, canonical.symmetry, cb.symmetry, bounds().compare_work)?
                .0,
            Ordering::Equal
        );
        let (same, _) = a.compare(&a, s, D4Symmetry::Identity, bounds().compare_work)?;
        assert_eq!(
            canonical.stabilizer & (1 << symmetry_index) != 0,
            same == Ordering::Equal
        );
        let (same_canonical, _) = a.compare(&a, s, canonical.symmetry, bounds().compare_work)?;
        assert_eq!(
            canonical.aliases & (1 << symmetry_index) != 0,
            same_canonical == Ordering::Equal
        );
    }
    a.build(0, bounds().build_work)?;
    assert_eq!(a.canonical(bounds().canonical_work)?.stabilizer, 255);
    assert_eq!(a.canonical(bounds().canonical_work)?.aliases, 255);
    b.build(1, bounds().build_work)?;
    assert_ne!(
        a.compare(
            &b,
            D4Symmetry::Identity,
            D4Symmetry::Identity,
            bounds().compare_work
        )?
        .0,
        Ordering::Equal
    );
    assert_eq!(
        a.compare(
            &b,
            D4Symmetry::Identity,
            D4Symmetry::Identity,
            bounds().compare_work - 1,
        ),
        Err(Error::WorkLimit)
    );
    let mut seed = 0xabc123456789u64;
    for _ in 0..12 {
        let bits = random(&mut seed);
        a.build(bits, bounds().build_work)?;
        let canonical = a.canonical(bounds().canonical_work)?;
        for s in D4Symmetry::ALL {
            b.build(tile(bits, s), bounds().build_work)?;
            let other = b.canonical(bounds().canonical_work)?;
            assert_eq!(
                a.canonical_packed(canonical.symmetry),
                b.canonical_packed(other.symmetry)
            );
            let (ordering, work) = a.compare(&b, s, D4Symmetry::Identity, bounds().compare_work)?;
            assert_eq!(ordering, Ordering::Equal);
            assert!(work.word_ops <= bounds().compare_work);
            assert!(other.work.word_ops <= bounds().canonical_work);
        }
    }
    Ok(())
}
