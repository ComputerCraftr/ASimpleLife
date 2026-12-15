use super::{
    Children, CompareError, Expanded, MortonCompare, NormalizeError, Occurrence, OrbitStore,
    Ordering, ParentCursor, fingerprint,
};
use crate::RequiredExt;
use crate::hashlife::Symmetry;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Record {
    children: Option<Children>,
    stabilizer: u8,
}

struct FixtureStore {
    records: Vec<Record>,
    keys: HashMap<Children, u32>,
    collide: bool,
    forbid_expansion: bool,
    inconsistent_complete: bool,
    collision_keys: Vec<(Children, u32)>,
}

impl FixtureStore {
    fn new() -> Self {
        Self {
            records: vec![
                Record {
                    children: None,
                    stabilizer: 255
                };
                2
            ],
            keys: HashMap::new(),
            collide: false,
            forbid_expansion: false,
            inconsistent_complete: false,
            collision_keys: Vec::new(),
        }
    }

    fn leaf(alive: bool) -> Occurrence {
        Occurrence::new(u32::from(alive), Symmetry::Identity).or_invariant("leaf")
    }

    fn parent(&mut self, children: Children, slice: usize) -> Occurrence {
        let mut cursor = ParentCursor::<_, false>::new(children);
        let mut steps = 0;
        loop {
            steps += 1;
            assert!(steps < 1_000_000, "bounded fixture must make progress");
            let mut budget = slice;
            let result = cursor
                .step(self, &mut budget)
                .or_invariant("parent interns");
            assert!(budget <= slice);
            if let Some(result) = result {
                return result;
            }
        }
    }

    fn bits(&self, occurrence: Occurrence, size: usize) -> u64 {
        let mut pending = vec![(occurrence, 0, 0, size)];
        let mut bits = 0;
        while let Some((node, x, y, width)) = pending.pop() {
            if width == 1 {
                if node.orbit() == 1 {
                    bits |= 1 << (y * size + x);
                }
                continue;
            }
            let expanded = self.expand(node);
            assert!(matches!(expanded, Some(Expanded::Children(_))));
            let Some(Expanded::Children(children)) = expanded else {
                return 0;
            };
            let half = width / 2;
            for (i, child) in children.into_iter().enumerate() {
                pending.push((child, x + (i % 2) * half, y + (i / 2) * half, half));
            }
        }
        bits
    }
}

impl OrbitStore for FixtureStore {
    type Probe = usize;
    type Error = ();

    fn expand(&self, occurrence: Occurrence) -> Option<Expanded<Occurrence>> {
        assert!(!self.forbid_expansion, "parent key opened a child");
        let record = self
            .records
            .get(usize::try_from(occurrence.orbit()).ok()?)?;
        let Some(children) = record.children else {
            return Some(Expanded::Leaf(occurrence.orbit() == 1));
        };
        let action = occurrence.frame();
        let permutation = action.inverse().quadrant_perm();
        let mut physical = children;
        for (i, index) in permutation.into_iter().enumerate() {
            physical[i] = self.transform(children[index], action)?;
        }
        Some(Expanded::Children(physical))
    }

    fn transform(&self, occurrence: Occurrence, action: Symmetry) -> Option<Occurrence> {
        let record = self
            .records
            .get(usize::try_from(occurrence.orbit()).ok()?)?;
        occurrence.transform(action, record.stabilizer)
    }

    fn supports_complete_comparison(&self) -> bool {
        self.inconsistent_complete
    }

    fn compare_complete(&self, _left: Occurrence, _right: Occurrence) -> Option<Ordering> {
        self.inconsistent_complete.then_some(Ordering::Equal)
    }

    fn intern_step(
        &mut self,
        children: Children,
        stabilizer: u8,
        supplied: u64,
        probe: &mut Option<usize>,
        budget: &mut usize,
    ) -> Result<Option<u32>, ()> {
        assert_eq!(supplied, fingerprint(children));
        if self.collide {
            let mut index = probe.unwrap_or(0);
            while *budget > 0 && index < self.collision_keys.len() {
                *budget -= 1;
                let (key, orbit) = self.collision_keys[index];
                if key == children {
                    assert_eq!(
                        self.records[usize::try_from(orbit).or_invariant("orbit")].stabilizer,
                        stabilizer
                    );
                    return Ok(Some(orbit));
                }
                index += 1;
            }
            *probe = Some(index);
            if *budget == 0 {
                return Ok(None);
            }
            *budget -= 1;
            let orbit = u32::try_from(self.records.len()).or_invariant("fixture capacity");
            self.records.push(Record {
                children: Some(children),
                stabilizer,
            });
            self.collision_keys.push((children, orbit));
            return Ok(Some(orbit));
        }
        *budget -= 1;
        if let Some(&orbit) = self.keys.get(&children) {
            assert_eq!(
                self.records[usize::try_from(orbit).or_invariant("orbit")].stabilizer,
                stabilizer
            );
            return Ok(Some(orbit));
        }
        let orbit = u32::try_from(self.records.len()).or_invariant("fixture capacity");
        self.records.push(Record {
            children: Some(children),
            stabilizer,
        });
        self.keys.insert(children, orbit);
        Ok(Some(orbit))
    }
}

fn morton4(bits: u64) -> u16 {
    let mut word = 0_u16;
    for q in 0..4 {
        for child in 0..4 {
            let x = (q % 2) * 2 + child % 2;
            let y = (q / 2) * 2 + child / 2;
            word = (word << 1) | u16::try_from((bits >> (y * 4 + x)) & 1).or_invariant("bit");
        }
    }
    word
}

fn transform4(bits: u64, action: Symmetry) -> u64 {
    let mut result = 0;
    for y in 0..4 {
        for x in 0..4 {
            if bits & (1 << (4 * y + x)) != 0 {
                let (tx, ty) = action.transform_coords(x, y, 3);
                result |= 1 << (4 * ty + tx);
            }
        }
    }
    result
}

#[test]
fn exhaustive_4x4_orbits_keep_exact_physical_frames() {
    let mut store = FixtureStore::new();
    let mut tiles = Vec::new();
    for bits in 0..16_u16 {
        let children = std::array::from_fn(|i| FixtureStore::leaf(bits & (1 << i) != 0));
        let occurrence = store.parent(children, 256);
        assert_eq!(store.bits(occurrence, 2), u64::from(bits));
        tiles.push(occurrence);
    }
    let before = store.records.len();
    for bits in 0..=u16::MAX {
        let children = std::array::from_fn(|q| {
            let mut sub = 0_usize;
            for i in 0..4 {
                let x = (q % 2) * 2 + i % 2;
                let y = (q / 2) * 2 + i / 2;
                sub |= usize::from((bits >> (y * 4 + x)) & 1) << i;
            }
            tiles[sub]
        });
        let occurrence = store.parent(children, 256);
        assert_eq!(store.bits(occurrence, 4), u64::from(bits));
        let representative =
            Occurrence::new(occurrence.orbit(), Symmetry::Identity).or_invariant("valid orbit");
        let actual = morton4(store.bits(representative, 4));
        let expected = Symmetry::ALL
            .into_iter()
            .map(|s| morton4(transform4(u64::from(bits), s)))
            .min()
            .or_invariant("nonempty group");
        assert_eq!(actual, expected, "input={bits:#06x}");
    }
    assert_eq!(store.records.len() - before, 8548);
}

#[test]
fn parent_action_generation_resumes_at_each_child() {
    let mut store = FixtureStore::new();
    let a = FixtureStore::leaf(false);
    let b = FixtureStore::leaf(true);
    let mut cursor = ParentCursor::<_, false>::new([a, b, b, b]);
    for action in 0..8 {
        for child in 0..4 {
            let mut budget = 1;
            assert_eq!(
                cursor
                    .step(&mut store, &mut budget)
                    .or_invariant("action step"),
                None
            );
            assert_eq!(budget, 0);
            assert_eq!(cursor.generated, action + usize::from(child == 3));
            assert_eq!(cursor.generated_child, (child + 1) % 4);
        }
    }
    let mut budget = 16;
    while cursor
        .step(&mut store, &mut budget)
        .or_invariant("finish")
        .is_none()
    {
        budget = 16;
    }
}

#[test]
fn deep_equal_prefix_comparison_resumes_with_bounded_work() {
    let mut store = FixtureStore::new();
    let mut a = FixtureStore::leaf(false);
    let mut b = FixtureStore::leaf(true);
    for _ in 0..36 {
        b = store.parent([a, a, a, b], 64);
        a = store.parent([a, a, a, a], 64);
    }
    let mut compare = MortonCompare::new(a, b);
    let mut slices = 0;
    loop {
        let mut budget = 10;
        let result = compare
            .step_with(&mut budget, |left, right| store.compare_visit(left, right))
            .or_invariant("valid occurrences");
        assert!(budget <= 10);
        slices += 1;
        if let Some(order) = result {
            assert_eq!(order, Ordering::Less);
            break;
        }
        assert!(slices <= 40);
    }
    assert!(slices > 30);
}

#[test]
fn colliding_probes_are_resumed_and_keep_exact_keys() {
    let mut store = FixtureStore::new();
    store.collide = true;
    let mut empty = FixtureStore::leaf(false);
    let mut previous = FixtureStore::leaf(true);
    for _ in 0..40 {
        let next = store.parent([previous, empty, empty, empty], 16);
        assert_ne!(next.orbit(), previous.orbit());
        previous = next;
        empty = store.parent([empty; 4], 16);
    }
    assert!(store.collision_keys.len() >= 40);
    let last = store
        .collision_keys
        .iter()
        .find(|(_, orbit)| *orbit == previous.orbit())
        .map(|(children, _)| *children)
        .or_invariant("retained key");
    let same = store.parent(last, 16);
    assert_eq!(same.orbit(), previous.orbit());
}

#[test]
fn inconsistent_complete_prefix_never_publishes_an_orbit() {
    let mut store = FixtureStore::new();
    store.inconsistent_complete = true;
    let a = FixtureStore::leaf(false);
    let b = FixtureStore::leaf(true);
    let mut cursor = ParentCursor::<_, false>::new([a, b, b, b]);
    let mut budget = 256;
    assert_eq!(
        cursor.step(&mut store, &mut budget),
        Err(NormalizeError::Compare(CompareError::InvalidEquality))
    );
    assert!(store.keys.is_empty());
    assert_eq!(store.records.len(), 2);
}

#[test]
fn unsupported_complete_comparison_preserves_bounded_parent_lookup() {
    let mut store = FixtureStore::new();
    let a = FixtureStore::leaf(false);
    let b = FixtureStore::leaf(true);
    let mut cursor = ParentCursor::<_, false>::new([a, b, b, b]);
    let mut budget = 256;
    let result = cursor.step(&mut store, &mut budget);
    assert!(
        matches!(result, Ok(Some(_))),
        "lookup must finish without charging an unavailable comparator"
    );
    assert!(
        budget >= 64,
        "unavailable comparator must not consume a 64-unit reservation"
    );
}

#[test]
fn parent_only_order_is_exact_and_does_not_open_children() {
    let mut store = FixtureStore::new();
    let tiles: [Occurrence; 16] = std::array::from_fn(|bits| {
        store.parent(
            std::array::from_fn(|i| FixtureStore::leaf(bits & (1 << i) != 0)),
            256,
        )
    });
    let before = store.records.len();
    let mut orbits = HashMap::new();
    for bits in 0..=u16::MAX {
        let children = std::array::from_fn(|q| {
            let mut sub = 0_usize;
            for i in 0..4 {
                let x = (q % 2) * 2 + i % 2;
                let y = (q / 2) * 2 + i / 2;
                sub |= usize::from((bits >> (y * 4 + x)) & 1) << i;
            }
            tiles[sub]
        });
        store.forbid_expansion = true;
        let mut cursor = ParentCursor::<_, true>::new(children);
        cursor.use_parent_label_order();
        let result = loop {
            let mut budget = 3;
            if let Some(result) = cursor
                .step(&mut store, &mut budget)
                .or_invariant("labelled parent")
            {
                break result;
            }
        };
        store.forbid_expansion = false;
        assert_eq!(store.bits(result, 4), u64::from(bits));
        let literal = Symmetry::ALL
            .into_iter()
            .map(|g| transform4(u64::from(bits), g))
            .min()
            .or_invariant("D4");
        assert_eq!(
            *orbits.entry(literal).or_insert(result.orbit()),
            result.orbit()
        );
    }
    assert_eq!(orbits.len(), 8548);
    assert_eq!(store.records.len() - before, orbits.len());
}

#[test]
fn parent_label_polls_preserve_first_minimum_and_stabilizer() {
    let mut store = FixtureStore::new();
    let tiles = [0_usize, 1, 3, 6, 8, 14, 15].map(|bits| {
        store.parent(
            std::array::from_fn(|i| FixtureStore::leaf(bits & (1 << i) != 0)),
            256,
        )
    });
    store.forbid_expansion = true;
    let mut stopped_at = [false; 4];
    for mut pattern in 0..tiles.len().pow(4) {
        let input = std::array::from_fn(|_| {
            let tile = tiles[pattern % tiles.len()];
            pattern /= tiles.len();
            tile
        });
        // Compare all eight actions, without the northwest screen or a cursor.
        let keys = Symmetry::ALL.map(|action| {
            action.inverse().quadrant_perm().map(|q| {
                store
                    .transform(input[q], action)
                    .or_invariant("frame")
                    .raw()
            })
        });
        let best = (0..8).min_by_key(|&i| keys[i]).or_invariant("D4");
        let mut stabilizer = 0_u8;
        for (i, key) in keys.iter().enumerate() {
            if *key == keys[best] {
                let fixed = Symmetry::ALL[i].then(Symmetry::ALL[best].inverse());
                stabilizer |= 1 << fixed.fingerprint_code();
            }
        }
        let mut published = None;
        for schedule in [&[0, 1][..], &[3, 0, 2, 4], &[256]] {
            let mut cursor = ParentCursor::<_, true>::new(input);
            cursor.use_parent_label_order();
            let mut result = None;
            for mut budget in schedule.iter().copied().cycle().take(160) {
                result = cursor.step(&mut store, &mut budget).or_invariant("poll");
                if result.is_some() {
                    break;
                }
                assert_eq!(budget, 0);
                if cursor.generated == 8 && cursor.candidate < 8 {
                    stopped_at[cursor.child] = true;
                }
            }
            let occurrence = result.or_invariant("bounded polls");
            assert_eq!(cursor.selection(), (best, stabilizer));
            assert_eq!(*published.get_or_insert(occurrence), occurrence);
        }
    }
    assert_eq!(stopped_at, [true; 4]);
}
