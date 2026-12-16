//! Explicit experimental two-interval observation on the guarded sector.
use super::{
    AllocationAuditCheckpoint, BitGrid, HashLifeEngine, Measurement, NodeId, Request,
    allocation_limit, digest, oracle, pristine_engine, report, tile_node,
};

use crate::hashlife::scheduler::packed_parent::through_glider::{Demand, FirstHit, physical};

// Independent literal specification; do not reuse the optimized source masks.
const PORTS: [(usize, usize); 4] = [(8, 8), (19, 8), (19, 19), (8, 19)];
const GLIDER: [(usize, usize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];

// Independent D4 geometry for the literal reference. The seam lists the
// destination of each physical patch center, not a permutation of labels.
fn literal_point(mut x: usize, mut y: usize, action: usize, max: usize) -> (usize, usize) {
    if action >= 4 {
        x = max - x;
    }
    for _ in 0..action % 4 {
        (x, y) = (max - y, x);
    }
    (x, y)
}

fn literal_seam(seam: [u8; 4]) -> Option<(usize, [u8; 4])> {
    let centers = PORTS.map(|(x, y)| (x + 2, y + 2));
    for action in 0..8 {
        let mut map = [0_u8; 4];
        let mut inverse = [0_u8; 4];
        for (source, &(x, y)) in centers.iter().enumerate() {
            let destination = centers
                .iter()
                .position(|&p| p == literal_point(x, y, action, 31))?;
            map[source] = u8::try_from(destination).ok()?;
            inverse[destination] = u8::try_from(source).ok()?;
        }
        if map == seam {
            return Some((action, inverse));
        }
    }
    None
}

fn literal_transform_grid(grid: &BitGrid, action: usize, side: usize) -> Result<BitGrid, String> {
    let mut transformed = BitGrid::empty();
    for y in 0..side {
        for x in 0..side {
            if grid.get(
                i64::try_from(x).map_err(|_| "x")?,
                i64::try_from(y).map_err(|_| "y")?,
            ) {
                let (tx, ty) = literal_point(x, y, action, side - 1);
                transformed.set(
                    i64::try_from(tx).map_err(|_| "x")?,
                    i64::try_from(ty).map_err(|_| "y")?,
                    true,
                );
            }
        }
    }
    Ok(transformed)
}

// Independent projective arithmetic checks the supplied chart labels instead
// of sharing the production cycle table or its decoder.
fn literal_encoded_frame(frame: [u8; 4]) -> Option<(u8, [u8; 4])> {
    fn h(value: u8) -> Option<u8> {
        if value == 23 {
            return Some(1);
        }
        if value >= 23 {
            return None;
        }
        let numerator = (8 * u16::from(value) + 15) % 23;
        let denominator = (8 * u16::from(value) + 18) % 23;
        if denominator == 0 {
            return Some(23);
        }
        let inverse = (1..23_u16).find(|candidate| denominator * candidate % 23 == 1)?;
        u8::try_from(numerator * inverse % 23).ok()
    }

    let mut value = 0;
    let mut offset = None;
    for i in 0..12 {
        if value == frame[0] {
            offset = Some(i);
            break;
        }
        value = h(value)?;
    }
    let offset = offset?;
    for label in frame {
        if label != value {
            return None;
        }
        value = h(value)?;
    }
    Some((
        u8::try_from(offset).ok()?,
        std::array::from_fn(|i| u8::try_from((offset + i) % 4).unwrap_or(u8::MAX)),
    ))
}

fn literal_chart_frame(frame: [u8; 4]) -> Option<[u8; 4]> {
    let valid_chart = (0..4).any(|rotation| {
        frame == std::array::from_fn(|i| u8::try_from((i + rotation) % 4).unwrap_or(u8::MAX))
            || frame
                == std::array::from_fn(|i| u8::try_from((rotation + 4 - i) % 4).unwrap_or(u8::MAX))
    });
    if valid_chart {
        Some(frame)
    } else {
        literal_encoded_frame(frame).map(|(_, chart)| chart)
    }
}

fn literal_authenticate(words: [u64; 16], demand: Demand) -> Option<u8> {
    let encoded = demand.frames.map(literal_encoded_frame);
    if encoded[0].is_some() != encoded[1].is_some() {
        return None;
    }
    if literal_seam(demand.physical_seam).is_none()
        || !(2..=256).contains(&demand.modulus)
        || !demand.modulus.is_power_of_two()
        || demand.prior == 0
        || demand.prior >= demand.modulus
        || demand
            .covector
            .iter()
            .map(|&x| i32::from(x))
            .sum::<i32>()
            .rem_euclid(i32::from(demand.modulus))
            != 0
    {
        return None;
    }
    if demand
        .frames
        .into_iter()
        .any(|frame| literal_chart_frame(frame).is_none())
    {
        return None;
    }
    for mask in 0_u8..16 {
        let mut expected = [0_u64; 16];
        for (i, (px, py)) in PORTS.into_iter().enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            for (dx, dy) in GLIDER {
                let x = px + dx;
                let y = py + dy;
                expected[crate::hashlife::tile_layout::slot(4, x, y)] |=
                    1_u64 << crate::hashlife::tile_layout::bit(x, y);
            }
        }
        if expected == words {
            return Some(mask);
        }
    }
    None
}

// Independent baseline: physically evolve every sector member and derive
// both ordered observations and both complete no-hit restrictions.
fn literal_reference(source_mask: u8, demand: Demand) -> Result<FirstHit, String> {
    let frames = [
        literal_chart_frame(demand.frames[0]).ok_or("invalid first encoded frame")?,
        literal_chart_frame(demand.frames[1]).ok_or("invalid second encoded frame")?,
    ];
    let (action, inverse) = literal_seam(demand.physical_seam).ok_or("invalid physical seam")?;
    let mut no_hit_masks = [0_u16; 2];
    let mut selected = None;
    for mask in 0_u8..16 {
        let mut cells = Vec::new();
        for (i, (px, py)) in PORTS.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                for (x, y) in GLIDER {
                    cells.push((
                        i64::try_from(px + x).map_err(|_| "x")?,
                        i64::try_from(py + y).map_err(|_| "y")?,
                    ));
                }
            }
        }
        let mut grid = BitGrid::from_cells(&cells);
        let mut values = [0_u16; 2];
        let mut prior = i32::from(demand.prior);
        for (interval, value) in values.iter_mut().enumerate() {
            grid = oracle::evolve(grid, 4)?;
            let shift = interval + 1;
            let physical: [i32; 4] = std::array::from_fn(|destination| {
                let source = if interval == 0 {
                    destination
                } else {
                    usize::from(inverse[destination])
                };
                let (px, py) = PORTS[source];
                i32::from(GLIDER.into_iter().all(|(x, y)| {
                    let point = (px + x + shift, py + y + shift);
                    let (x, y) = if interval == 0 {
                        point
                    } else {
                        literal_point(point.0, point.1, action, 31)
                    };
                    grid.get(
                        i64::try_from(x).unwrap_or(-1),
                        i64::try_from(y).unwrap_or(-1),
                    )
                }))
            });
            let actual_mask = physical
                .iter()
                .enumerate()
                .fold(0_u8, |m, (i, &v)| m | (u8::try_from(v).unwrap_or(0) << i));
            let expected_mask = if interval == 0 {
                mask
            } else {
                (0..4).fold(0_u8, |m, i| {
                    m | (((mask >> usize::from(inverse[i])) & 1) << i)
                })
            };
            if actual_mask != expected_mask
                || grid.population()
                    != usize::try_from(mask.count_ones()).unwrap_or(usize::MAX) * GLIDER.len()
            {
                return Err("literal channel re-entry failed".into());
            }
            let mut labels = physical;
            for chart in frames.iter().take(interval + 1) {
                let before = labels;
                labels = std::array::from_fn(|i| before[usize::from(chart[i])]);
            }
            let observation: i32 = labels
                .iter()
                .zip(demand.covector)
                .map(|(&v, w)| v * i32::from(w))
                .sum();
            prior = (prior + observation).rem_euclid(i32::from(demand.modulus));
            *value = u16::try_from(prior).map_err(|_| "invalid residue")?;
            if interval == 0 {
                grid = literal_transform_grid(&grid, action, 32)?;
            }
        }
        if values[0] == 0 {
            no_hit_masks[0] |= 1 << mask;
            if values[1] == 0 {
                no_hit_masks[1] |= 1 << mask;
            }
        }
        if mask == source_mask {
            selected = Some(values);
        }
    }
    let values = selected.ok_or("source mask missing")?;
    Ok(FirstHit {
        source_mask,
        values,
        no_hit_masks,
        first_hit: values
            .iter()
            .position(|&v| v != 0)
            .and_then(|i| u8::try_from(i).ok()),
        encoded_powers: match demand.frames.map(literal_encoded_frame) {
            [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
            _ => None,
        },
    })
}

pub(super) fn measure(
    request: &Request,
    words: [u64; 16],
    demand: Demand,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if request.warm_prefix {
        return Err("first-hit demand does not support a warm prefix".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let mut engine = HashLifeEngine {
        allocation_hard_limit: allocation_limit(&request.case),
        ..HashLifeEngine::default()
    };
    let zero = pristine_engine(&engine);
    engine.future_state.experimental.profile = request.profile;
    if let Some(controls) = request.controls {
        controls.apply(&mut engine);
    }
    let tiles = words.map(|bits| tile_node(&mut engine, bits, 8));
    let quadrants: [NodeId; 4] = std::array::from_fn(|i| {
        let x = (i % 2) * 2;
        let y = (i / 2) * 2;
        engine.join(
            tiles[y * 4 + x],
            tiles[y * 4 + x + 1],
            tiles[(y + 1) * 4 + x],
            tiles[(y + 1) * 4 + x + 1],
        )
    });
    let source = engine.join(quadrants[0], quadrants[1], quadrants[2], quadrants[3]);
    if engine.allocation_failed() {
        return Err("first-hit source acquisition failed".into());
    }
    #[cfg(test)]
    if crate::hashlife::future::ARM_THROUGH_DEMAND_POISON.with(|slot| slot.get()) {
        let key = engine.canonical_jump_probe((source, 3)).key;
        crate::hashlife::future::POISON_DEEP_KEY.with(|slot| slot.set(Some(key)));
        crate::hashlife::future::DEEP_TARGET_THROUGH.with(|slot| slot.set(false));
        crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN
            .with(|slot| slot.set(true));
    }
    let epoch = engine.arena_epoch;
    let sector_enabled = engine
        .future_state
        .experimental
        .constraint_separator
        .through_sector;
    let (hit, mask_shortcut) = if sector_enabled {
        engine
            .try_through_first_hit(source, demand)
            .ok_or("first-hit source or demand refused")?
    } else {
        let source_mask =
            literal_authenticate(words, demand).ok_or("first-hit source or demand refused")?;
        (literal_reference(source_mask, demand)?, false)
    };
    let result = engine.advance_pow2(source, 3);
    if engine.allocation_failed() || engine.arena_epoch != epoch {
        return Err("first-hit crop failed or source epoch changed".into());
    }
    // The seam is applied after tick four. Life commutes with D4, so the
    // ordinary centered eight-tick node paired with this authenticated frame
    // represents the physically transported result. Materialize its crop in
    // the timed path using the production action, independent of the oracle.
    let physical = physical::admit_seam(demand.physical_seam).ok_or("invalid physical seam")?;
    let mut transported = [[false; 16]; 16];
    for y in 0..16 {
        for x in 0..16 {
            let alive = engine.node_cell_alive(
                result,
                0,
                0,
                i64::try_from(x).map_err(|_| "x")?,
                i64::try_from(y).map_err(|_| "y")?,
            );
            let (tx, ty) = physical.action.transform_coords(x, y, 15);
            transported[ty][tx] = alive;
        }
    }
    let elapsed = started.elapsed().as_nanos();
    let retained = engine.allocated_bytes() as u128;
    checkpoint(AllocationAuditCheckpoint::AfterSolver);

    let mut grid = BitGrid::empty();
    for y in 0..32 {
        for x in 0..32 {
            if words[crate::hashlife::tile_layout::slot(4, x, y)]
                & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                != 0
            {
                grid.set(
                    i64::try_from(x).map_err(|_| "x")?,
                    i64::try_from(y).map_err(|_| "y")?,
                    true,
                );
            }
        }
    }
    let (action, _) = literal_seam(demand.physical_seam).ok_or("invalid physical seam")?;
    let expected = oracle::evolve(
        literal_transform_grid(&oracle::evolve(grid, 4)?, action, 32)?,
        4,
    )?;
    let source_mask =
        literal_authenticate(words, demand).ok_or("literal source or demand refused")?;
    if literal_reference(source_mask, demand)? != hit {
        return Err("first-hit literal differential".into());
    }
    let mut observed = Vec::new();
    for (y, row) in transported.iter().enumerate() {
        for (x, &actual) in row.iter().enumerate() {
            if actual
                != expected.get(
                    i64::try_from(x + 8).map_err(|_| "x")?,
                    i64::try_from(y + 8).map_err(|_| "y")?,
                )
            {
                return Err("first-hit crop scalar mismatch".into());
            }
            observed.push(u8::from(actual));
        }
    }
    observed.push(hit.source_mask);
    for value in hit.values.into_iter().chain(hit.no_hit_masks) {
        observed.extend(value.to_le_bytes());
    }
    observed.push(hit.first_hit.unwrap_or(u8::MAX));
    if let Some(powers) = hit.encoded_powers {
        observed.extend(powers);
    }
    let mut measurement = report(
        &engine,
        request.profile,
        &request.case.name,
        8,
        elapsed,
        &[],
    )?;
    measurement.exact_digest = digest(&observed);
    let work = measurement
        .work
        .as_object_mut()
        .ok_or("work receipt must be an object")?;
    work.insert("throughFirstHit".into(), serde_json::json!({"sourceMask":hit.source_mask,"values":hit.values,"noHitMasks":hit.no_hit_masks,"firstHit":hit.first_hit,"firstHitTick":hit.first_hit.map(|i| (u16::from(i) + 1) * 4),"intervals":2,"physicalSeam":if demand.physical_seam == [0, 1, 2, 3] { "identity" } else { "d4" },"physicalSeamMap":demand.physical_seam,"chartFrames":demand.frames,"encodedPowers":hit.encoded_powers,"covector":demand.covector,"modulus":demand.modulus,"prior":demand.prior}));
    let no_hit_continuations = hit.no_hit_masks[0].count_ones();
    let demanded_second = u32::from(hit.values[0] != 0);
    let timed_work = serde_json::json!({
        "chartIntervalEvaluations": if sector_enabled && !mask_shortcut {
            16 + no_hit_continuations + demanded_second
        } else {
            0
        },
        "noHitContinuations": if sector_enabled { no_hit_continuations } else { 0 },
        "literalScalarTicks": if sector_enabled { 0 } else { 128 },
        "candidateSector": sector_enabled,
        "maskShortcut": mask_shortcut
    });
    work.insert("throughFirstHitTimedWork".into(), timed_work);
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {
    use super::{
        super::measure_request_json, Demand, GLIDER, PORTS, literal_point, literal_reference,
        literal_seam, physical,
    };
    use crate::hashlife::future::{
        ARM_THROUGH_DEMAND_POISON, DEEP_TARGET_THROUGH, POISON_DEEP_KEY,
    };
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;

    #[test]
    fn public_first_hit_request_keeps_order_and_poisoned_source_closed() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ARM_THROUGH_DEMAND_POISON.with(|v| v.set(false));
                POISON_DEEP_KEY.with(|v| v.set(None));
                POISON_DEEP_OPEN.with(|v| v.set(false));
            }
        }
        let mut words = [0_u64; 16];
        for (dx, dy) in [(1_usize, 0_usize), (2, 1), (0, 2), (1, 2), (2, 2)] {
            let x = 8 + dx;
            let y = 8 + dy;
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let mut request = serde_json::json!({
            "schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"first-hit-control","family":"experimental","seed":0,"workload":{
                "kind":"through-first-hit","words":words,"frames":[[3,0,1,2],[1,0,3,2]],
                "covector":[1,-1,0,0],"modulus":2,"prior":1,"physical_seam":[0,1,2,3]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,
                "constraintSeparator":true,"throughSector":true}
        });
        let reset = Reset;
        ARM_THROUGH_DEMAND_POISON.with(|v| v.set(true));
        let forward: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert!(DEEP_TARGET_THROUGH.with(|v| v.get()));
        let observation = &forward["measurement"]["work"]["throughFirstHit"];
        assert_eq!(observation["sourceMask"], 1);
        assert_eq!(observation["values"], serde_json::json!([0, 1]));
        assert_eq!(observation["firstHit"], 1);
        let timed = &forward["measurement"]["work"]["throughFirstHitTimedWork"];
        assert_eq!(timed["noHitContinuations"], 8);
        assert_eq!(timed["chartIntervalEvaluations"], 24);
        request["case"]["workload"]["frames"] = serde_json::json!([[1, 0, 3, 2], [3, 0, 1, 2]]);
        let reverse: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            reverse["measurement"]["work"]["throughFirstHit"]["values"],
            serde_json::json!([0, 0])
        );
        assert!(reverse["measurement"]["work"]["throughFirstHit"]["firstHit"].is_null());
        // Reversing the raw ordered demand is not the same as reversing
        // only the inlets retained by the forward no-hit mask.
        let forward_mask = observation["noHitMasks"][0]
            .as_u64()
            .ok_or("missing forward mask")?;
        let reverse_mask = reverse["measurement"]["work"]["throughFirstHit"]["noHitMasks"][0]
            .as_u64()
            .ok_or("missing reverse mask")?;
        assert_eq!(forward_mask, 0x55aa);
        assert_eq!(reverse_mask, 0x6666);
        assert_eq!(forward_mask & reverse_mask, 0x4422);
        assert_eq!(reverse_mask & !forward_mask, 0x2244);
        assert_eq!(
            forward["measurement"]["constraintReceipt"]["throughSectorHits"],
            1
        );
        drop(reset);
        request["case"]["workload"]["frames"] = serde_json::json!([[3, 0, 1, 2], [1, 0, 3, 2]]);
        request["controls"]["throughSector"] = serde_json::json!(false);
        let baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            forward["measurement"]["exactDigest"],
            baseline["measurement"]["exactDigest"]
        );
        assert_eq!(
            observation,
            &baseline["measurement"]["work"]["throughFirstHit"]
        );
        // The reverse request has its own baseline and nonzero initial prior;
        // swapping interval order is not reverse-time Life evolution.
        request["case"]["workload"]["frames"] = serde_json::json!([[1, 0, 3, 2], [3, 0, 1, 2]]);
        let reverse_baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            reverse["measurement"]["exactDigest"],
            reverse_baseline["measurement"]["exactDigest"]
        );
        assert_eq!(
            reverse["measurement"]["work"]["throughFirstHit"],
            reverse_baseline["measurement"]["work"]["throughFirstHit"]
        );
        request["case"]["workload"]["frames"] = serde_json::json!([[3, 0, 1, 2], [1, 0, 3, 2]]);
        for enabled in [false, true] {
            request["controls"]["throughSector"] = serde_json::json!(enabled);
            request["case"]["workload"]["physical_seam"] = serde_json::json!([1, 0, 2, 3]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["physical_seam"] = serde_json::json!([0, 1, 2, 3]);
            request["case"]["workload"]["prior"] = serde_json::json!(0);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["prior"] = serde_json::json!(1);
            request["case"]["workload"]["covector"] = serde_json::json!([1, 0, 0, 0]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["covector"] = serde_json::json!([1, -1, 0, 0]);
            let mut invalid_words = words;
            invalid_words[0] |= 1;
            request["case"]["workload"]["words"] = serde_json::json!(invalid_words);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["words"] = serde_json::json!(words);
        }
        Ok(())
    }

    #[test]
    fn public_encoded_chart_preserves_life_and_ordered_first_hits() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ARM_THROUGH_DEMAND_POISON.with(|v| v.set(false));
                POISON_DEEP_KEY.with(|v| v.set(None));
                POISON_DEEP_OPEN.with(|v| v.set(false));
            }
        }
        let mut words = [0_u64; 16];
        for (dx, dy) in GLIDER {
            let (x, y) = (8 + dx, 8 + dy);
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let frames = [[20, 13, 17, 8], [17, 8, 22, 3]];
        let mut request = serde_json::json!({
            "schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"encoded-chart","family":"experimental","seed":0,"workload":{
                "kind":"through-first-hit","words":words,"frames":frames,
                "covector":[1,-1,0,0],"modulus":4,"prior":1,"physical_seam":[0,1,2,3]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,
                "constraintSeparator":true,"throughSector":true}
        });
        let reset = Reset;
        ARM_THROUGH_DEMAND_POISON.with(|v| v.set(true));
        let forward: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert!(DEEP_TARGET_THROUGH.with(|v| v.get()));
        let observation = &forward["measurement"]["work"]["throughFirstHit"];
        assert_eq!(observation["values"], serde_json::json!([1, 2]));
        assert_eq!(observation["firstHit"], 0);
        assert_eq!(observation["chartFrames"], serde_json::json!(frames));
        assert_eq!(observation["encodedPowers"], serde_json::json!([1, 3, 4]));
        request["case"]["workload"]["frames"] = serde_json::json!([frames[1], frames[0]]);
        let reverse: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            reverse["measurement"]["work"]["throughFirstHit"]["values"],
            serde_json::json!([0, 1])
        );
        assert_eq!(
            reverse["measurement"]["work"]["throughFirstHit"]["firstHit"],
            1
        );
        assert_eq!(
            reverse["measurement"]["work"]["throughFirstHit"]["encodedPowers"],
            serde_json::json!([3, 1, 4])
        );
        // These two distinct order-12 sectors project to the same four-port
        // chart, but the receipt must retain the original sector powers.
        request["case"]["workload"]["frames"] =
            serde_json::json!([[0, 20, 13, 17], [0, 20, 13, 17]]);
        let sector_zero: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        request["case"]["workload"]["frames"] = serde_json::json!([[8, 22, 3, 19], [8, 22, 3, 19]]);
        let sector_four: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        let a = &sector_zero["measurement"]["work"]["throughFirstHit"];
        let b = &sector_four["measurement"]["work"]["throughFirstHit"];
        for field in ["sourceMask", "values", "noHitMasks", "firstHit"] {
            assert_eq!(a[field], b[field]);
        }
        assert_eq!(a["encodedPowers"], serde_json::json!([0, 0, 0]));
        assert_eq!(b["encodedPowers"], serde_json::json!([4, 4, 8]));
        drop(reset);
        request["case"]["workload"]["frames"] = serde_json::json!(frames);
        request["controls"]["throughSector"] = serde_json::json!(false);
        let reference: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            forward["measurement"]["exactDigest"],
            reference["measurement"]["exactDigest"]
        );
        assert_eq!(
            observation,
            &reference["measurement"]["work"]["throughFirstHit"]
        );
        for enabled in [false, true] {
            request["controls"]["throughSector"] = serde_json::json!(enabled);
            request["case"]["workload"]["physical_seam"] = serde_json::json!([1, 0, 2, 3]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["physical_seam"] = serde_json::json!([0, 1, 2, 3]);
            let mut displaced = [0_u64; 16];
            for (dx, dy) in GLIDER {
                let (x, y) = (9 + dx, 8 + dy);
                displaced[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
            request["case"]["workload"]["words"] = serde_json::json!(displaced);
            for sector in [[0, 20, 13, 17], [8, 22, 3, 19]] {
                request["case"]["workload"]["frames"] = serde_json::json!([sector, sector]);
                assert!(measure_request_json(&request.to_string()).is_err());
            }
            request["case"]["workload"]["words"] = serde_json::json!(words);
            request["case"]["workload"]["frames"] = serde_json::json!([[20, 17, 13, 8], frames[1]]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["frames"] = serde_json::json!(frames);
            request["case"]["workload"]["frames"] = serde_json::json!([[0, 1, 2, 3], frames[1]]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["frames"] = serde_json::json!(frames);
            request["case"]["workload"]["covector"] = serde_json::json!([1, 0, 0, 0]);
            assert!(measure_request_json(&request.to_string()).is_err());
            request["case"]["workload"]["covector"] = serde_json::json!([1, -1, 0, 0]);
        }
        Ok(())
    }
    #[test]
    fn physical_seam_accepts_exactly_the_square_actions() {
        let mut admitted = 0;
        for a in 0_u8..4 {
            for b in 0_u8..4 {
                for c in 0_u8..4 {
                    for d in 0_u8..4 {
                        let seam = [a, b, c, d];
                        let oracle = literal_seam(seam);
                        let actual = physical::admit_seam(seam);
                        assert_eq!(actual.is_some(), oracle.is_some(), "seam {seam:?}");
                        if let (Some(actual), Some((action, inverse))) = (actual, oracle) {
                            admitted += 1;
                            assert_eq!(actual.inverse, inverse);
                            for (x, y) in [(0, 0), (31, 0), (31, 31), (0, 31), (10, 10), (21, 10)] {
                                assert_eq!(
                                    actual.action.transform_coords(x, y, 31),
                                    literal_point(x, y, action, 31)
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(admitted, 8);
        assert!(physical::admit_seam([4, 1, 2, 3]).is_none());
    }

    #[test]
    fn public_physical_quarter_turn_matches_literal_fallback() -> Result<(), String> {
        let mut words = [0_u64; 16];
        for (dx, dy) in GLIDER {
            let (x, y) = (8 + dx, 8 + dy);
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let mut request = serde_json::json!({
            "schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"physical-seam","family":"experimental","seed":0,"workload":{
                "kind":"through-first-hit","words":words,
                "frames":[[17,8,22,3],[0,20,13,17]],"covector":[1,-1,0,0],
                "modulus":4,"prior":1,"physical_seam":[1,2,3,0]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,
                "constraintSeparator":true,"throughSector":false}
        });
        let fallback: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        let receipt = &fallback["measurement"]["work"]["throughFirstHit"];
        assert_eq!(receipt["values"], serde_json::json!([0, 0]));
        assert_eq!(receipt["noHitMasks"], serde_json::json!([170, 10]));
        assert!(receipt["firstHitTick"].is_null());
        assert_eq!(receipt["physicalSeamMap"], serde_json::json!([1, 2, 3, 0]));
        request["controls"]["throughSector"] = serde_json::json!(true);
        let candidate: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            candidate["measurement"]["work"]["throughFirstHit"],
            *receipt
        );
        assert_eq!(
            candidate["measurement"]["exactDigest"],
            fallback["measurement"]["exactDigest"]
        );
        assert_eq!(
            candidate["measurement"]["exactDigest"],
            "f99fc6cc4e9c5c8788506ec3c06b52d87cfa1f173e9a20aca9948d327a1efef7"
        );
        assert_eq!(
            candidate["measurement"]["work"]["throughFirstHitTimedWork"]["maskShortcut"],
            false
        );
        request["case"]["workload"]["physical_seam"] = serde_json::json!([0, 1, 2, 3]);
        let identity: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            identity["measurement"]["work"]["throughFirstHit"]["values"],
            serde_json::json!([0, 3])
        );
        assert_eq!(
            identity["measurement"]["work"]["throughFirstHit"]["noHitMasks"],
            serde_json::json!([170, 0])
        );
        assert_eq!(
            identity["measurement"]["work"]["throughFirstHit"]["firstHitTick"],
            8
        );
        request["case"]["workload"]["physical_seam"] = serde_json::json!([1, 0, 2, 3]);
        for enabled in [false, true] {
            request["controls"]["throughSector"] = serde_json::json!(enabled);
            assert!(measure_request_json(&request.to_string()).is_err());
        }
        Ok(())
    }

    #[test]
    fn public_reflection_mod16_preserves_both_orders_and_complete_masks() -> Result<(), String> {
        let mut words = [0_u64; 16];
        for (dx, dy) in GLIDER {
            let (x, y) = (8 + dx, 8 + dy);
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let frame_a = [17, 8, 22, 3];
        let frame_b = [0, 20, 13, 17];
        let mut request = serde_json::json!({
            "schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"reflection-mod16","family":"experimental","seed":0,"workload":{
                "kind":"through-first-hit","words":words,"frames":[frame_a,frame_b],
                "covector":[3,-3,0,0],"modulus":16,"prior":3,"physical_seam":[1,0,3,2]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,
                "constraintSeparator":true,"throughSector":true}
        });
        // These expectations were computed by applying the reflection to the
        // full board between literal Life intervals for all sixteen inlets.
        for (prior, frames, values, masks, first_tick) in [
            (3, [frame_a, frame_b], [0, 0], [170, 130], None),
            (3, [frame_b, frame_a], [6, 6], [17476, 16448], Some(4)),
            (5, [frame_a, frame_b], [2, 2], [0, 0], Some(4)),
            (5, [frame_b, frame_a], [8, 8], [0, 0], Some(4)),
        ] {
            request["case"]["workload"]["prior"] = prior.into();
            request["case"]["workload"]["frames"] = serde_json::json!(frames);
            request["controls"]["throughSector"] = true.into();
            let actual: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            let observed = &actual["measurement"]["work"]["throughFirstHit"];
            assert_eq!(observed["values"], serde_json::json!(values));
            assert_eq!(observed["noHitMasks"], serde_json::json!(masks));
            assert_eq!(observed["firstHitTick"], serde_json::json!(first_tick));
            assert_eq!(observed["physicalSeamMap"], serde_json::json!([1, 0, 3, 2]));
            assert_eq!(
                actual["measurement"]["work"]["throughFirstHitTimedWork"]["maskShortcut"],
                false
            );
            request["controls"]["throughSector"] = false.into();
            let literal: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            // The digest includes the full centered physical crop and the
            // complete receipt; `measure` also checks it against scalar Life.
            assert_eq!(
                actual["measurement"]["exactDigest"],
                literal["measurement"]["exactDigest"]
            );
            assert_eq!(observed, &literal["measurement"]["work"]["throughFirstHit"]);
        }
        request["case"]["workload"]["physical_seam"] = serde_json::json!([1, 0, 2, 3]);
        for enabled in [false, true] {
            request["controls"]["throughSector"] = enabled.into();
            assert!(measure_request_json(&request.to_string()).is_err());
        }
        Ok(())
    }

    #[test]
    fn all_physical_d4_seams_match_literal_forward_and_reverse() -> Result<(), String> {
        let mut words = [0_u64; 16];
        for (dx, dy) in GLIDER {
            let (x, y) = (8 + dx, 8 + dy);
            words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let centers = PORTS.map(|(x, y)| (x + 2, y + 2));
        for action in 0..8 {
            let mut seam = [0_u8; 4];
            for (source, &(x, y)) in centers.iter().enumerate() {
                let destination = centers
                    .iter()
                    .position(|&p| p == literal_point(x, y, action, 31))
                    .ok_or("missing physical destination")?;
                seam[source] = u8::try_from(destination).map_err(|_| "destination")?;
            }
            for frames in [
                [[17, 8, 22, 3], [0, 20, 13, 17]],
                [[0, 20, 13, 17], [17, 8, 22, 3]],
            ] {
                let demand = Demand {
                    frames,
                    covector: [1, -1, 0, 0],
                    modulus: 4,
                    prior: 1,
                    physical_seam: seam,
                };
                let optimized =
                    physical::first_hit(words, demand).ok_or("physical source refused")?;
                assert_eq!(optimized, literal_reference(1, demand)?, "action {action}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "through-first-hit-masks")]
    #[test]
    fn public_mod8_mask_shortcut_preserves_the_complete_receipt() -> Result<(), String> {
        use crate::hashlife::scheduler::packed_parent::through_mask::FAST_HITS;
        let mut words = [0_u64; 16];
        for &(px, py) in &[(8_usize, 8_usize), (19, 19)] {
            for (dx, dy) in GLIDER {
                let (x, y) = (px + dx, py + dy);
                words[(y / 8) * 4 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
        }
        let mut request = serde_json::json!({
            "schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"mask-public","family":"experimental","seed":0,"workload":{
                "kind":"through-first-hit","words":words,"frames":[[3,0,1,2],[1,0,3,2]],
                "covector":[1,-1,0,0],"modulus":8,"prior":1,"physical_seam":[0,1,2,3]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,
                "constraintSeparator":true,"throughSector":true}
        });
        FAST_HITS.with(|hits| hits.set(0));
        let actual: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(FAST_HITS.with(|hits| hits.get()), 1);
        assert_eq!(
            actual["measurement"]["work"]["throughFirstHitTimedWork"]["chartIntervalEvaluations"],
            0
        );
        assert_eq!(
            actual["measurement"]["work"]["throughFirstHitTimedWork"]["maskShortcut"],
            true
        );
        request["controls"]["throughSector"] = serde_json::json!(false);
        let reference: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            actual["measurement"]["exactDigest"],
            reference["measurement"]["exactDigest"]
        );
        assert_eq!(
            actual["measurement"]["work"]["throughFirstHit"],
            reference["measurement"]["work"]["throughFirstHit"]
        );
        Ok(())
    }
}
