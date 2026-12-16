//! Explicit one-tick marked seam response and independent literal baseline.
use super::{
    AllocationAuditCheckpoint, HashLifeEngine, Measurement, Request, allocation_limit, digest,
    pristine_engine, report, tile_node,
};
use crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand;

fn literal(words: [u64; 4], demand: Demand) -> Option<([u16; 4], u64)> {
    if demand.frame >= 8
        || demand.seam != [0, 1, 2, 3, 4, 5]
        || !(0..=6).contains(&demand.live_range[0])
        || !(demand.live_range[0]..=6).contains(&demand.live_range[1])
    {
        return None;
    }
    let transform = |(mut x, mut y): (usize, usize)| {
        if demand.frame & 1 != 0 {
            x = 15 - x;
        }
        for _ in 0..demand.frame / 2 {
            (x, y) = (15 - y, x);
        }
        (x, y)
    };
    let marks = [(7, 7), (8, 7)].map(transform);
    if demand.marks
        != marks.map(|(x, y)| {
            (
                u8::try_from(x).unwrap_or(255),
                u8::try_from(y).unwrap_or(255),
            )
        })
    {
        return None;
    }
    let ports = [(6, 6), (7, 6), (7, 8), (8, 6), (8, 8), (9, 7)].map(transform);
    let mut counts = [0_u16; 4];
    for assignment in 0_u8..64 {
        let live = i16::try_from(assignment.count_ones()).ok()?;
        if !(demand.live_range[0]..=demand.live_range[1]).contains(&live) {
            continue;
        }
        let cell = |x: usize, y: usize| {
            if let Some(i) = ports.iter().position(|p| *p == (x, y)) {
                assignment & (1 << i) != 0
            } else {
                words[crate::hashlife::tile_layout::slot(2, x, y)]
                    & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                    != 0
            }
        };
        let output = marks.map(|(x, y)| {
            let mut n = 0;
            for yy in y - 1..=y + 1 {
                for xx in x - 1..=x + 1 {
                    if (xx, yy) != (x, y) {
                        n += u8::from(cell(xx, yy));
                    }
                }
            }
            usize::from(n == 3 || (n == 2 && cell(x, y)))
        });
        counts[output[0] * 2 + output[1]] += 1;
    }
    let mut coefficient = 0_u64;
    for (output, count) in counts.into_iter().enumerate() {
        let weight = u64::from(output & 2 != 0) * u64::from(demand.weights[0])
            + u64::from(output & 1 != 0) * u64::from(demand.weights[1]);
        coefficient += u64::from(count) * weight * weight.saturating_sub(1) / 2;
    }
    Some((counts, coefficient))
}

pub(super) fn measure(
    request: &Request,
    words: [u64; 4],
    demand: Demand,
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if request.warm_prefix {
        return Err("marked seam has no warm prefix".into());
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
    let source = engine.join(tiles[0], tiles[1], tiles[2], tiles[3]);
    if engine.allocation_failed() {
        return Err("marked seam source acquisition failed".into());
    }
    let epoch = engine.arena_epoch;
    let requested = engine
        .future_state
        .experimental
        .constraint_separator
        .enabled;
    let admitted = requested
        .then(|| engine.try_faq_marked_seam(source, demand))
        .flatten();
    let optimized = admitted.is_some();
    let (result, queries) = match admitted {
        Some(out) => ((out.output_counts, out.coefficient), out.range_queries),
        None => (literal(words, demand).ok_or("marked seam refused")?, 0),
    };
    if engine.arena_epoch != epoch {
        return Err("marked seam epoch changed".into());
    }
    let elapsed = started.elapsed().as_nanos();
    let retained = engine.allocated_bytes() as u128;
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    if literal(words, demand) != Some(result) {
        return Err("marked seam literal differential".into());
    }
    let mut bytes = Vec::new();
    for count in result.0 {
        bytes.extend(count.to_le_bytes());
    }
    bytes.extend(result.1.to_le_bytes());
    let mut measurement = report(
        &engine,
        request.profile,
        &request.case.name,
        1,
        elapsed,
        &[],
    )?;
    measurement.exact_digest = digest(&bytes);
    measurement.work.as_object_mut().ok_or("work receipt must be an object")?.insert("faqMarkedSeam".into(), serde_json::json!({"counts": result.0, "coefficient": result.1, "optimized": optimized, "fixedSourceReads": if optimized { 6 } else { 0 }, "partialRowsPerSide": if optimized { 8 } else { 0 }, "rangeQueries": queries}));
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {
    use super::{super::measure_request_json, Demand, HashLifeEngine, literal, tile_node};
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::scheduler::packed_parent::faq_four_tick::POISON_FAQ_PACKED;

    #[test]
    fn faq_public_response_matches_literal_without_opening_packed_source() -> Result<(), String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                POISON_FAQ_PACKED.with(|v| v.set(false));
                POISON_DEEP_OPEN.with(|v| v.set(false));
            }
        }
        let mut words = [0_u64; 4];
        for (x, y) in [(7_usize, 7_usize), (6, 7), (9, 8)] {
            words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"faq-marked-control","family":"experimental","seed":0,"workload":{
                "kind":"faq-marked-seam","words":words,"frame":0,"seam":[0,1,2,3,4,5],
                "marks":[[7,7],[8,7]],"weights":[4,7],"live_range":[2,4]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"constraintSeparator":true}});
        let reset = Reset;
        POISON_FAQ_PACKED.with(|v| v.set(true));
        POISON_DEEP_OPEN.with(|v| v.set(true));
        let candidate: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        let receipt = &candidate["measurement"]["work"]["faqMarkedSeam"];
        assert_eq!(receipt["counts"], serde_json::json!([25, 0, 20, 5]));
        assert_eq!(receipt["coefficient"], 395);
        assert_eq!(receipt["fixedSourceReads"], 6);
        assert_eq!(receipt["partialRowsPerSide"], 8);
        assert_eq!(receipt["rangeQueries"], 31);
        drop(reset);
        request["controls"]["constraintSeparator"] = false.into();
        let baseline: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            candidate["measurement"]["exactDigest"],
            baseline["measurement"]["exactDigest"]
        );
        request["controls"]["constraintSeparator"] = true.into();
        request["case"]["workload"]["seam"] = serde_json::json!([1, 0, 2, 3, 4, 5]);
        assert!(measure_request_json(&request.to_string()).is_err());
        Ok(())
    }

    #[test]
    fn faq_zero_budget_refuses_and_retains_literal_result() {
        let mut engine = HashLifeEngine::default();
        engine
            .future_state
            .experimental
            .constraint_separator
            .enabled = true;
        engine
            .future_state
            .experimental
            .constraint_separator
            .read_limit = 0;
        let mut words = [0_u64; 4];
        for (x, y) in [(7_usize, 7_usize), (6, 7), (9, 8)] {
            words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
        }
        let tiles = words.map(|bits| tile_node(&mut engine, bits, 8));
        let source = engine.join(tiles[0], tiles[1], tiles[2], tiles[3]);
        let demand = Demand {
            frame: 0,
            seam: [0, 1, 2, 3, 4, 5],
            marks: [(7, 7), (8, 7)],
            weights: [4, 7],
            live_range: [2, 4],
        };
        assert!(engine.try_faq_marked_seam(source, demand).is_none());
        assert_eq!(literal(words, demand), Some(([25, 0, 20, 5], 395)));
    }
}
