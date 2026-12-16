//! Source-bound minimum over four physical seam inputs.
use super::{
    AllocationAuditCheckpoint, BitGrid, HashLifeSession, Measurement, Request, allocation_limit,
    corpus_v1_soft_limit, digest,
};

use crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai::Demand;

fn literal(words: [u64; 4], demand: Demand) -> Option<(u16, u16)> {
    if demand.frame >= 8 || demand.seam != [0, 1, 2, 3, 4, 5] {
        return None;
    }
    let rotate = |(mut x, mut y): (usize, usize)| {
        if demand.frame & 1 != 0 {
            x = 15 - x;
        }
        for _ in 0..demand.frame / 2 {
            (x, y) = (15 - y, x);
        }
        (x, y)
    };
    let marks = [(7, 7), (8, 7)].map(rotate);
    if demand.marks
        != marks.map(|(x, y)| {
            (
                u8::try_from(x).ok().unwrap_or(255),
                u8::try_from(y).ok().unwrap_or(255),
            )
        })
    {
        return None;
    }
    let ports = [(6, 6), (7, 6), (7, 8), (8, 6), (8, 8), (9, 7)].map(rotate);
    let mut best = u16::MAX;
    let mut witnesses = 0_u16;
    for assignment in 0..16 {
        let row = assignment / 4;
        let col = assignment % 4;
        let inlet = [
            row & 1 != 0,
            col & 1 != 0,
            col & 2 != 0,
            false,
            false,
            row & 2 != 0,
        ];
        let cell = |x: usize, y: usize| {
            ports.iter().position(|p| *p == (x, y)).map_or_else(
                || {
                    words[crate::hashlife::tile_layout::slot(2, x, y)]
                        & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                        != 0
                },
                |index| inlet[index],
            )
        };
        let mut value = 0_u16;
        for (index, (x, y)) in marks.into_iter().enumerate() {
            let mut neighbors = 0;
            for yy in y - 1..=y + 1 {
                for xx in x - 1..=x + 1 {
                    if (xx, yy) != (x, y) {
                        neighbors += u8::from(cell(xx, yy));
                    }
                }
            }
            if neighbors == 3 || (neighbors == 2 && cell(x, y)) {
                value += u16::from(demand.weights[index]);
            }
        }
        if value < best {
            best = value;
            witnesses = 0;
        }
        if value == best {
            witnesses |= 1 << assignment;
        }
    }
    Some((best, witnesses))
}

pub(super) fn measure(
    request: &Request,
    words: [u64; 4],
    demand: Demand,
    repetitions: u32,
    background: (u32, u64),
    checkpoint: &mut dyn FnMut(AllocationAuditCheckpoint),
) -> Result<(Measurement, bool, u128), String> {
    if request.warm_prefix
        || repetitions > 256
        || (background.0 == 0 && background.1 != 0)
        || (background.0 != 0
            && (!(32..=64).contains(&background.0) || !(1..=128).contains(&background.1)))
    {
        return Err("invalid minimum demand workload".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let started = std::time::Instant::now();
    let offset = if background.0 == 0 {
        0
    } else {
        i64::from((background.0 - 16) / 2)
    };
    let origin = (offset, offset);
    let mut grid = if background.0 == 0 {
        BitGrid::empty()
    } else {
        crate::generators::random_soup(
            i64::from(background.0),
            i64::from(background.0),
            35,
            request.case.seed,
        )
    };
    for y in 0..16 {
        for x in 0..16 {
            let value = words[crate::hashlife::tile_layout::slot(2, x, y)]
                & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                != 0;
            grid.set(
                offset + i64::try_from(x).map_err(|_| "x")?,
                offset + i64::try_from(y).map_err(|_| "y")?,
                value,
            );
        }
    }
    let hard = allocation_limit(&request.case);
    let mut session = HashLifeSession::with_limits(crate::hashlife::HashLifeLimits {
        soft_memory_bytes: corpus_v1_soft_limit(hard, background.0 != 0),
        hard_memory_bytes: hard,
    });
    let zero = session.generation() == 0 && session.population_count().is_none();
    session.future_profile(request.profile);
    let requested = request
        .controls
        .and_then(|c| c.monge_marked)
        .unwrap_or(false);
    if let Some(controls) = request.controls {
        if let Some(enabled) = controls.constraint_separator {
            session.set_constraint_separator(enabled);
        }
        session.set_monge_marked(requested);
        session.future_cutover_controls(
            controls.warm_hit,
            controls.packed_parent,
            controls.separator,
            controls.separator_candidate,
            controls.direct_canonical,
            controls.exhaustive_orientations,
        );
        if let Some(h2) = controls.h2_empty_guard {
            session.set_h2_empty_guard(h2);
        }
    }
    session
        .try_load_grid(&grid)
        .map_err(|error| format!("minimum source load: {error:?}"))?;
    let mut retained = session.allocated_bytes();
    if background.1 > 0 {
        session
            .advance_root(background.1)
            .map_err(|error| format!("minimum prelude: {error:?}"))?;
        retained = retained.max(session.allocated_bytes());
        session.benchmark_finish_active_run();
    }
    let mut chart = None;
    let (mut optimized, mut probes, mut reads) = (false, 0, 0);
    let mut row_minima = None;
    let mut result = None;
    for _ in 0..repetitions.max(1) {
        if requested {
            reads += 6;
        }
        let admitted = requested
            .then(|| session.try_monge_marked_seam(origin, demand))
            .flatten();
        let current = match admitted {
            Some(minimum) => {
                optimized |= minimum.certified;
                probes += minimum.probes;
                row_minima = Some(minimum.row_minima);
                (minimum.cost, minimum.witnesses)
            }
            None => {
                if chart.is_none() {
                    chart = Some(super::faq_four_tick::sample_chart(&session, origin)?);
                }
                literal(chart.ok_or("chart unavailable")?, demand)
                    .ok_or("minimum demand refused")?
            }
        };
        result = Some(current);
    }
    let result = result.ok_or("minimum demand missing")?;
    let elapsed = started.elapsed().as_nanos();
    retained = retained.max(session.allocated_bytes());
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let reference = match chart {
        Some(chart) => chart,
        None => super::faq_four_tick::sample_chart(&session, origin)?,
    };
    if literal(reference, demand) != Some(result) {
        return Err("minimum literal differential".into());
    }
    let mut bytes = Vec::new();
    bytes.extend(result.0.to_le_bytes());
    bytes.extend(result.1.to_le_bytes());
    let mut measurement =
        session.future_measurement(request.profile, &request.case.name, elapsed, &bytes)?;
    measurement.exact_digest = digest(&bytes);
    measurement
        .work
        .as_object_mut()
        .ok_or("work receipt must be an object")?
        .insert(
            "mongeMarkedSeam".into(),
        serde_json::json!({"cost":result.0,"witnesses":result.1,"optimized":optimized,"rowMinima":row_minima,
                           "factorFallback":requested && !optimized && chart.is_none(),
                           "successfulCertificateSquareChecks":if optimized {9 * repetitions.max(1)} else {0},
                           "successfulCertificateCostEvaluations":if optimized {36 * repetitions.max(1)} else {0},
                           "fixedSourceReads":reads,"minimizationProbes":probes,
                           "literalChartReads":if chart.is_some() {256} else {0}}),
        );
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {
    use super::{super::measure_request_json, Demand, literal};
    use crate::RequiredExt;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::{faq_ai, monge};
    use crate::hashlife::scheduler::packed_parent::faq_four_tick::POISON_FAQ_PACKED;

    #[test]
    fn certified_monge_costs_match_literal_in_every_frame() {
        let fixed = [(9_u8, 6_u8), (6, 7), (7, 7), (8, 7), (6, 8), (9, 8)];
        let mut admitted = 0;
        for frame in 0..8 {
            for pattern in 0..64 {
                let mut words = [0_u64; 4];
                for (index, point) in fixed.into_iter().enumerate() {
                    if pattern & (1 << index) == 0 {
                        continue;
                    }
                    let (x, y) = faq_ai::point(frame, point).or_invariant("valid frame");
                    let (x, y) = (usize::from(x), usize::from(y));
                    words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
                }
                let demand = Demand {
                    frame,
                    seam: [0, 1, 2, 3, 4, 5],
                    marks: [(7, 7), (8, 7)]
                        .map(|p| faq_ai::point(frame, p).or_invariant("valid frame")),
                    weights: [3, 5],
                    live_range: [0, 6],
                };
                let mut reads = 0;
                let result = monge::solve(demand, |x, y| {
                    reads += 1;
                    let (x, y) = (usize::from(x), usize::from(y));
                    words[(y / 8) * 2 + x / 8] & (1_u64 << ((y % 8) * 8 + x % 8)) != 0
                });
                assert_eq!(reads, 6);
                if let Some(result) = result {
                    admitted += usize::from(result.certified);
                    assert_eq!(
                        Some((result.cost, result.witnesses)),
                        literal(words, demand)
                    );
                }
            }
        }
        assert!(admitted >= 8);
    }

    #[test]
    fn public_birth_obstruction_falls_back_with_all_exact_ties() -> Result<(), String> {
        let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"monge-birth-obstruction","family":"experimental","seed":0,"workload":{
                "kind":"monge-marked-seam","words":[0,0,0,0],"frame":0,"seam":[0,1,2,3,4,5],
                "marks":[[7,7],[8,7]],"weights":[1,0]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"mongeMarked":true}});
        for frame in 0..8 {
            let mut words = [0_u64; 4];
            let (x, y) = faq_ai::point(frame, (6, 7)).or_invariant("valid fixed cell");
            let (x, y) = (usize::from(x), usize::from(y));
            words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            let marks =
                [(7, 7), (8, 7)].map(|p| faq_ai::point(frame, p).or_invariant("valid frame"));
            request["case"]["workload"]["words"] = serde_json::json!(words);
            request["case"]["workload"]["frame"] = frame.into();
            request["case"]["workload"]["marks"] = serde_json::json!(marks);
            request["controls"]["mongeMarked"] = true.into();
            let candidate: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            let result = &candidate["measurement"]["work"]["mongeMarkedSeam"];
            // The first two row and column choices form [[0,0],[0,1]].
            assert_eq!(result["optimized"], false);
            assert_eq!(result["factorFallback"], true);
            assert_eq!(result["cost"], 0);
            assert_eq!(result["witnesses"], 0x9797_u16);
            request["controls"]["mongeMarked"] = false.into();
            let literal: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            assert_eq!(
                candidate["measurement"]["exactDigest"],
                literal["measurement"]["exactDigest"]
            );
        }
        request["case"]["workload"]["seam"] = serde_json::json!([1, 0, 2, 3, 4, 5]);
        for enabled in [false, true] {
            request["controls"]["mongeMarked"] = enabled.into();
            assert!(measure_request_json(&request.to_string()).is_err());
        }
        Ok(())
    }

    #[test]
    fn public_monge_cost_uses_guarded_source_and_rejects_non_monge() -> Result<(), String> {
        let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
            "case":{"name":"monge-marked-control","family":"experimental","seed":0,"workload":{
                "kind":"monge-marked-seam","words":[0,0,0,0],"frame":0,"seam":[0,1,2,3,4,5],
                "marks":[[7,7],[8,7]],"weights":[3,5]}},
            "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"mongeMarked":true}});
        for frame in 0..8 {
            let mut words = [0_u64; 4];
            let marks =
                [(7, 7), (8, 7)].map(|p| faq_ai::point(frame, p).or_invariant("valid frame"));
            for (x, y) in marks {
                let (x, y) = (usize::from(x), usize::from(y));
                words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
            }
            request["case"]["workload"]["words"] = serde_json::json!(words);
            request["case"]["workload"]["frame"] = frame.into();
            request["case"]["workload"]["marks"] = serde_json::json!(marks);
            request["controls"]["mongeMarked"] = true.into();
            POISON_FAQ_PACKED.with(|v| v.set(true));
            POISON_DEEP_OPEN.with(|v| v.set(true));
            let result = measure_request_json(&request.to_string());
            POISON_FAQ_PACKED.with(|v| v.set(false));
            POISON_DEEP_OPEN.with(|v| v.set(false));
            let candidate: serde_json::Value =
                serde_json::from_str(&result?).map_err(|e| e.to_string())?;
            let receipt = &candidate["measurement"]["work"]["mongeMarkedSeam"];
            assert_eq!(receipt["optimized"], true);
            assert_eq!(receipt["cost"], 0);
            assert_eq!(receipt["witnesses"], (1 << 0) | (1 << 15));
            assert_eq!(receipt["fixedSourceReads"], 6);
            assert_eq!(receipt["literalChartReads"], 0);
            assert!(receipt["minimizationProbes"].as_u64().unwrap_or(16) < 16);
            request["controls"]["mongeMarked"] = false.into();
            let baseline: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|e| e.to_string())?;
            assert_eq!(
                candidate["measurement"]["exactDigest"],
                baseline["measurement"]["exactDigest"]
            );
        }

        request["controls"]["mongeMarked"] = true.into();
        request["case"]["workload"]["words"] = serde_json::json!([0, 0, 0, 0]);
        request["case"]["workload"]["frame"] = 0.into();
        request["case"]["workload"]["marks"] = serde_json::json!([[7, 7], [8, 7]]);
        let fallback: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|e| e.to_string())?;
        assert_eq!(
            fallback["measurement"]["work"]["mongeMarkedSeam"]["optimized"],
            false
        );
        assert_eq!(
            fallback["measurement"]["work"]["mongeMarkedSeam"]["factorFallback"],
            true
        );
        request["case"]["workload"]["seam"] = serde_json::json!([1, 0, 2, 3, 4, 5]);
        assert!(measure_request_json(&request.to_string()).is_err());
        Ok(())
    }
}
