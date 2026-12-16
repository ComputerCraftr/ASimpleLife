//! Public source-bound four-tick minimum demand and independent scalar check.
use super::{
    AllocationAuditCheckpoint, BitGrid, HashLifeSession, Measurement, Request, allocation_limit,
    corpus_v1_soft_limit, digest,
};

use crate::hashlife::scheduler::packed_parent::deep_constraint::monge_four_tick::{
    self, CostDemand,
};

fn literal(words: [u64; 4], demand: CostDemand) -> Option<[[u64; 2]; 2]> {
    if demand.chart.frame >= 8 || demand.chart.seam != [0, 1, 2, 3, 4, 5] {
        return None;
    }
    let transform = |(mut x, mut y): (usize, usize)| {
        if demand.chart.frame & 1 != 0 {
            x = 15 - x;
        }
        for _ in 0..demand.chart.frame / 2 {
            (x, y) = (15 - y, x);
        }
        (x, y)
    };
    let marks = [(6, 7), (8, 7)].map(transform);
    if demand.chart.marks
        != marks.map(|(x, y)| {
            (
                u8::try_from(x).unwrap_or(255),
                u8::try_from(y).unwrap_or(255),
            )
        })
    {
        return None;
    }
    let ports = [(5, 4), (9, 4), (5, 7), (9, 7), (5, 10), (9, 10)].map(transform);
    let latent = transform((6, 6));
    let mut factors = [[0_u64; 2]; 2];
    let lanes = if demand.carry_sector { 4 } else { 32 };
    for index in 0..lanes {
        let row = index / 8;
        let col = (index / 2) % 4;
        let inlet = if demand.carry_sector {
            [true, false, index & 2 != 0, index & 1 != 0, false, true]
        } else {
            [
                row & 1 != 0,
                col & 1 != 0,
                row & 2 != 0,
                col & 2 != 0,
                false,
                false,
            ]
        };
        let mut board = [[false; 16]; 16];
        for (y, line) in board.iter_mut().enumerate() {
            for (x, cell) in line.iter_mut().enumerate() {
                *cell = words[crate::hashlife::tile_layout::slot(2, x, y)]
                    & (1_u64 << crate::hashlife::tile_layout::bit(x, y))
                    != 0;
            }
        }
        for (position, value) in ports.into_iter().zip(inlet) {
            board[position.1][position.0] = value;
        }
        if !demand.carry_sector {
            board[latent.1][latent.0] = index & 1 != 0;
        }
        for tick in 1..=4 {
            let mut next = [[false; 16]; 16];
            for y in 1..15 {
                for x in 1..15 {
                    let mut n = 0;
                    for dy in 0..3 {
                        for dx in 0..3 {
                            if (dx, dy) != (1, 1) {
                                n += u8::from(board[y + dy - 1][x + dx - 1]);
                            }
                        }
                    }
                    next[y][x] = n == 3 || (n == 2 && board[y][x]);
                }
            }
            board = next;
            if tick == 2 || tick == 4 {
                for (i, (x, y)) in marks.into_iter().enumerate() {
                    factors[tick / 2 - 1][i] |= u64::from(board[y][x]) << index;
                }
            }
        }
    }
    Some(factors)
}

/// Check publication independently of both production summarizers. A tie on
/// a latent inlet is local to its cell, even if that cell loses globally.
fn literal_summary(demand: CostDemand, factors: [[u64; 2]; 2]) -> (u16, u32, [u8; 4]) {
    let cost = |i: usize| -> u16 {
        factors[1]
            .iter()
            .zip(demand.chart.weights)
            .filter_map(|(bits, weight)| (bits & (1_u64 << i) != 0).then_some(u16::from(weight)))
            .sum()
    };
    let mut witnesses = 0;
    let mut rows = [0; 4];
    if demand.carry_sector {
        let best = (0..4).map(cost).min().unwrap_or(u16::MAX);
        for i in 0..4 {
            if cost(i) == best {
                witnesses |= 1 << i;
            }
        }
        return (best, witnesses, rows);
    }
    let mut best = u16::MAX;
    for (r, a) in demand.rows.into_iter().enumerate() {
        let mut row_best = u16::MAX;
        for b in demand.columns {
            let i = usize::from(a) * 8 + usize::from(b) * 2;
            let pair = [cost(i), cost(i + 1)];
            let local = pair[0].min(pair[1]);
            for (z, value) in pair.into_iter().enumerate() {
                if value == local {
                    witnesses |= 1 << (i + z);
                }
            }
            if local < row_best {
                row_best = local;
                rows[r] = b;
            }
        }
        best = best.min(row_best);
    }
    (best, witnesses, rows)
}

pub(super) fn measure(
    request: &Request,
    words: [u64; 4],
    demand: CostDemand,
    budget: usize,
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
        return Err("invalid four-tick minimum workload".into());
    }
    checkpoint(AllocationAuditCheckpoint::BeforeSolver);
    let start = std::time::Instant::now();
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
        .map_err(|e| format!("four-tick minimum load: {e:?}"))?;
    let mut retained = session.allocated_bytes();
    if background.1 > 0 {
        session
            .advance_root(background.1)
            .map_err(|e| format!("minimum prelude: {e:?}"))?;
        retained = retained.max(session.allocated_bytes());
        session.benchmark_finish_active_run();
    }
    let mut chart = None;
    let mut result = None;
    let mut optimized = false;
    let mut successful = 0_u32;
    let (mut reads, mut factors, mut probes, mut work) = (0, 0, 0, 0);
    for _ in 0..repetitions.max(1) {
        let admitted = requested
            .then(|| session.try_monge_four_tick(requested, true, origin, demand, budget))
            .flatten();
        let value = match admitted {
            Some(value) => {
                optimized |= value.certified;
                successful += u32::from(value.certified);
                reads += value.source_reads;
                factors += value.life_factors;
                probes += value.probes;
                work += value.work_bound;
                value
            }
            None => {
                if chart.is_none() {
                    chart = Some(super::faq_four_tick::sample_chart(&session, origin)?);
                }
                let output =
                    literal(chart.ok_or("chart unavailable")?, demand).ok_or("demand refused")?;
                monge_four_tick::exact_result(demand, output).ok_or("invalid ordering")?
            }
        };
        result = Some(value);
    }
    let result = result.ok_or("missing result")?;
    let elapsed = start.elapsed().as_nanos();
    retained = retained.max(session.allocated_bytes());
    checkpoint(AllocationAuditCheckpoint::AfterSolver);
    let source = match chart {
        Some(words) => words,
        None => super::faq_four_tick::sample_chart(&session, origin)?,
    };
    let observed = literal(source, demand).ok_or("demand refused")?;
    if result.factors != observed
        || (result.min_cost, result.witnesses, result.row_minima)
            != literal_summary(demand, observed)
    {
        return Err("four-tick minimum literal differential".into());
    }
    let mut bytes = Vec::new();
    bytes.extend(result.min_cost.to_le_bytes());
    bytes.extend(result.witnesses.to_le_bytes());
    for frame in result.factors {
        for lane in frame {
            bytes.extend(lane.to_le_bytes());
        }
    }
    let mut measurement =
        session.future_measurement(request.profile, &request.case.name, elapsed, &bytes)?;
    measurement.exact_digest = digest(&bytes);
    measurement.work.as_object_mut().ok_or("receipt object")?.insert("mongeFourTick".into(),
        serde_json::json!({"cost":result.min_cost,"witnesses":result.witnesses,"optimized":optimized,
          "factorFallback":requested && !optimized && chart.is_none(),
          "carryMinors":result.carry_minors,"rowMinima":result.row_minima,
          "successfulCertificateSquareChecks":if demand.carry_sector { successful } else {9 * successful},
          "successfulCertificateCostEvaluations":if demand.carry_sector {8 * successful} else {72 * successful},
          "fixedSourceReads":reads,"lifeFactors":factors,"workBound":work,"minimizationProbes":probes,
          "literalChartReads":if chart.is_some(){256}else{0},"receiverFactors":result.factors}));
    Ok((measurement, zero, retained))
}

#[cfg(test)]
mod tests {
    use super::super::measure_request_json;
    use crate::hashlife::future::POISON_FUTURE_ACQUISITION;
    use crate::hashlife::scheduler::POISON_DEPENDENCY_EXPANSION;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::POISON_DEEP_OPEN;
    use crate::hashlife::scheduler::packed_parent::deep_constraint::faq_ai;
    use crate::hashlife::scheduler::packed_parent::faq_four_tick::POISON_FAQ_PACKED;

    #[test]
    fn public_four_tick_cost_preserves_both_latent_witnesses_and_frame() -> Result<(), String> {
        let sources = [
            vec![0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76],
            vec![13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76],
        ];
        let mut reference = None;
        for live in sources {
            for frame in 0..8 {
                let mut words = [0_u64; 4];
                for index in &live {
                    let point = (
                        u8::try_from(3 + index % 9).map_err(|_| "x")?,
                        u8::try_from(3 + index / 9).map_err(|_| "y")?,
                    );
                    let (x, y) = faq_ai::point(frame, point).ok_or("frame")?;
                    let (x, y) = (usize::from(x), usize::from(y));
                    words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
                }
                let marks = [(6, 7), (8, 7)].map(|p| faq_ai::point(frame, p).unwrap_or((255, 255)));
                let mut request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
                  "case":{"name":"four-tick-cost","family":"experimental","seed":0,"workload":{
                    "kind":"monge-four-tick","words":words,"frame":frame,"seam":[0,1,2,3,4,5],
                    "marks":marks,"weights":[3,5],"rows":[1,0,2,3],"columns":[1,3,2,0],"work_budget":10000}},
                  "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                    "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"mongeMarked":true}});
                POISON_FUTURE_ACQUISITION.with(|p| p.set(true));
                POISON_DEPENDENCY_EXPANSION.with(|p| p.set(true));
                POISON_FAQ_PACKED.with(|p| p.set(true));
                POISON_DEEP_OPEN.with(|p| p.set(true));
                let candidate = measure_request_json(&request.to_string());
                POISON_FUTURE_ACQUISITION.with(|p| p.set(false));
                POISON_DEPENDENCY_EXPANSION.with(|p| p.set(false));
                POISON_FAQ_PACKED.with(|p| p.set(false));
                POISON_DEEP_OPEN.with(|p| p.set(false));
                let candidate: serde_json::Value =
                    serde_json::from_str(&candidate?).map_err(|e| e.to_string())?;
                let receipt = &candidate["measurement"]["work"]["mongeFourTick"];
                assert_eq!(receipt["optimized"], true);
                assert_eq!(receipt["cost"], 0);
                assert_eq!(receipt["witnesses"], 0x9eed_beba_u32);
                assert_eq!(receipt["fixedSourceReads"], 92);
                assert_eq!(receipt["literalChartReads"], 0);
                assert!(receipt["minimizationProbes"].as_u64().unwrap_or(16) < 16);
                let digest = candidate["measurement"]["exactDigest"]
                    .as_str()
                    .ok_or("digest")?
                    .to_string();
                if let Some(ref expected) = reference {
                    assert_eq!(&digest, expected);
                } else {
                    reference = Some(digest.clone());
                }
                request["controls"]["mongeMarked"] = false.into();
                let baseline: serde_json::Value =
                    serde_json::from_str(&measure_request_json(&request.to_string())?)
                        .map_err(|e| e.to_string())?;
                assert_eq!(digest, baseline["measurement"]["exactDigest"]);
                request["controls"]["mongeMarked"] = true.into();
                request["case"]["workload"]["rows"] = serde_json::json!([0, 1, 2, 3]);
                request["case"]["workload"]["columns"] = serde_json::json!([0, 1, 2, 3]);
                let fallback: serde_json::Value =
                    serde_json::from_str(&measure_request_json(&request.to_string())?)
                        .map_err(|e| e.to_string())?;
                assert_eq!(
                    fallback["measurement"]["work"]["mongeFourTick"]["optimized"],
                    false
                );
                assert_eq!(
                    fallback["measurement"]["work"]["mongeFourTick"]["factorFallback"],
                    true
                );
                assert_eq!(digest, fallback["measurement"]["exactDigest"]);
                // A denied work budget forces the literal chart path. Reusing
                // that sample must retain every tied local witness and row order.
                request["case"]["workload"]["work_budget"] = 1.into();
                request["case"]["workload"]["repetitions"] = 3.into();
                let repeated: serde_json::Value =
                    serde_json::from_str(&measure_request_json(&request.to_string())?)
                        .map_err(|e| e.to_string())?;
                let saved = &repeated["measurement"]["work"]["mongeFourTick"];
                assert_eq!(saved["fixedSourceReads"], 0);
                assert_eq!(saved["literalChartReads"], 256);
                assert_eq!(saved["factorFallback"], false);
                assert_eq!(saved["witnesses"], 0x9eed_beba_u32);
                assert_eq!(
                    saved["rowMinima"],
                    fallback["measurement"]["work"]["mongeFourTick"]["rowMinima"]
                );
                assert_eq!(digest, repeated["measurement"]["exactDigest"]);
                request["case"]["workload"]["seam"] = serde_json::json!([1, 0, 2, 3, 4, 5]);
                assert!(measure_request_json(&request.to_string()).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn public_carry_changes_curvature_in_every_frame() -> Result<(), String> {
        let fixed = [
            (8, 6),
            (4, 6),
            (3, 6),
            (5, 5),
            (8, 8),
            (9, 9),
            (8, 7),
            (6, 6),
            (9, 6),
        ];
        for frame in 0..8 {
            for carry in [false, true] {
                let mut words = [0_u64; 4];
                for point in fixed.into_iter().chain(carry.then_some((6, 8))) {
                    let (x, y) = faq_ai::point(frame, point).ok_or("frame")?;
                    let (x, y) = (usize::from(x), usize::from(y));
                    words[(y / 8) * 2 + x / 8] |= 1_u64 << ((y % 8) * 8 + x % 8);
                }
                let marks = [(6, 7), (8, 7)].map(|p| faq_ai::point(frame, p).unwrap_or((255, 255)));
                let request = serde_json::json!({"schemaVersion":1,"profile":"interface8","warmPrefix":false,
                  "case":{"name":"carry-curvature","family":"experimental","seed":0,"workload":{
                    "kind":"monge-four-tick","words":words,"frame":frame,"seam":[0,1,2,3,4,5],
                    "marks":marks,"weights":[2,5],"rows":[0,1,2,3],"columns":[0,1,2,3],
                    "work_budget":10000,"carry_sector":true}},
                  "controls":{"warmHit":false,"packedParent":false,"separator":false,"separatorCandidate":false,
                    "directCanonical":false,"exhaustiveOrientations":false,"h2EmptyGuard":false,"mongeMarked":true}});
                POISON_FUTURE_ACQUISITION.with(|p| p.set(true));
                POISON_DEPENDENCY_EXPANSION.with(|p| p.set(true));
                POISON_FAQ_PACKED.with(|p| p.set(true));
                POISON_DEEP_OPEN.with(|p| p.set(true));
                let result = measure_request_json(&request.to_string());
                POISON_FUTURE_ACQUISITION.with(|p| p.set(false));
                POISON_DEPENDENCY_EXPANSION.with(|p| p.set(false));
                POISON_FAQ_PACKED.with(|p| p.set(false));
                POISON_DEEP_OPEN.with(|p| p.set(false));
                let result: serde_json::Value =
                    serde_json::from_str(&result?).map_err(|e| e.to_string())?;
                let receipt = &result["measurement"]["work"]["mongeFourTick"];
                assert_eq!(receipt["optimized"], carry);
                assert_eq!(
                    receipt["carryMinors"],
                    serde_json::json!([0, if carry { -5 } else { 5 }])
                );
                assert_eq!(receipt["cost"], if carry { 2 } else { 0 });
                assert_eq!(receipt["witnesses"], if carry { 8 } else { 4 });
                let factors = &receipt["receiverFactors"][1];
                let factors = [
                    factors[0].as_u64().ok_or("factor")?,
                    factors[1].as_u64().ok_or("factor")?,
                ];
                let costs = (0..4)
                    .map(|i| {
                        (u8::from((factors[0] >> i) & 1 != 0) * 2)
                            + (u8::from((factors[1] >> i) & 1 != 0) * 5)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    costs,
                    if carry {
                        vec![7, 7, 7, 2]
                    } else {
                        vec![5, 2, 0, 2]
                    }
                );
                if carry {
                    assert_eq!(receipt["fixedSourceReads"], 93);
                    assert_eq!(receipt["literalChartReads"], 0);
                } else {
                    assert_eq!(receipt["literalChartReads"], 0);
                    assert_eq!(receipt["factorFallback"], true);
                }
            }
        }
        Ok(())
    }
}
