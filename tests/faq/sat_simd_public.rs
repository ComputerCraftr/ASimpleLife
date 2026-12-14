//! Check the two actual scheduler paths on identical public session work.
use a_simple_life::hashlife::measure_request_json;
use serde_json::{Value, json};

fn run(
    constraint: bool,
    miter: bool,
    parent: bool,
    packed_parent: bool,
    seed: u64,
    side: usize,
    generations: usize,
) -> Result<Value, String> {
    let request = json!({
        "schemaVersion": 1,
        "profile": "structural-only",
        "warmPrefix": false,
        "controls": {
            "warmHit": false,
            "packedParent": packed_parent,
            "separator": false,
            "separatorCandidate": false,
            "directCanonical": false,
            "exhaustiveOrientations": false,
            "h2EmptyGuard": false,
            "constraintSeparator": constraint,
            "miterFullcrop": miter,
            "miterParent": parent
        },
        "case": {
            "name": "joint-sat-simd-cold",
            "family": "cold",
            "seed": seed,
            "workload": {"kind": "seeded-soup", "side": side, "generations": generations}
        }
    });
    serde_json::from_str(&measure_request_json(&request.to_string())?)
        .map_err(|error| error.to_string())
}

#[test]
fn public_constraint_and_simd_scheduler_agree_on_same_cold_workload() -> Result<(), String> {
    let constrained = run(true, false, false, false, 17493, 32, 16)?;
    let ordinary = run(false, false, false, false, 17493, 32, 16)?;
    let a = &constrained["measurement"];
    let b = &ordinary["measurement"];
    assert_eq!(a["exactDigest"], b["exactDigest"]);
    assert!(
        a["constraintReceipt"]["hits"].as_u64().unwrap_or(0) > 0,
        "no constraint dispatch: {a}"
    );
    assert_eq!(b["constraintReceipt"]["hits"], 0);
    assert!(
        b["pathReceipt"]["baseTransitionLanes"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "no base lane dispatch: {b}"
    );
    #[cfg(target_arch = "aarch64")]
    if std::env::var("ASIMPLELIFE_HASHLIFE_KERNEL").as_deref() != Ok("scalar") {
        assert!(
            b["pathReceipt"]["nativeBaseTransitionLanes"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "no native SIMD base lane: {b}"
        );
    }
    Ok(())
}

#[cfg(all(feature = "packed-leaf", feature = "authoritative-d4"))]
#[test]
fn public_fullcrop_miter_reuses_a_real_session_result() -> Result<(), String> {
    let candidate = run(false, true, false, false, 17493, 32, 16)?;
    let baseline = run(false, false, false, false, 17493, 32, 16)?;
    let a = &candidate["measurement"];
    let b = &baseline["measurement"];
    assert_eq!(a["exactDigest"], b["exactDigest"]);
    assert_eq!(a["pathReceipt"]["miterReceipt"]["miterEnabled"], true);
    assert!(b["pathReceipt"].get("miterReceipt").is_none());
    assert!(
        a["pathReceipt"]["miterReceipt"]["miterHits"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "no actual miter hit: {a}"
    );
    assert!(
        a["pathReceipt"]["miterReceipt"]["miterVerifyWork"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    Ok(())
}

#[test]
fn public_parent_miter_matches_exact_scheduler() -> Result<(), String> {
    let mut total_hits = 0;
    let mut correlated_hits = 0;
    for seed in [17493, 23271, 52301, 1387] {
        let candidate = run(false, false, true, true, seed, 32, 16)?;
        let baseline = run(false, false, false, true, seed, 32, 16)?;
        let a = &candidate["measurement"];
        let b = &baseline["measurement"];
        assert_eq!(a["exactDigest"], b["exactDigest"], "seed {seed}");
        let parent = &a["pathReceipt"]["miterReceipt"]["parent"];
        assert_eq!(parent["enabled"], true);
        #[cfg(feature = "future-memory-audit")]
        {
            assert_eq!(parent["childReadsAudited"], true);
            assert_eq!(parent["hitChildReads"], 0, "seed {seed}");
        }
        let hits = parent["hits"].as_u64().ok_or("missing parent hit count")?;
        if cfg!(all(feature = "packed-leaf", feature = "authoritative-d4")) {
            assert!(parent["verifyWork"].as_u64().is_some_and(|work| work > 0));
            assert!(parent["witnesses"].as_u64().is_some_and(|n| n > 0));
            assert_eq!(parent["witnesses"], parent["different"]);
        } else {
            assert_eq!(parent["attempts"], 0);
        }
        total_hits += hits;
        correlated_hits += parent["correlatedHits"]
            .as_u64()
            .ok_or("missing joint hit count")?;
        eprintln!("seed={seed} parent={parent}");
    }
    assert_eq!(
        total_hits > 0,
        cfg!(all(feature = "packed-leaf", feature = "authoritative-d4"))
    );
    assert_eq!(
        correlated_hits > 0,
        cfg!(all(feature = "packed-leaf", feature = "authoritative-d4"))
    );
    Ok(())
}
