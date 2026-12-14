use super::measure_request_json;
#[cfg(not(feature = "authoritative-d4"))]
use crate::hashlife::future::promotion::CorpusCaseV1;

// This frozen future-profile corpus is for the production shape owner.
// Authoritative D4 has a separate paired workload and pressure gate.
#[cfg(not(feature = "authoritative-d4"))]
#[test]
fn frozen_selection_pressure_applies_and_reaches_its_declared_limit() -> Result<(), String> {
    let manifest: crate::hashlife::future::promotion::ApprovalManifestV1 =
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/benchmarks/policies/future_promotion_v1.json"
        )))
        .map_err(|error| error.to_string())?;
    let mut checked = 0;
    for case in manifest
        .expected_corpus
        .selection
        .iter()
        .filter(|case| case.family == "near-pressure")
    {
        let measure = |case: &CorpusCaseV1| -> Result<_, String> {
            let request = serde_json::json!({
                "schemaVersion": 1,
                "profile": "interface8",
                "case": case,
                "warmPrefix": true,
            });
            let reply: serde_json::Value =
                serde_json::from_str(&measure_request_json(&request.to_string())?)
                    .map_err(|error| error.to_string())?;
            let limit = reply["trackedMemoryLimitBytes"]
                .as_u64()
                .ok_or("pressure limit missing")?;
            let high_water = reply["observedRetainedHighWaterBytes"]
                .as_u64()
                .ok_or("pressure retained high-water missing")?;
            assert_eq!(Some(u128::from(limit)), case.allocation_hard_limit_bytes);
            assert!((1..=limit).contains(&high_water));
            assert_eq!(
                reply["measurement"]["candidateUnavailable"].as_u64(),
                Some(0)
            );
            let digest = reply["measurement"]["exactDigest"].clone();
            assert!(!digest.is_null());
            Ok((high_water, limit, digest))
        };
        let original = measure(case)?;
        // The reserved build uses compact indexes. Always replay the v1 case,
        // then exercise the same work with a smaller, independently named
        // budget. This test cannot publish a v1 pressure receipt.
        let (high_water, limit, _) = if cfg!(feature = "reserved-gc-step") {
            let mut supplement = case.clone();
            supplement.name.push_str("-reserved-3mib");
            supplement.allocation_hard_limit_bytes = Some(3 * 1024 * 1024);
            let compact = measure(&supplement)?;
            assert!(compact.1 < original.1);
            assert_eq!(compact.2, original.2);
            compact
        } else {
            original
        };
        assert!(
            u128::from(high_water) * 4 >= u128::from(limit) * 3,
            "{} retained_high_water={high_water} limit={limit}",
            case.name
        );
        checked += 1;
    }
    assert_ne!(checked, 0, "missing selection pressure workload");
    Ok(())
}

#[test]
fn family_profiles_execute_the_same_distinct_states() -> Result<(), String> {
    let mut request = serde_json::json!({
        "schemaVersion": 1,
        "profile": "interface8",
        "case": {
            "name": "family-protocol",
            "family": "reuse",
            "seed": 0,
            "workload": {
                "kind": "tile-family",
                "base": u64::MAX,
                "variable_bits": (1_u64 << 10) | (1_u64 << 13),
                "max_members": 4,
                "level": 3,
                "exponent": 0
            }
        },
        "warmPrefix": true
    });
    let mut expected = None;
    for profile in ["structural-only", "interface8", "candidate", "candidate-h2"] {
        request["profile"] = serde_json::Value::from(profile);
        let reply: serde_json::Value =
            serde_json::from_str(&measure_request_json(&request.to_string())?)
                .map_err(|error| error.to_string())?;
        let measurement = &reply["measurement"];
        if let Some(expected) = &expected {
            assert_eq!(&measurement["exactDigest"], expected);
        } else {
            expected = Some(measurement["exactDigest"].clone());
        }
        assert_eq!(measurement["generation"], 1);
        assert_eq!(measurement["fullGridMaterializations"], 0);
    }
    request["case"]["workload"]["max_members"] = serde_json::Value::from(5);
    assert!(measure_request_json(&request.to_string()).is_err());
    request["case"]["workload"]["max_members"] = serde_json::Value::from(4);
    request["case"]["workload"]["level"] = serde_json::Value::from(32);
    assert!(measure_request_json(&request.to_string()).is_err());
    Ok(())
}

#[test]
fn request_validation_and_child_identity_are_not_parent_assertions() -> Result<(), String> {
    let request = r#"{"schemaVersion":1,"profile":"candidate","case":{"name":"small","family":"reuse","seed":1,"workload":{"kind":"tile-pair","bits_a":18446744073709551615,"bits_b":18446744073709549567,"level":3,"exponent":0,"repetitions":2}},"warmPrefix":true}"#;
    let first: serde_json::Value =
        serde_json::from_str(&measure_request_json(request)?).map_err(|error| error.to_string())?;
    let second: serde_json::Value =
        serde_json::from_str(&measure_request_json(request)?).map_err(|error| error.to_string())?;
    assert_eq!(first["processId"], std::process::id());
    assert_eq!(first["zeroStartState"], true);
    assert_ne!(first["processNonce"], second["processNonce"]);
    assert_eq!(
        first["measurement"]["exactDigest"],
        second["measurement"]["exactDigest"]
    );
    assert!(measure_request_json("{}").is_err());
    Ok(())
}
