use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn required_executable(name: &str) -> Result<PathBuf, String> {
    let path = std::env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} is required"))?;
    let metadata = fs::symlink_metadata(&path)
        .map_err(|error| format!("invalid executable {}: {error}", path.display()))?;
    if !metadata.file_type().is_file() {
        return Err(format!(
            "{} is not a regular non-symlink executable",
            path.display()
        ));
    }
    Ok(path)
}

pub(super) fn file_sha256(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path)
        .map_err(|error| format!("cannot fingerprint executable {}: {error}", path.display()))?;
    Ok(sha256(&bytes))
}

pub(super) fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::{
        FROZEN_HOLDOUT_SHA256, FROZEN_SELECTION_SHA256, paired_threshold,
        planned_process_executions, pressure_assertion_satisfied, pressure_ratio_satisfied,
        validate_profile_inventory,
    };
    use crate::hashlife::future::promotion::ApprovalManifestV1;
    use crate::hashlife::future::promotion::validator::frozen_cases_sha256;

    #[test]
    fn frozen_inventory_is_pinned_and_bounded() -> Result<(), String> {
        let manifest: ApprovalManifestV1 = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/benchmarks/future_promotion_v1.json"
        )))
        .map_err(|error| format!("frozen manifest must parse: {error}"))?;
        assert_eq!(
            frozen_cases_sha256(&manifest.expected_corpus.selection).as_deref(),
            Some(FROZEN_SELECTION_SHA256)
        );
        assert_eq!(
            frozen_cases_sha256(&manifest.expected_corpus.holdout).as_deref(),
            Some(FROZEN_HOLDOUT_SHA256)
        );
        validate_profile_inventory(&manifest.expected_corpus.selection, "selection")?;
        validate_profile_inventory(&manifest.expected_corpus.holdout, "holdout")?;
        assert_eq!(planned_process_executions(&manifest), Ok(800));
        Ok(())
    }

    #[test]
    fn paired_thresholds_are_inclusive_and_checked() {
        assert_eq!(paired_threshold(90, 10, 100, 9), Ok(true));
        assert_eq!(paired_threshold(91, 10, 100, 9), Ok(false));
        assert!(paired_threshold(u128::MAX, 10, 100, 9).is_err());
    }

    #[test]
    fn pressure_requires_density_and_available_candidate_execution() {
        assert!(pressure_ratio_satisfied(3, 4));
        assert!(!pressure_ratio_satisfied(2, 4));
        assert!(pressure_assertion_satisfied("near-pressure", true, true, 0));
        assert!(!pressure_assertion_satisfied(
            "near-pressure",
            true,
            true,
            1
        ));
        assert!(!pressure_assertion_satisfied(
            "near-pressure",
            false,
            true,
            0
        ));
    }
}
