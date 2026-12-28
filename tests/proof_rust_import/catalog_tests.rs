use crate::proof_donors::{self, Donor};

#[test]
fn inventory_rejects_missing_ambiguous_and_malformed_donors() {
    let donor = Donor {
        alias: "one.rs",
        path: "src/one.rs",
        source: "",
    };
    let inventory = b"100644 0123456789012345678901234567890123456789 0\tsrc/one.rs\0";
    assert!(proof_donors::validate_inventory(inventory, &[donor]).is_ok());
    assert!(proof_donors::validate_inventory(b"", &[donor]).is_err());
    assert!(proof_donors::validate_inventory(inventory, &[donor, donor]).is_err());
    assert!(proof_donors::validate_inventory(&inventory[..inventory.len() - 1], &[donor]).is_err());
    let conflict = [inventory.as_slice(), inventory.as_slice()].concat();
    assert!(proof_donors::validate_inventory(&conflict, &[donor]).is_err());
    let mut malformed = inventory.to_vec();
    malformed[8] = b'g';
    assert!(proof_donors::validate_inventory(&malformed, &[donor]).is_err());
}

#[test]
fn registered_gc_dispatch_is_source_bound_and_fails_closed() -> Result<(), String> {
    use crate::lowering::gc_dispatch::{self, Relation};
    let mut contents = std::collections::HashMap::new();
    for donor in proof_donors::DONORS {
        contents.insert(donor.alias, donor.source.to_owned());
    }
    let output = gc_dispatch::translate(Relation::ShapeRetention, &contents)?;
    assert_eq!(
        output,
        crate::lowering::gc_shape_retention::translate(
            proof_donors::SHAPE_HANDLE.source,
            proof_donors::PROBE_TABLE.source,
            proof_donors::SHAPE_RECLAIM.source
        )?
    );
    assert_eq!(
        gc_dispatch::translate(Relation::SegmentInitialization, &contents)?,
        crate::lowering::gc_pool_init::translate(proof_donors::PREPARED_SEGMENT.source)?
    );
    let changed = proof_donors::SHAPE_HANDLE.source.replacen(
        "fn retain_for_gc_bounded",
        "fn retain_for_gc_changed",
        1,
    );
    assert_ne!(changed, proof_donors::SHAPE_HANDLE.source);
    contents.insert(proof_donors::SHAPE_HANDLE.alias, changed);
    assert!(gc_dispatch::translate(Relation::ShapeRetention, &contents).is_err());
    contents.remove(proof_donors::SHAPE_HANDLE.alias);
    assert!(gc_dispatch::translate(Relation::ShapeRetention, &contents).is_err());
    Ok(())
}

#[test]
fn all_gc_relations_reject_missing_and_malformed_inputs() -> Result<(), String> {
    use crate::lowering::gc_dispatch::{self, TRANSLATIONS};
    let contents: std::collections::HashMap<_, _> = proof_donors::DONORS
        .iter()
        .map(|donor| (donor.alias, donor.source.to_owned()))
        .collect();
    let mut relations = std::collections::HashSet::new();
    for entry in TRANSLATIONS {
        assert!(
            relations.insert(entry.relation),
            "duplicate relation: {}",
            entry.callable
        );
        gc_dispatch::translate(entry.relation, &contents)?;
        for donor in entry.donors {
            let mut missing = contents.clone();
            missing.remove(donor.alias);
            assert!(
                gc_dispatch::translate(entry.relation, &missing).is_err(),
                "{} accepted missing {}",
                entry.callable,
                donor.path
            );
            let mut malformed = contents.clone();
            malformed.insert(donor.alias, "invalid source ! ! !".to_owned());
            assert!(
                gc_dispatch::translate(entry.relation, &malformed).is_err(),
                "{} accepted malformed {}",
                entry.callable,
                donor.path
            );
        }
    }
    Ok(())
}

#[test]
fn head_identity_rejects_staged_and_recompiled_donor() -> Result<(), Box<dyn std::error::Error>> {
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let root =
        std::env::temp_dir().join(format!("asl-catalog-head-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root)?;
    let git = |args: &[&str]| -> Result<(), Box<dyn std::error::Error>> {
        let output = Command::new("git").current_dir(&root).args(args).output()?;
        if !output.status.success() {
            return Err(format!(
                "fixture git failed: {args:?}: status={}; stdout={} stderr={}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        Ok(())
    };
    git(&["init", "-q"])?;
    git(&["config", "core.autocrlf", "false"])?;
    std::fs::write(root.join("donor.rs"), "original LF\n")?;
    git(&["add", "donor.rs"])?;
    git(&[
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=no-hooks",
        "commit",
        "-q",
        "-m",
        "fixture",
    ])?;
    let original = Donor {
        alias: "donor.rs",
        path: "donor.rs",
        source: "original LF\n",
    };
    proof_donors::validate_selected(&root, &[original])?;

    std::fs::write(root.join("donor.rs"), "staged LF\n")?;
    git(&["add", "donor.rs"])?;
    std::fs::write(
        root.join("embed.rs"),
        "fn main() { print!(\"{}\", include_str!(\"donor.rs\")); }\n",
    )?;
    let binary = root.join(format!("embedded{}", std::env::consts::EXE_SUFFIX));
    let output = Command::new("rustc")
        .current_dir(&root)
        .args(["--edition", "2024", "embed.rs", "-o"])
        .arg(&binary)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "fixture recompile failed: status={}; stdout={} stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    let compiled = Command::new(&binary).output()?;
    if !compiled.status.success() {
        return Err("fixture executable failed".into());
    }
    let recompiled: &'static str = Box::leak(String::from_utf8(compiled.stdout)?.into_boxed_str());
    assert_eq!(recompiled, "staged LF\n");
    let changed = Donor {
        source: recompiled,
        ..original
    };
    proof_donors::validate_membership_selected(&root, &[changed])?;
    assert!(proof_donors::validate_selected(&root, &[changed]).is_err());
    git(&["reset", "-q", "HEAD", "--", "donor.rs"])?;
    assert!(proof_donors::validate_selected(&root, &[changed]).is_err());
    std::fs::write(root.join("donor.rs"), "original LF\n")?;
    assert!(proof_donors::validate_selected(&root, &[changed]).is_err());
    proof_donors::validate_selected(&root, &[original])?;
    std::fs::remove_dir_all(root)?;
    Ok(())
}
