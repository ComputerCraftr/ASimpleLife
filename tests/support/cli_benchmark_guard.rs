use std::path::PathBuf;

pub(super) struct CheckedCli {
    pub(super) program: PathBuf,
    pub(super) args: Vec<String>,
    pub(super) cwd: PathBuf,
    pub(super) output_directory: PathBuf,
}

pub(super) fn cli_benchmark_grammar(args: &[String]) -> bool {
    if args.len() == 15 {
        return args[0..4] == ["--headless", "--pattern", "random", "--width"]
            && args[4].parse::<u32>().is_ok_and(|n| (1..=256).contains(&n))
            && args[5] == "--height"
            && args[6].parse::<u32>().is_ok_and(|n| (1..=256).contains(&n))
            && args[7] == "--seed"
            && args[8].parse::<u64>().is_ok()
            && args[9] == "--target-generation"
            && args[10].parse::<u64>().is_ok_and(|n| n <= 8192)
            && args[11] == "--hashlife-memory-mib"
            && matches!(args[12].as_str(), "32" | "896")
            && args[13] == "--export-rle"
            && std::path::Path::new(&args[14]).is_absolute();
    }
    if args.len() == 7 {
        return args[0..2] == ["--headless", "--load"]
            && std::path::Path::new(&args[2]).is_absolute()
            && args[3..6] == ["--hashlife-memory-mib", "896", "--export-rle"]
            && std::path::Path::new(&args[6]).is_absolute();
    }
    if args.len() == 5 {
        return args[0] == "--headless"
            && args[1] == "--load"
            && matches!(args[3].as_str(), "--export-binary" | "--export-rle")
            && std::path::Path::new(&args[2]).is_absolute()
            && std::path::Path::new(&args[4]).is_absolute();
    }
    args.len() == 11
        && args[0] == "--headless"
        && args[1] == "--load"
        && std::path::Path::new(&args[2]).is_absolute()
        && args[3..]
            == [
                "--steps",
                "1",
                "--width",
                "1",
                "--height",
                "1",
                "--delay-ms",
                "0",
            ]
}

pub(super) fn versioned_split_path(program: &std::path::Path, target: &std::path::Path) -> bool {
    program
        .strip_prefix(target.join("d4-split-v3"))
        .ok()
        .and_then(|relative| {
            let parts: Vec<_> = relative.components().collect();
            match parts.as_slice() {
                [revision, role, file] | [revision, role, _, file] => Some(
                    revision.as_os_str().to_str().is_some_and(|s| {
                        s.len() == 40
                            && s.bytes()
                                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
                    }) && matches!(role.as_os_str().to_str(), Some("candidate" | "reference"))
                        && file.as_os_str() == "a_simple_life"
                        && match parts.as_slice() {
                            [_, _, _] => true,
                            [_, candidate, variant, _] => {
                                candidate.as_os_str() == "candidate"
                                    && matches!(
                                        variant.as_os_str().to_str(),
                                        Some(
                                            "d4-only-v1"
                                                | "d4-task-reuse-v1"
                                                | "d4-task-flat-v1"
                                                | "d4-task-flat-node-v1"
                                        )
                                    )
                            }
                            _ => false,
                        },
                ),
                _ => None,
            }
        })
        .unwrap_or(false)
}

// The short-continuation campaign has its own fixed workload grammar and
// artifact namespace. It does not widen the existing D4 benchmark grammar.
pub(super) fn short_continuation_grammar(args: &[String]) -> bool {
    args.len() == 15
        && args[0..4] == ["--headless", "--pattern", "random", "--width"]
        && args[5] == "--height"
        && args[7] == "--seed"
        && args[8].parse::<u64>().is_ok()
        && args[9] == "--target-generation"
        && args[11] == "--hashlife-memory-mib"
        && args[13] == "--export-rle"
        && std::path::Path::new(&args[14]).is_absolute()
        && matches!(
            (
                args[4].as_str(),
                args[6].as_str(),
                args[10].as_str(),
                args[12].as_str()
            ),
            ("1728", "128", "3", "32")
                | ("1728", "192", "3", "32")
                | ("512", "384", "3", "2048")
                | ("1536", "1024", "3", "2048")
                | ("1728", "1024", "2", "32")
        )
}

pub(super) fn versioned_short_path(program: &std::path::Path, target: &std::path::Path) -> bool {
    ["short-continuation-v1", "short-continuation-v2"].into_iter().any(|version| program.strip_prefix(target.join(version)).ok().is_some_and(|relative| {
        let parts: Vec<_> = relative.components().collect();
        matches!(parts.as_slice(), [revision, role, file]
            if revision.as_os_str().to_str().is_some_and(|s| s.len() == 40
                && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
            && matches!(role.as_os_str().to_str(), Some("stock" | "candidate" | "stock-audit" | "candidate-audit"))
            && file.as_os_str() == "a_simple_life")
    }))
}

pub(super) fn validate_cli_benchmark(
    program: &std::path::Path,
    args: &[String],
    cwd: &std::path::Path,
    output_directory: &std::path::Path,
    digest: Option<&str>,
    timeout_millis: u64,
    stdout_limit: usize,
) -> Result<CheckedCli, Box<dyn std::error::Error>> {
    let checkout = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR"))?;
    let target = std::fs::canonicalize(checkout.join("target"))?;
    let expected = checkout.join("target/release/a_simple_life");
    let split_candidate = target.join("d4-split-v3/candidate/a_simple_life");
    let split_reference = target.join("d4-split-v3/reference/a_simple_life");
    let versioned = versioned_split_path(program, &target);
    let short = versioned_short_path(program, &target);
    let split = program == split_candidate || program == split_reference || versioned || short;
    if !std::fs::symlink_metadata(program)?.file_type().is_file()
        || std::fs::canonicalize(program)? != program
        || !program.starts_with(&target)
        || (!split
            && (!std::fs::symlink_metadata(&expected)?.file_type().is_file()
                || program != std::fs::canonicalize(expected)?))
        || std::fs::canonicalize(cwd)? != checkout
        || !(if short {
            short_continuation_grammar(args)
        } else {
            cli_benchmark_grammar(args)
        })
        || timeout_millis == 0
        || timeout_millis > 300_000
        || stdout_limit == 0
        || stdout_limit > 4 * 1024 * 1024
    {
        return Err("unsupported CLI benchmark launch".into());
    }
    let mut args = args.to_vec();
    if args[1] == "--load" {
        let input = std::fs::canonicalize(&args[2])?;
        if !input.starts_with(&target) || !std::fs::metadata(&input)?.is_file() {
            return Err("CLI benchmark input must be a target regular file".into());
        }
        args[2] = input.to_str().ok_or("non-UTF8 input")?.to_owned();
    }
    if matches!(args.len(), 5 | 7 | 15) {
        let index = args.len() - 1;
        let output = std::path::Path::new(&args[index]);
        let parent = std::fs::canonicalize(output.parent().ok_or("missing output parent")?)?;
        let name = output.file_name().ok_or("missing output name")?;
        if !parent.starts_with(&target) {
            return Err("CLI benchmark output must be under target".into());
        }
        if short && parent != std::fs::canonicalize(output_directory)? {
            return Err("short benchmark output must be in its supervised directory".into());
        }
        args[index] = parent
            .join(name)
            .to_str()
            .ok_or("non-UTF8 output")?
            .to_owned();
    }
    let output_directory = std::fs::canonicalize(output_directory)?;
    if !output_directory.starts_with(&target) || !output_directory.is_dir() {
        return Err("CLI supervisor output directory must be under target".into());
    }
    if digest != Some(sha256_file(program)?.as_str()) {
        return Err("CLI benchmark executable digest mismatch".into());
    }
    Ok(CheckedCli {
        program: program.to_path_buf(),
        args,
        cwd: checkout,
        output_directory,
    })
}

pub(super) fn sha256_file(path: &std::path::Path) -> Result<String, Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}
