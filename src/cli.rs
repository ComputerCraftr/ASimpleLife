use std::env;

use crate::benchmark::BenchmarkFormat;
use crate::generators::pattern_by_name;
use crate::hashlife::HashLifeLimits;

/// Report an existing failure without panicking or changing the exit status
/// when a pipe has closed. Also safe to call during teardown.
pub fn report_error(message: std::fmt::Arguments<'_>) {
    use std::io::Write;
    match writeln!(std::io::stderr().lock(), "{message}") {
        Ok(()) => (),
        Err(_) => {
            // No second diagnostic sink when stderr is unavailable.
        }
    }
}

const APP_PATTERN_HELP: &str = "glider | blinker | block | pulsar | diehard | acorn | r_pentomino | gosper_glider_gun | glider_producing_switch_engine | blinker_puffer_1 | random";
const BENCHMARK_FAMILY_HELP: &str = "iid,structured,clustered,smallbox,smallbox_5x5,methuselah,mover,gun,delayed,ash,gadget,emitter";

#[derive(Debug, Clone)]
pub struct QftRequest {
    pub program: String,
    pub input: u8,
    pub devkit: std::path::PathBuf,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub pattern: String,
    pub steps: usize,
    pub steps_explicit: bool,
    pub max_generations: Option<u64>,
    pub target_generation: Option<u64>,
    pub step_generations: u64,
    pub delay_ms: u64,
    pub width: usize,
    pub height: usize,
    pub classify_only: bool,
    pub seed: u64,
    pub run_mode: RunMode,
    pub hashlife_limits: HashLifeLimits,
    pub load: Option<String>,
    pub qft: Option<QftRequest>,
    pub export_rle: Option<String>,
    pub export_binary: Option<String>,
    pub export_macrocell: Option<String>,
    pub export_life106: Option<String>,
    pub export_plaintext: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    Auto,
    Tui,
    Headless,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            pattern: "glider".to_string(),
            steps: 200,
            steps_explicit: false,
            max_generations: None,
            target_generation: None,
            step_generations: 1,
            delay_ms: 80,
            width: 80,
            height: 24,
            classify_only: false,
            seed: 1,
            run_mode: RunMode::Auto,
            hashlife_limits: HashLifeLimits::default(),
            load: None,
            qft: None,
            export_rle: None,
            export_binary: None,
            export_macrocell: None,
            export_life106: None,
            export_plaintext: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Error(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchmarkCliConfig {
    pub format: BenchmarkFormat,
    pub families: Vec<String>,
    pub predictor_max_generations: Option<u64>,
    pub oracle_max_generations: Option<u64>,
    pub randomized: bool,
    pub seed: Option<u64>,
    pub cases_per_family: Option<usize>,
    pub exhaustive_5x5: bool,
    pub oracle_runtime_case: bool,
    pub oracle_representative_case: bool,
    pub oracle_runtime_target_generation: Option<u64>,
    pub progress: bool,
    pub diagnostic: bool,
}

fn arguments() -> Result<Vec<String>, CliAction> {
    env::args_os()
        .skip(1)
        .map(|arg| {
            arg.into_string()
                .map_err(|_| CliAction::Error("arguments must be UTF-8".into()))
        })
        .collect()
}

pub fn parse_args() -> Result<Config, CliAction> {
    parse_from(arguments()?)
}

pub fn parse_benchmark_args() -> Result<BenchmarkCliConfig, CliAction> {
    parse_benchmark_from(arguments()?)
}

fn parse_from<I>(args: I) -> Result<Config, CliAction>
where
    I: IntoIterator<Item = String>,
{
    let mut config = Config::default();
    let mut args = args.into_iter();
    let (mut qft_source, mut qft_input, mut devkit) = (None, None, None);
    let mut source_flag: Option<&'static str> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pattern" => {
                if source_flag.is_some() {
                    return Err(CliAction::Error("choose only one Life source".to_string()));
                }
                source_flag = Some("--pattern");
                config.pattern = next_string(&mut args, "--pattern")?;
            }
            "--bf-qft" => {
                if source_flag.is_some() {
                    return Err(CliAction::Error("choose only one Life source".into()));
                }
                source_flag = Some("--bf-qft");
                qft_source = Some(next_string(&mut args, "--bf-qft")?);
            }
            "--qft-input" if qft_input.is_none() => {
                qft_input = Some(next_parsed::<u8, _>(&mut args, "--qft-input")?)
            }
            "--qft-devkit" if devkit.is_none() => {
                devkit = Some(next_string(&mut args, "--qft-devkit")?)
            }
            "--hashlife-memory-mib" => {
                let mib: u64 = next_parsed(&mut args, "--hashlife-memory-mib")?;
                let bytes = mib.checked_mul(1024 * 1024)
                    .filter(|&n| n != 0 && usize::try_from(n).is_ok())
                    .ok_or_else(|| CliAction::Error("--hashlife-memory-mib requires a positive MiB count that fits in addressable bytes".into()))?;
                let hard_memory_bytes = u128::from(bytes);
                let defaults = HashLifeLimits::default();
                config.hashlife_limits = HashLifeLimits {
                    hard_memory_bytes,
                    soft_memory_bytes: hard_memory_bytes * defaults.soft_memory_bytes
                        / defaults.hard_memory_bytes,
                };
            }
            "--steps" => {
                config.steps = next_parsed(&mut args, "--steps")?;
                config.steps_explicit = true;
            }
            "--max-generations" => {
                config.max_generations = Some(next_parsed(&mut args, "--max-generations")?)
            }
            "--target-generation" => {
                config.target_generation = Some(next_parsed(&mut args, "--target-generation")?)
            }
            "--step-generations" => {
                config.step_generations = next_parsed(&mut args, "--step-generations")?
            }
            "--delay-ms" => config.delay_ms = next_parsed(&mut args, "--delay-ms")?,
            "--width" => config.width = next_parsed(&mut args, "--width")?,
            "--height" => config.height = next_parsed(&mut args, "--height")?,
            "--seed" => config.seed = next_parsed(&mut args, "--seed")?,
            "--classify" => config.classify_only = true,
            "--tui" => {
                if config.run_mode == RunMode::Headless {
                    return Err(CliAction::Error(
                        "--tui and --headless are mutually exclusive".to_string(),
                    ));
                }
                config.run_mode = RunMode::Tui;
            }
            "--headless" => {
                if config.run_mode == RunMode::Tui {
                    return Err(CliAction::Error(
                        "--tui and --headless are mutually exclusive".to_string(),
                    ));
                }
                config.run_mode = RunMode::Headless;
            }
            "--load" => {
                if source_flag.is_some() {
                    return Err(CliAction::Error("choose only one Life source".to_string()));
                }
                source_flag = Some("--load");
                config.load = Some(next_string(&mut args, "--load")?);
            }
            "--export-life106" => {
                config.export_life106 = Some(next_string(&mut args, "--export-life106")?)
            }
            "--export-plaintext" => {
                config.export_plaintext = Some(next_string(&mut args, "--export-plaintext")?)
            }
            "--export-macrocell" => {
                config.export_macrocell = Some(next_string(&mut args, "--export-macrocell")?)
            }
            "--export-snapshot" => {
                return Err(CliAction::Error(
                    "text snapshot export was removed; use --export-binary <file>".into(),
                ));
            }
            "--export-binary" => {
                config.export_binary = Some(next_string(&mut args, "--export-binary")?)
            }
            "--export-rle" => config.export_rle = Some(next_string(&mut args, "--export-rle")?),
            "--bf" => {
                return Err(CliAction::Error("--bf was retired; use --bf-qft with --qft-input and --qft-devkit, or load an existing Life board with --load".into()));
            }
            "--help" | "-h" => return Err(CliAction::Help),
            _ => return Err(CliAction::Error(format!("unknown argument: {arg}"))),
        }
    }

    config.qft = match (qft_source, qft_input, devkit) {
        (None, None, None) => None,
        (Some(program), Some(input), Some(dir)) if !dir.is_empty() => Some(QftRequest {
            program,
            input,
            devkit: dir.into(),
        }),
        _ => {
            return Err(CliAction::Error(
                "supply --bf-qft, --qft-input (0..255) and --qft-devkit together".into(),
            ));
        }
    };
    validate(config)
}

fn parse_benchmark_from<I>(args: I) -> Result<BenchmarkCliConfig, CliAction>
where
    I: IntoIterator<Item = String>,
{
    let mut config = BenchmarkCliConfig {
        format: BenchmarkFormat::Text,
        families: Vec::new(),
        predictor_max_generations: None,
        oracle_max_generations: None,
        randomized: false,
        seed: None,
        cases_per_family: None,
        exhaustive_5x5: false,
        oracle_runtime_case: false,
        oracle_representative_case: false,
        oracle_runtime_target_generation: None,
        progress: false,
        diagnostic: false,
    };
    let mut args = args.into_iter();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => config.format = BenchmarkFormat::Json,
            "--text" => config.format = BenchmarkFormat::Text,
            "--families" => {
                let value = next_string(&mut args, "--families")?;
                config.families.extend(
                    value
                        .split(',')
                        .map(str::trim)
                        .filter(|token| !token.is_empty())
                        .map(str::to_owned),
                );
            }
            "--predictor-max-generations" => {
                config.predictor_max_generations =
                    Some(next_parsed(&mut args, "--predictor-max-generations")?)
            }
            "--oracle-max-generations" => {
                config.oracle_max_generations =
                    Some(next_parsed(&mut args, "--oracle-max-generations")?)
            }
            "--randomized" => config.randomized = true,
            "--seed" => config.seed = Some(next_parsed(&mut args, "--seed")?),
            "--cases-per-family" => {
                config.cases_per_family = Some(next_parsed(&mut args, "--cases-per-family")?)
            }
            "--exhaustive-5x5" => config.exhaustive_5x5 = true,
            "--oracle-max-jump" => config.oracle_runtime_case = true,
            "--oracle-representative-case" => config.oracle_representative_case = true,
            "--oracle-runtime-target-generation" => {
                config.oracle_runtime_target_generation = Some(next_parsed(
                    &mut args,
                    "--oracle-runtime-target-generation",
                )?)
            }
            "--progress" => config.progress = true,
            "--diagnostic" => config.diagnostic = true,
            "--help" | "-h" => return Err(CliAction::Help),
            _ => return Err(CliAction::Error(format!("unknown argument: {arg}"))),
        }
    }

    validate_benchmark(config)
}

fn validate(config: Config) -> Result<Config, CliAction> {
    if config.qft.is_some()
        && (config.run_mode != RunMode::Headless
            || config.export_binary.is_none()
            || config.steps_explicit
            || config.step_generations != 1
            || config.max_generations.is_some())
    {
        return Err(CliAction::Error("--bf-qft requires --headless --export-binary <board.hldb> and accepts --target-generation for advancement".into()));
    }
    if usize::from(config.export_rle.is_some())
        + usize::from(config.export_binary.is_some())
        + usize::from(config.export_macrocell.is_some())
        + usize::from(config.export_life106.is_some())
        + usize::from(config.export_plaintext.is_some())
        > 1
    {
        return Err(CliAction::Error("choose one export format".into()));
    }
    if (config.export_rle.is_some()
        || config.export_binary.is_some()
        || config.export_macrocell.is_some()
        || config.export_life106.is_some()
        || config.export_plaintext.is_some())
        && (config.run_mode == RunMode::Tui || config.classify_only)
    {
        return Err(CliAction::Error(
            "exports cannot be combined with --tui or --classify".into(),
        ));
    }
    if config.classify_only && config.run_mode == RunMode::Tui {
        return Err(CliAction::Error(
            "--classify and --tui are mutually exclusive; use c inside the TUI".to_string(),
        ));
    }
    if i64::try_from(config.width).is_err() || i64::try_from(config.height).is_err() {
        return Err(CliAction::Error(
            "viewport dimensions exceed the Life coordinate range".into(),
        ));
    }
    if config.width == 0 {
        return Err(CliAction::Error(
            "--width must be greater than zero".to_string(),
        ));
    }
    if config.height == 0 {
        return Err(CliAction::Error(
            "--height must be greater than zero".to_string(),
        ));
    }
    if config.steps == 0 {
        return Err(CliAction::Error(
            "--steps must be greater than zero".to_string(),
        ));
    }
    if config.step_generations == 0 {
        return Err(CliAction::Error(
            "--step-generations must be greater than zero".to_string(),
        ));
    }
    if config.pattern.trim().is_empty() {
        return Err(CliAction::Error("--pattern must not be empty".to_string()));
    }
    let explicit_sources = usize::from(config.load.is_some()) + usize::from(config.qft.is_some());
    if explicit_sources == 0
        && config.pattern != "random"
        && pattern_by_name(&config.pattern).is_none()
    {
        let path = std::path::Path::new(&config.pattern);
        if path.exists() || path.components().count() > 1 || path.extension().is_some() {
            return Err(CliAction::Error(format!(
                "--pattern accepts named seeds; use --load {:?} to open a file",
                config.pattern
            )));
        }
        return Err(CliAction::Error(format!(
            "unknown pattern: {}",
            config.pattern
        )));
    }

    Ok(config)
}

fn validate_benchmark(config: BenchmarkCliConfig) -> Result<BenchmarkCliConfig, CliAction> {
    let special_modes = usize::from(config.exhaustive_5x5)
        + usize::from(config.oracle_runtime_case)
        + usize::from(config.oracle_representative_case);
    if special_modes > 1 {
        return Err(CliAction::Error(
            "--exhaustive-5x5, --oracle-max-jump, and --oracle-representative-case are mutually exclusive".to_string(),
        ));
    }
    if config.cases_per_family == Some(0) {
        return Err(CliAction::Error(
            "--cases-per-family must be greater than zero".to_string(),
        ));
    }

    Ok(config)
}

fn next_string<I>(args: &mut I, flag: &str) -> Result<String, CliAction>
where
    I: Iterator<Item = String>,
{
    args.next()
        .ok_or_else(|| CliAction::Error(format!("missing value for {flag}")))
}

fn next_parsed<T, I>(args: &mut I, flag: &str) -> Result<T, CliAction>
where
    T: std::str::FromStr,
    I: Iterator<Item = String>,
{
    let value = next_string(args, flag)?;
    value
        .parse()
        .map_err(|_| CliAction::Error(format!("invalid value for {flag}: {value}")))
}

pub fn print_help() -> std::io::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    writeln!(out, "ASimpleLife")?;
    writeln!(out, "  --pattern <name>   {APP_PATTERN_HELP}")?;
    writeln!(out, "  --steps <n>        number of displayed frames")?;
    writeln!(out, "  --tui              force the interactive TUI")?;
    writeln!(
        out,
        "  --bf-qft <program> --qft-input <byte> --qft-devkit <dir>"
    )?;
    writeln!(
        out,
        "                     build a physical CPU with --headless --export-binary"
    )?;
    let memory_mib = HashLifeLimits::default().hard_memory_bytes / (1024 * 1024);
    writeln!(
        out,
        "  --hashlife-memory-mib <n>  HashLife allocation budget in MiB (default {memory_mib})"
    )?;
    writeln!(
        out,
        "  --headless         force finite noninteractive rendering"
    )?;
    writeln!(
        out,
        "  --load <file>      load RLE, XRLE, Golly Macrocell, Life 1.06, plaintext or a native file"
    )?;
    writeln!(
        out,
        "  --export-macrocell <file>  export the prepared state as Golly Macrocell"
    )?;
    writeln!(
        out,
        "  --export-life106 <file>    export generation zero in Life 1.06 format"
    )?;
    writeln!(
        out,
        "  --export-plaintext <file>  export generation zero in plaintext format"
    )?;
    writeln!(
        out,
        "  --export-binary <file>  export the prepared state as a binary DAG and exit"
    )?;
    writeln!(
        out,
        "  --export-rle <file>  export the prepared state as XRLE and exit"
    )?;
    writeln!(
        out,
        "  --max-generations <n>  classifier generation horizon"
    )?;
    writeln!(
        out,
        "  --target-generation <n>  start rendering/classifying at generation n"
    )?;
    writeln!(
        out,
        "  --step-generations <n>  generations to advance per rendered frame"
    )?;
    writeln!(out, "  --delay-ms <n>     frame delay in milliseconds")?;
    writeln!(out, "  --width <n>        terminal character width")?;
    writeln!(out, "  --height <n>       terminal character height")?;
    writeln!(out, "  --seed <n>         RNG seed for random soups")?;
    writeln!(out, "  --classify         print classification and exit")?;
    out.flush()
}

pub fn print_benchmark_help() {
    println!(
        "usage: cargo run --release --bin classify_bench -- [--text|--json] [--families iid,structured] [--predictor-max-generations <n>] [--oracle-max-generations <n>] [--randomized] [--seed <n>] [--cases-per-family <n>] [--exhaustive-5x5] [--oracle-max-jump] [--oracle-representative-case] [--oracle-runtime-target-generation <n>] [--progress] [--diagnostic]"
    );
    println!("families: {BENCHMARK_FAMILY_HELP}");
    println!("modes:");
    println!("  default             run the main accuracy report");
    println!("  --exhaustive-5x5    run only the exhaustive 5x5 sweep");
    println!("  --oracle-max-jump   run only the deep oracle runtime case");
    println!(
        "  --oracle-representative-case  run only the representative delayed-interaction runtime case"
    );
    println!("  --randomized        use a time-seeded unified benchmark suite");
    println!("  --diagnostic        report mismatches without a failing exit status");
}

#[cfg(test)]
mod tests {
    use super::{
        APP_PATTERN_HELP, BENCHMARK_FAMILY_HELP, BenchmarkCliConfig, CliAction, Config,
        parse_benchmark_from, parse_from,
    };
    use crate::benchmark::BenchmarkFormat;
    use crate::{RequiredErrorExt, RequiredExt};

    #[test]
    fn parses_valid_args() {
        let config = parse_from(vec![
            "--pattern".to_string(),
            "gosper_glider_gun".to_string(),
            "--steps".to_string(),
            "10".to_string(),
            "--target-generation".to_string(),
            "64".to_string(),
            "--width".to_string(),
            "100".to_string(),
            "--height".to_string(),
            "20".to_string(),
            "--classify".to_string(),
        ])
        .or_invariant("required value");

        assert_eq!(config.pattern, "gosper_glider_gun");
        assert_eq!(config.steps, 10);
        assert!(config.steps_explicit);
        assert_eq!(config.max_generations, None);
        assert_eq!(config.target_generation, Some(64));
        assert_eq!(config.step_generations, 1);
        assert_eq!(config.width, 100);
        assert_eq!(config.height, 20);
        assert!(config.classify_only);
    }

    #[test]
    fn parses_trillion_target_generation() {
        let config = parse_from(vec![
            "--pattern".to_string(),
            "block".to_string(),
            "--target-generation".to_string(),
            "1000000000000".to_string(),
        ])
        .or_invariant("required value");

        assert_eq!(config.target_generation, Some(1_000_000_000_000));
    }

    #[test]
    fn parses_target_generation_and_step_generations() {
        let config = parse_from(vec![
            "--target-generation".to_string(),
            "4096".to_string(),
            "--step-generations".to_string(),
            "5".to_string(),
        ])
        .or_invariant("required value");

        assert_eq!(config.target_generation, Some(4_096));
        assert_eq!(config.step_generations, 5);
    }

    #[test]
    fn parses_max_generations_for_app() {
        let config = parse_from(vec!["--max-generations".to_string(), "2048".to_string()])
            .or_invariant("required value");

        assert_eq!(config.max_generations, Some(2_048));
    }

    #[test]
    fn rejects_unknown_argument() {
        let error = parse_from(vec!["--bogus".to_string()]).error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown argument: --bogus".to_string())
        );
    }

    #[test]
    fn rejects_zero_dimensions() {
        let error = parse_from(vec!["--height".to_string(), "0".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("--height must be greater than zero".to_string())
        );
    }

    #[test]
    fn rejects_zero_step_generations() {
        let error = parse_from(vec!["--step-generations".to_string(), "0".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("--step-generations must be greater than zero".to_string())
        );
    }

    #[test]
    fn rejects_legacy_fast_forward_argument() {
        let error = parse_from(vec!["--fast-forward".to_string(), "64".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown argument: --fast-forward".to_string())
        );
    }

    #[test]
    fn rejects_unknown_pattern() {
        let error = parse_from(vec!["--pattern".to_string(), "not_a_pattern".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown pattern: not_a_pattern".to_string())
        );
    }

    #[test]
    fn defaults_remain_stable() {
        let config = Config::default();
        assert_eq!(config.width, 80);
        assert_eq!(config.height, 24);
        assert!(!config.steps_explicit);
        assert_eq!(config.run_mode, super::RunMode::Auto);
    }

    #[test]
    fn tui_and_headless_are_mutually_exclusive() {
        let error = parse_from(vec!["--tui".to_string(), "--headless".to_string()])
            .error_or_invariant("expected run-mode conflict");
        assert_eq!(
            error,
            CliAction::Error("--tui and --headless are mutually exclusive".to_string())
        );
    }

    #[test]
    fn classify_and_tui_are_mutually_exclusive() {
        let error = parse_from(vec!["--tui".to_string(), "--classify".to_string()])
            .error_or_invariant("expected classification mode conflict");
        assert_eq!(
            error,
            CliAction::Error(
                "--classify and --tui are mutually exclusive; use c inside the TUI".to_string()
            )
        );
    }

    #[test]
    fn retired_bf_flag_has_migration_guidance() {
        let error = parse_from(vec!["--bf".into(), "+.".into()])
            .error_or_invariant("retired source must refuse");
        assert!(
            matches!(error, CliAction::Error(message) if message.contains("--bf-qft") && message.contains("--load"))
        );
    }

    #[test]
    fn parses_valid_benchmark_args() {
        let config = parse_benchmark_from(vec![
            "--json".to_string(),
            "--families".to_string(),
            "iid,structured".to_string(),
            "--randomized".to_string(),
            "--seed".to_string(),
            "1234".to_string(),
            "--cases-per-family".to_string(),
            "7".to_string(),
            "--exhaustive-5x5".to_string(),
        ])
        .or_invariant("required value");

        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Json,
                families: vec!["iid".to_string(), "structured".to_string()],
                predictor_max_generations: None,
                oracle_max_generations: None,
                randomized: true,
                seed: Some(1234),
                cases_per_family: Some(7),
                exhaustive_5x5: true,
                oracle_runtime_case: false,
                oracle_representative_case: false,
                oracle_runtime_target_generation: None,
                progress: false,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn parses_oracle_max_jump_flag() {
        let config = parse_benchmark_from(vec!["--oracle-max-jump".to_string()])
            .or_invariant("required value");
        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Text,
                families: Vec::new(),
                predictor_max_generations: None,
                oracle_max_generations: None,
                randomized: false,
                seed: None,
                cases_per_family: None,
                exhaustive_5x5: false,
                oracle_runtime_case: true,
                oracle_representative_case: false,
                oracle_runtime_target_generation: None,
                progress: false,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn parses_oracle_runtime_target_generation() {
        let config = parse_benchmark_from(vec![
            "--oracle-runtime-target-generation".to_string(),
            "123456".to_string(),
        ])
        .or_invariant("required value");
        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Text,
                families: Vec::new(),
                predictor_max_generations: None,
                oracle_max_generations: None,
                randomized: false,
                seed: None,
                cases_per_family: None,
                exhaustive_5x5: false,
                oracle_runtime_case: false,
                oracle_representative_case: false,
                oracle_runtime_target_generation: Some(123_456),
                progress: false,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn parses_progress_flag() {
        let config =
            parse_benchmark_from(vec!["--progress".to_string()]).or_invariant("required value");
        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Text,
                families: Vec::new(),
                predictor_max_generations: None,
                oracle_max_generations: None,
                randomized: false,
                seed: None,
                cases_per_family: None,
                exhaustive_5x5: false,
                oracle_runtime_case: false,
                oracle_representative_case: false,
                oracle_runtime_target_generation: None,
                progress: true,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn parses_diagnostic_benchmark_flag() {
        let config =
            parse_benchmark_from(vec!["--diagnostic".to_string()]).or_invariant("required value");
        assert!(config.diagnostic);
    }

    #[test]
    fn parses_benchmark_generation_limits() {
        let config = parse_benchmark_from(vec![
            "--predictor-max-generations".to_string(),
            "1024".to_string(),
            "--oracle-max-generations".to_string(),
            "65536".to_string(),
        ])
        .or_invariant("required value");
        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Text,
                families: Vec::new(),
                predictor_max_generations: Some(1_024),
                oracle_max_generations: Some(65_536),
                randomized: false,
                seed: None,
                cases_per_family: None,
                exhaustive_5x5: false,
                oracle_runtime_case: false,
                oracle_representative_case: false,
                oracle_runtime_target_generation: None,
                progress: false,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn benchmark_rejects_legacy_predictor_generation_alias() {
        let error = parse_benchmark_from(vec!["--max-generations".to_string(), "2048".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown argument: --max-generations".to_string())
        );
    }

    #[test]
    fn benchmark_rejects_legacy_oracle_runtime_target_alias() {
        let error = parse_benchmark_from(vec![
            "--oracle-max-generation".to_string(),
            "8192".to_string(),
        ])
        .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown argument: --oracle-max-generation".to_string())
        );
    }

    #[test]
    fn benchmark_help_is_reported() {
        let error =
            parse_benchmark_from(vec!["--help".to_string()]).error_or_invariant("expected error");
        assert_eq!(error, CliAction::Help);
    }

    #[test]
    fn benchmark_rejects_unknown_argument() {
        let error =
            parse_benchmark_from(vec!["--bogus".to_string()]).error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("unknown argument: --bogus".to_string())
        );
    }

    #[test]
    fn benchmark_rejects_missing_families_value() {
        let error = parse_benchmark_from(vec!["--families".to_string()])
            .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("missing value for --families".to_string())
        );
    }

    #[test]
    fn benchmark_keeps_canonical_family_tokens_only() {
        let config = parse_benchmark_from(vec![
            "--families".to_string(),
            "iid,smallbox_5x5".to_string(),
        ])
        .or_invariant("required value");
        assert_eq!(
            config.families,
            vec!["iid".to_string(), "smallbox_5x5".to_string()]
        );
    }

    #[test]
    fn benchmark_rejects_combining_special_modes() {
        let error = parse_benchmark_from(vec![
            "--exhaustive-5x5".to_string(),
            "--oracle-max-jump".to_string(),
        ])
        .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error(
                "--exhaustive-5x5, --oracle-max-jump, and --oracle-representative-case are mutually exclusive".to_string()
            )
        );
    }

    #[test]
    fn parses_oracle_representative_case_flag() {
        let config = parse_benchmark_from(vec!["--oracle-representative-case".to_string()])
            .or_invariant("required value");
        assert_eq!(
            config,
            BenchmarkCliConfig {
                format: BenchmarkFormat::Text,
                families: Vec::new(),
                predictor_max_generations: None,
                oracle_max_generations: None,
                randomized: false,
                seed: None,
                cases_per_family: None,
                exhaustive_5x5: false,
                oracle_runtime_case: false,
                oracle_representative_case: true,
                oracle_runtime_target_generation: None,
                progress: false,
                diagnostic: false,
            }
        );
    }

    #[test]
    fn benchmark_rejects_zero_cases_per_family() {
        let error = parse_benchmark_from(vec![
            "--randomized".to_string(),
            "--cases-per-family".to_string(),
            "0".to_string(),
        ])
        .error_or_invariant("expected error");
        assert_eq!(
            error,
            CliAction::Error("--cases-per-family must be greater than zero".to_string())
        );
    }

    #[test]
    fn app_help_lists_canonical_patterns() {
        assert!(APP_PATTERN_HELP.contains("pulsar"));
        assert!(APP_PATTERN_HELP.contains("gosper_glider_gun"));
        assert!(APP_PATTERN_HELP.contains("random"));
    }

    #[test]
    fn benchmark_help_lists_canonical_families() {
        assert!(BENCHMARK_FAMILY_HELP.contains("smallbox"));
        assert!(BENCHMARK_FAMILY_HELP.contains("smallbox_5x5"));
        assert!(BENCHMARK_FAMILY_HELP.contains("clustered"));
        assert!(BENCHMARK_FAMILY_HELP.contains("emitter"));
    }
}
