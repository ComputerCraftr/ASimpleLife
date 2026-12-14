use a_simple_life::app::initial_grid;
use a_simple_life::bf::{BfIr, CellSign, CodegenOpts, IoMode, emit_c, emit_c_super};
use a_simple_life::cli::Config;
use a_simple_life::tui::prepare_config_source;
use std::process::Command;

fn opts() -> CodegenOpts {
    CodegenOpts {
        io_mode: IoMode::Char,
        cell_bits: 8,
        input_bits: None,
        output_bits: None,
        cell_sign: CellSign::Unsigned,
    }
}

#[test]
fn public_emitters_return_errors_for_invalid_options_and_ir() -> Result<(), String> {
    let invalid = [BfIr::MulAdd {
        lhs: 1,
        rhs: 1,
        dst: 2,
        preserve_lhs: true,
        preserve_rhs: false,
        set_dst: true,
    }];
    for emit in [emit_c, emit_c_super] {
        assert!(emit(&[BfIr::Add(1)], opts())?.contains("main("));
        assert!(emit(&invalid, opts()).is_err());
        assert!(
            emit(
                &[BfIr::Add(1)],
                CodegenOpts {
                    cell_bits: 64,
                    ..opts()
                }
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn public_source_preparation_rejects_invalid_config() -> Result<(), String> {
    assert!(initial_grid(&Config::default())?.population() > 0);
    let config = Config {
        pattern: "not_a_seed".into(),
        ..Config::default()
    };
    assert!(initial_grid(&config).is_err());
    assert!(prepare_config_source(&config).is_err());
    #[cfg(target_pointer_width = "64")]
    {
        let config = Config {
            pattern: "random".into(),
            width: usize::MAX,
            ..Config::default()
        };
        assert!(initial_grid(&config).is_err());
        assert!(prepare_config_source(&config).is_err());
    }
    Ok(())
}

#[test]
fn public_cli_rejects_bad_seed_and_invalid_backend_options()
-> Result<(), Box<dyn std::error::Error>> {
    let output = Command::new(env!("CARGO_BIN_EXE_a_simple_life"))
        .args(["--headless", "--pattern", "not_a_seed", "--steps", "1"])
        .output()?;
    assert!(output.status.code().is_some_and(|code| code != 0));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown pattern"));
    for mode in ["--emit-c", "--emit-c-super"] {
        let output = Command::new(env!("CARGO_BIN_EXE_bf_life"))
            .args([mode, "--cell-bits", "64", "--", "+."])
            .output()?;
        assert!(output.status.code().is_some_and(|code| code != 0));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported --cell-bits"));
    }
    Ok(())
}
