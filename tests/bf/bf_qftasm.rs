use a_simple_life::RequiredExt;
use a_simple_life::bf::{BfIr, Parser, emit_qftasm};

// Independent instruction-level model of QFT's one-instruction write delay.
fn run(rom: &str, input: u8) -> ([u16; 128], usize) {
    let lines: Vec<_> = rom.lines().collect();
    let mut ram = [0u16; 128];
    ram[3] = u16::from(input);
    let mut pc = 0usize;
    let mut pending: Option<(usize, u16)> = None;
    for steps in 0..100_000 {
        if pc >= lines.len() {
            ram[0] = u16::try_from(pc).or_invariant("halt PC");
            return (ram, steps);
        }
        let words: Vec<_> = lines[pc].split_whitespace().collect();
        if let Some((dst, value)) = pending.take() {
            if dst == 0 {
                pc = usize::from(value);
            } else {
                ram[dst] = value;
            }
        }
        let operand = |s: &str| -> u16 {
            let (depth, raw) = if let Some(n) = s.strip_prefix('A') {
                (1, n)
            } else if let Some(n) = s.strip_prefix('B') {
                (2, n)
            } else {
                (0, s)
            };
            let mut v: u16 = raw.parse().or_invariant("QFTASM test value");
            for _ in 0..depth {
                v = ram[usize::from(v)];
            }
            v
        };
        let a = operand(words[2]);
        let b = operand(words[3]);
        let dst = usize::from(operand(words[4]));
        let value = match words[1] {
            "MNZ" if a == 0 => None,
            "MNZ" => Some(b),
            "ADD" => Some(a.wrapping_add(b)),
            "SUB" => Some(a.wrapping_sub(b)),
            "ANT" => Some(a & !b),
            other => a_simple_life::invariant_failure!("unexpected instruction {other}"),
        };
        pending = value.map(|v| (dst, v));
        pc += 1;
    }
    a_simple_life::invariant_failure!("instruction budget exceeded");
}

#[test]
fn loop_and_wrapping_match_independent_reference() {
    let ir = Parser::new(",>++++[<+>-]<.")
        .parse()
        .or_invariant("QFTASM test value");
    let rom = emit_qftasm(&ir).or_invariant("QFTASM test value");
    for input in 0..=255u8 {
        let (ram, _) = run(&rom, input);
        assert_eq!(ram[4], u16::from(input.wrapping_add(4)));
        assert_eq!(ram[5], 1);
        assert_eq!(ram[0], 65535);
    }
    let ir = Parser::new(",<-. ")
        .parse()
        .or_invariant("QFTASM test value");
    let (ram, _) = run(&emit_qftasm(&ir).or_invariant("QFTASM test value"), 7);
    assert_eq!(ram[4], 255);
}

#[test]
fn unsupported_io_and_ir_fail_closed() {
    for src in [",[.]", ",,.", ".", ",[,.]."] {
        assert!(
            emit_qftasm(&Parser::new(src).parse().or_invariant("QFTASM test value")).is_err(),
            "{src}"
        );
    }
}

#[test]
fn rom_limit_is_enforced_during_emission() {
    let program = vec![BfIr::Add(1); 2_000];
    assert!(emit_qftasm(&program).is_err());
}

#[test]
fn nested_loop_targets_respect_the_delay_slot() {
    // Increment the third byte twice per outer
    // iteration. Input zero skips both levels, and the result wraps at 128.
    let ir = Parser::new(",[>++[>+<-]<-]>>.")
        .parse()
        .or_invariant("nested BF program");
    let rom = emit_qftasm(&ir).or_invariant("nested QFTASM");
    for byte in 0..=u8::MAX {
        let (ram, steps) = run(&rom, byte);
        // Inner body takes 12 pairs, twice, plus 6 control pairs.
        // Each outer body takes 4+4+30+6 pairs plus two branches.
        // The fixed pairs include the zero exit and READY/HALT.
        assert_eq!(steps, 2 * (15 + 46 * usize::from(byte)));
        assert_eq!(&ram[32..35], &[0, 0, u16::from(byte.wrapping_mul(2))]);
        assert_eq!((ram[0], ram[4], ram[5]), (65535, ram[34], 1));
    }
}
