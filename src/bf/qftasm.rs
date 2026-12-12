//! Experimental QFTASM lowering. This is a machine-code artifact, not a Life board.
use super::ir::BfIr;
use crate::RequiredExt;

/// RAM contract: 0 PC, 1 tape address, 2 scratch, 3 input byte, 4 output byte,
/// 5 READY, 32..96 circular tape. All RAM except input must initially be zero.
/// One input and one output are supported; the output is committed before READY.
pub fn emit_qftasm(program: &[BfIr]) -> Result<String, String> {
    let mut code = Vec::<String>::new();
    let mut inputs = 0;
    let mut outputs = 0;
    fn emit(code: &mut Vec<String>, op: String) -> Result<usize, String> {
        if code.len() >= 4094 {
            return Err("QFTASM program exceeds 12-bit ROM".into());
        }
        let i = code.len();
        code.push(op);
        code.push("MNZ 0 0 0".into());
        Ok(i)
    }
    enum Frame<'a> {
        Sequence {
            nodes: &'a [BfIr],
            next: usize,
            in_loop: bool,
        },
        Close {
            top: usize,
            branch: usize,
            exit: usize,
            body_start: usize,
        },
    }
    emit(&mut code, "MNZ 128 32 1".into())?;
    let mut stack = vec![Frame::Sequence {
        nodes: program,
        next: 0,
        in_loop: false,
    }];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Close {
                top,
                branch,
                exit,
                body_start,
            } => {
                emit(&mut code, format!("MNZ 128 {} 0", top - 1))?;
                let end = code.len();
                code[branch] = format!("MNZ B1 {} 0", body_start - 1);
                code[exit] = format!("MNZ 128 {} 0", end - 1);
            }
            Frame::Sequence {
                nodes,
                next,
                in_loop,
            } => {
                let Some(node) = nodes.get(next) else {
                    continue;
                };
                stack.push(Frame::Sequence {
                    nodes,
                    next: next + 1,
                    in_loop,
                });
                match node {
                    BfIr::MovePtr(n) => {
                        let delta =
                            u16::try_from(n.rem_euclid(64)).or_invariant("bounded tape offset");
                        emit(&mut code, "SUB A1 32 1".into())?;
                        emit(&mut code, format!("ADD A1 {delta} 1"))?;
                        emit(&mut code, "ANT A1 65472 1".into())?;
                        emit(&mut code, "ADD A1 32 1".into())?;
                    }
                    BfIr::Add(n) => {
                        emit(&mut code, format!("ADD B1 {} A1", n.rem_euclid(256)))?;
                        emit(&mut code, "ANT B1 65280 A1".into())?;
                    }
                    BfIr::Input => {
                        if in_loop {
                            return Err("QFTASM I/O inside loops is unsupported".into());
                        }
                        inputs += 1;
                        emit(&mut code, "MNZ 128 A3 A1".into())?;
                    }
                    BfIr::Output => {
                        if in_loop {
                            return Err("QFTASM I/O inside loops is unsupported".into());
                        }
                        outputs += 1;
                        emit(&mut code, "MNZ 128 B1 4".into())?;
                    }
                    BfIr::Loop(body) => {
                        let top = code.len();
                        let branch = emit(&mut code, "MNZ B1 0 0".into())?;
                        let exit = emit(&mut code, "MNZ 128 0 0".into())?;
                        let body_start = code.len();
                        stack.push(Frame::Close {
                            top,
                            branch,
                            exit,
                            body_start,
                        });
                        stack.push(Frame::Sequence {
                            nodes: body,
                            next: 0,
                            in_loop: true,
                        });
                    }
                    _ => return Err("QFTASM lowering requires primitive parsed BF IR".into()),
                }
            }
        }
    }
    if inputs != 1 || outputs != 1 {
        return Err("QFTASM sector requires exactly one input and one output instruction".into());
    }
    emit(&mut code, "MNZ 128 1 5".into())?;
    emit(&mut code, "MNZ 128 65534 0".into())?;
    let unique: std::collections::HashSet<_> = code.iter().collect();
    if unique.len() > 1024 {
        return Err("QFTASM program exceeds 10-bit instruction table".into());
    }
    Ok(code
        .iter()
        .enumerate()
        .map(|(i, op)| format!("{i}. {op}\n"))
        .collect())
}
