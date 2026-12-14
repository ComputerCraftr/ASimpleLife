//! Read the aligned, two-state QFT-devkit metapixel board directly from the DAG.
//! This probes a known layout. It cannot authenticate an arbitrary circuit.
use crate::hashlife::HashLifeSession;
use crate::persistence::{PersistenceFormat, read_format_header};
use std::io::{BufReader, Cursor, Read};
const PERIOD: u64 = 35_328;
const PITCH: i64 = 2048;
const X: i64 = -(1 << 22) + (337 + 376) * PITCH + 530;
const Y: i64 = -(1 << 22) + (239 + 536) * PITCH + 105;

fn decode(generation: u64, cell: impl Fn(i64, i64) -> Option<bool>) -> Result<String, String> {
    if !generation.is_multiple_of(PERIOD) {
        return Err("read QFT RAM only at multiples of 35328 Conway generations".into());
    }
    let word = |address: i64| -> Result<u16, String> {
        let y = Y + address * 16 * PITCH;
        let mut value = 0u16;
        for i in 0..16 {
            let x = X + i * 16 * PITCH;
            let a = cell(x, y).ok_or("missing QFT source")?;
            if cell(x + PITCH, y) != Some(a) {
                return Err(format!(
                    "inconsistent QFT marker pair at address {address}, bit {i}"
                ));
            }
            value = (value << 1) | u16::from(!a);
        }
        Ok(value)
    };
    let (pc, input, output, ready) = (word(0)?, word(3)?, word(4)?, word(5)?);
    if input > 255 || output > 255 || ready > 1 || (pc == u16::MAX && ready != 1) {
        return Err("invalid byte, READY or halt marker for the bounded QFT board".into());
    }
    Ok(format!(
        "generation={generation} cycles={} pc={pc} input={input} output={output} ready={ready} halted={}",
        generation / PERIOD,
        pc == u16::MAX
    ))
}

pub(super) fn read(path: &str) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut session = HashLifeSession::new();
    let mut reader = BufReader::new(file);
    let (format, header) = read_format_header(&mut reader).map_err(|err| err.to_string())?;
    let stream = Cursor::new(header).chain(reader);
    match format {
        PersistenceFormat::Macrocell => session.load_macrocell_reader(stream),
        PersistenceFormat::HashLifeBinary => session.load_binary_snapshot_reader(stream),
        _ => return Err("QFT RAM readback requires a Macrocell or native binary board".into()),
    }
    .map_err(|e| format!("cannot open QFT snapshot: {e:?}"))?;
    decode(session.generation(), |x, y| session.sample_cell(x, y))
}

#[cfg(test)]
mod tests {
    use super::{PERIOD, PITCH, X, Y, decode};
    #[test]
    fn paired_markers_are_msb_first_and_phase_specific() {
        let cell = |x: i64, y: i64| {
            let word: u16 = match (y - Y) / (16 * PITCH) {
                0 => 65535,
                3 => 254,
                4 => 2,
                5 => 1,
                _ => return None,
            };
            Some(word & (1 << (15 - (x - X) / (16 * PITCH))) == 0)
        };
        assert_eq!(
            decode(PERIOD, cell).as_deref(),
            Ok("generation=35328 cycles=1 pc=65535 input=254 output=2 ready=1 halted=true")
        );
        assert!(decode(PERIOD - 1, cell).is_err());
        assert!(
            decode(PERIOD, |x, y| if x == X && y == Y {
                Some(true)
            } else {
                cell(x, y)
            })
            .is_err()
        );
        assert!(decode(PERIOD, |_, _| Some(false)).is_err());
    }
}
