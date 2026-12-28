//! Narrow AST import of the paired QFT readout under a stable supplied reader.
use syn::{Item, Stmt, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    for (name, expected) in [
        ("PERIOD", parse_quote!(35_328)),
        ("PITCH", parse_quote!(2048)),
        ("X", parse_quote!(-(1 << 22) + (337 + 376) * PITCH + 530)),
        ("Y", parse_quote!(-(1 << 22) + (239 + 536) * PITCH + 105)),
    ] {
        let mut cs = file.items.iter().filter_map(|item| match item {
            Item::Const(c) if c.ident == name => Some(c),
            _ => None,
        });
        let c = cs.next().ok_or_else(|| format!("missing {name}"))?;
        let expected_ty: syn::Type = if name == "PERIOD" {
            parse_quote!(u64)
        } else {
            parse_quote!(i64)
        };
        if cs.next().is_some() || !c.attrs.is_empty() || *c.ty != expected_ty || *c.expr != expected
        {
            return Err(format!("changed {name}"));
        }
    }
    let mut fs = file.items.iter().filter_map(|item| match item {
        Item::Fn(f) if f.sig.ident == "decode" => Some(f),
        _ => None,
    });
    let f = fs.next().ok_or("decode missing")?;
    let sig: syn::Signature = parse_quote!(fn decode(generation: u64, cell: impl Fn(i64,i64) -> Option<bool>) -> Result<String,String>);
    if fs.next().is_some() || !f.attrs.is_empty() || f.sig != sig {
        return Err("decode signature".into());
    }
    let [phase, word, reads, validation, output] = f.block.stmts.as_slice() else {
        return Err("decode sequence".into());
    };
    let expected_phase: Stmt = parse_quote!(if !generation.is_multiple_of(PERIOD) {
        return Err("read QFT RAM only at multiples of 35328 Conway generations".into());
    });
    let expected_word: Stmt = parse_quote!(let word = |address: i64| -> Result<u16, String> {
        let y = Y + address * 16 * PITCH;
        let mut value = 0u16;
        for i in 0..16 {
            let x = X + i * 16 * PITCH;
            let a = cell(x, y).ok_or("missing QFT source")?;
            if cell(x + PITCH, y) != Some(a) {
                return Err(format!("inconsistent QFT marker pair at address {address}, bit {i}"));
            }
            value = (value << 1) | u16::from(!a);
        }
        Ok(value)
    };);
    let expected_reads: Stmt =
        parse_quote!(let (pc, input, output, ready) = (word(0)?, word(3)?, word(4)?, word(5)?););
    let expected_validation: Stmt =
        parse_quote!(
            if input > 255 || output > 255 || ready > 1 || (pc == u16::MAX && ready != 1) {
                return Err("invalid byte, READY or halt marker for the bounded QFT board".into());
            }
        );
    let expected_output: Stmt = Stmt::Expr(
        parse_quote!(Ok(format!(
            "generation={generation} cycles={} pc={pc} input={input} output={output} ready={ready} halted={}",
            generation / PERIOD,
            pc == u16::MAX
        ))),
        None,
    );
    if *phase != expected_phase
        || *word != expected_word
        || *reads != expected_reads
        || *validation != expected_validation
        || *output != expected_output
    {
        return Err("unsupported readout control or decoder".into());
    }
    let expected_read: syn::ItemFn = parse_quote! {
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
    };
    let reads: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "read" => Some(f),
            _ => None,
        })
        .collect();
    if !matches!(reads.as_slice(), [f] if **f == expected_read) {
        return Err("public QFT read loader or reader dispatch changed".into());
    }
    Ok(include_str!("fixtures/rust_bf_read_x.thy.fixture").into())
}
