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
    Ok(r#"definition rust_bf_read_x :: int where "rust_bf_read_x = -2733550"
definition rust_bf_read_y :: int where "rust_bf_read_y = -2606999"
definition rust_bf_read_period :: nat where "rust_bf_read_period = 35328"
definition rust_bf_marker_step :: "(int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> nat option \<Rightarrow> nat option" where
  "rust_bf_marker_step cell address i acc = (case acc of None \<Rightarrow> None | Some v \<Rightarrow>
    (let x = rust_bf_read_x + int i * 16 * 2048; y = rust_bf_read_y + address * 16 * 2048 in
      case (cell x y, cell (x + 2048) y) of (Some a, Some b) \<Rightarrow>
        if a = b then Some ((2 * v + (if a then 0 else 1)) mod 65536) else None
      | _ \<Rightarrow> None))"
definition rust_bf_read_word :: "(int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> int \<Rightarrow> nat option" where
  "rust_bf_read_word cell address = foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc) (Some 0) [0..<16]"
definition rust_bf_readout :: "nat \<Rightarrow> (int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> nat list option" where
  "rust_bf_readout generation cell = (if generation mod rust_bf_read_period \<noteq> 0 then None else
    case (rust_bf_read_word cell 0, rust_bf_read_word cell 3, rust_bf_read_word cell 4, rust_bf_read_word cell 5) of
      (Some pc, Some input, Some output, Some ready) \<Rightarrow>
        if input > 255 \<or> output > 255 \<or> ready > 1 \<or> (pc = 65535 \<and> ready \<noteq> 1) then None
        else Some [pc,input,output,ready]
    | _ \<Rightarrow> None)"
datatype rust_bf_snapshot_format = BfMacrocell | BfBinary | BfOther
 definition rust_bf_public_read :: "rust_bf_snapshot_format \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> (int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> nat list option" where
  "rust_bf_public_read format loaded generation cell =
    (if format = BfOther \<or> \<not> loaded then None else rust_bf_readout generation cell)"
"#.into())
}
