//! Extract the bounded physical receiver geometry and validate its operations.
use syn::{Expr, Item, ItemFn, Stmt, parse_quote};

fn function<'a>(file: &'a syn::File, name: &str) -> Result<&'a ItemFn, String> {
    let mut items = file.items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == name => Some(f),
        _ => None,
    });
    let f = items.next().ok_or_else(|| format!("missing {name}"))?;
    let configured: Vec<_> = f
        .attrs
        .iter()
        .filter(|a| !a.path().is_ident("doc"))
        .cloned()
        .collect();
    if items.next().is_some()
        || if name == "source_binding" {
            !super::monge::experimental_cfg(&configured)
        } else {
            !configured.is_empty()
        }
    {
        return Err(format!("ambiguous or configured {name}"));
    }
    Ok(f)
}
fn number(e: &Expr) -> Result<u16, String> {
    match e {
        Expr::Lit(l) if l.attrs.is_empty() => match &l.lit {
            syn::Lit::Int(i) if i.suffix().is_empty() => {
                i.base10_parse().map_err(|_| "invalid number".into())
            }
            _ => Err("expected unsigned literal".into()),
        },
        _ => Err("expected literal".into()),
    }
}
pub(super) fn points(stmt: &Stmt, name: &str, length: usize) -> Result<Vec<(u16, u16)>, String> {
    let Stmt::Item(Item::Const(c)) = stmt else {
        return Err(format!("missing {name}"));
    };
    let expected_type: syn::Type = match length {
        2 => parse_quote!([(u8, u8); 2]),
        6 => parse_quote!([(u8, u8); 6]),
        _ => return Err("unsupported coordinate count".into()),
    };
    if c.ident != name || !c.attrs.is_empty() || *c.ty != expected_type {
        return Err(format!("invalid {name} declaration"));
    }
    let Expr::Array(a) = c.expr.as_ref() else {
        return Err("expected coordinate array".into());
    };
    if !a.attrs.is_empty() || a.elems.len() != length {
        return Err("coordinate count".into());
    }
    a.elems
        .iter()
        .map(|e| match e {
            Expr::Tuple(t) if t.attrs.is_empty() && t.elems.len() == 2 => {
                let x = number(&t.elems[0])?;
                let y = number(&t.elems[1])?;
                if x > 15 || y > 15 {
                    return Err("out-of-chart coordinate".into());
                }
                Ok((x, y))
            }
            _ => Err("expected coordinate pair".into()),
        })
        .collect()
}
fn masks(file: &syn::File) -> Result<Vec<u16>, String> {
    let mut items = file.items.iter().filter_map(|i| match i {
        Item::Const(c) if c.ident == "PORT_MASKS" => Some(c),
        _ => None,
    });
    let c = items.next().ok_or("missing PORT_MASKS")?;
    if items.next().is_some() || !c.attrs.is_empty() || *c.ty != parse_quote!([u16; 6]) {
        return Err("invalid PORT_MASKS".into());
    }
    let Expr::Array(a) = c.expr.as_ref() else {
        return Err("expected mask array".into());
    };
    if !a.attrs.is_empty() || a.elems.len() != 6 {
        return Err("invalid mask count".into());
    }
    a.elems.iter().map(number).collect()
}
fn adjacent(a: (u16, u16), b: (u16, u16)) -> bool {
    a.0.abs_diff(b.0).max(a.1.abs_diff(b.1)) == 1
}

pub fn translate(binding_source: &str, monge_source: &str) -> Result<String, String> {
    let binding = syn::parse_file(binding_source).map_err(|e| e.to_string())?;
    let monge = syn::parse_file(monge_source).map_err(|e| e.to_string())?;
    if binding
        .attrs
        .iter()
        .chain(&monge.attrs)
        .any(|a| !a.path().is_ident("doc"))
    {
        return Err("configured receiver module".into());
    }
    let f = function(&binding, "source_binding")?;
    let expected: syn::Signature = parse_quote!(fn source_binding<F: FnMut(u8,u8) -> bool>(demand: Demand, mut read: F,) -> Option<MarkedSeam>);
    if f.sig != expected {
        return Err("source binding signature".into());
    }
    let [
        marks,
        inlets,
        fixed,
        guard,
        reads,
        incidence,
        seam,
        returned,
    ] = f.block.stmts.as_slice()
    else {
        return Err("binding statements".into());
    };
    let marks = points(marks, "MARKS", 2)?;
    let inlets = points(inlets, "INLETS", 6)?;
    let fixed = points(fixed, "FIXED", 6)?;
    if fixed[2] != marks[0] || fixed[3] != marks[1] {
        return Err("receiver centre indexing".into());
    }
    let expected_guard: Stmt = parse_quote! {
        if demand.seam != [0,1,2,3,4,5] || demand.marks != [point(demand.frame, MARKS[0])?,point(demand.frame, MARKS[1])?,] || !(0..=6).contains(&demand.live_range[0]) || !(demand.live_range[0]..=6).contains(&demand.live_range[1]) { return None; }
    };
    let expected_reads: Stmt = parse_quote! { let fixed = FIXED.map(|p| { let (x,y) = point(demand.frame,p).or_invariant("validated frame"); read(x,y) }); };
    let expected_incidence: Stmt = parse_quote! { let incidence = |(x,y): (u8,u8)| MARKS.map(|(u,v)| x.abs_diff(u).max(y.abs_diff(v)) == 1); };
    let expected_seam: Stmt = parse_quote! { let seam = MarkedSeam {
        west: InletBag([incidence(INLETS[0]),incidence(INLETS[1]),incidence(INLETS[2]),]),
        east: InletBag([incidence(INLETS[3]),incidence(INLETS[4]),incidence(INLETS[5]),]),
        centers_alive: [fixed[2],fixed[3]],
        fixed_neighbor_counts: MARKS.map(|(u,v)| { i16::try_from(FIXED.into_iter().zip(fixed).filter(|&((x,y),alive)| alive && x.abs_diff(u).max(y.abs_diff(v)) == 1).count(),).or_invariant("six fixed cells") }),
    }; };
    for (label, actual, expected) in [
        ("guard", guard, &expected_guard),
        ("reads", reads, &expected_reads),
        ("incidence", incidence, &expected_incidence),
        ("seam", seam, &expected_seam),
        (
            "return",
            returned,
            &Stmt::Expr(parse_quote!(Some(seam)), None),
        ),
    ] {
        if actual != expected {
            return Err(format!("changed source binding {label}"));
        }
    }
    let add = function(&monge, "add")?;
    let add_sig: syn::Signature = parse_quote!(fn add(planes: &mut [u16;4], input: u16));
    let add_body: syn::Block = parse_quote!({
        let mut carry = input;
        for plane in planes {
            let next = *plane & carry;
            *plane ^= carry;
            carry = next;
        }
    });
    if add.sig != add_sig || *add.block != add_body {
        return Err("changed bit-plane addition".into());
    }
    let factor = function(&monge, "source_factors")?;
    let factor_sig: syn::Signature = parse_quote!(fn source_factors(seam: MarkedSeam) -> [u16;2]);
    let factor_body: syn::Block = parse_quote!({
        std::array::from_fn(|mark| {
            let mut planes = [0_u16; 4];
            for _ in 0..seam.fixed_neighbor_counts[mark] {
                add(&mut planes, u16::MAX);
            }
            for (input, incidence) in PORT_MASKS
                .into_iter()
                .zip(seam.west.0.into_iter().chain(seam.east.0))
            {
                if incidence[mark] {
                    add(&mut planes, input);
                }
            }
            let two_or_three = planes[1] & !planes[2] & !planes[3];
            let alive = if seam.centers_alive[mark] {
                u16::MAX
            } else {
                0
            };
            two_or_three & (planes[0] | alive)
        })
    });
    if factor.sig != factor_sig || *factor.block != factor_body {
        return Err("changed factor construction".into());
    }
    let masks = masks(&monge)?;
    let indices = |mark: usize| {
        fixed
            .iter()
            .enumerate()
            .filter(|(_, p)| adjacent(**p, marks[mark]))
            .map(|(i, _)| i.to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let inlet = |mark: usize| {
        inlets
            .iter()
            .enumerate()
            .filter(|(_, p)| adjacent(**p, marks[mark]))
            .map(|(i, _)| masks[i].to_string())
            .collect::<Vec<_>>()
            .join(",")
    };
    let coordinates = |points: &[(u16, u16)]| {
        points
            .iter()
            .map(|(x, y)| format!("({x},{y})"))
            .collect::<Vec<_>>()
            .join(",")
    };
    Ok(DEFINITIONS
        .replace("@MARKS@", &coordinates(&marks))
        .replace("@PORTS@", &coordinates(&inlets))
        .replace("@FIXED@", &coordinates(&fixed))
        .replace(
            "@PORT_MASKS@",
            &masks
                .iter()
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(","),
        )
        .replace("@M0X@", &marks[0].0.to_string())
        .replace("@M0Y@", &marks[0].1.to_string())
        .replace("@M1X@", &marks[1].0.to_string())
        .replace("@M1Y@", &marks[1].1.to_string())
        .replace("@FIXED0@", &indices(0))
        .replace("@FIXED1@", &indices(1))
        .replace("@INLETS0@", &inlet(0))
        .replace("@INLETS1@", &inlet(1)))
}
const DEFINITIONS: &str = r#"
definition rust_one_tick_marks :: "(nat \<times> nat) list" where
  "rust_one_tick_marks = [@MARKS@]"
definition rust_one_tick_inlets :: "(nat \<times> nat) list" where
  "rust_one_tick_inlets = [@PORTS@]"
definition rust_one_tick_fixed :: "(nat \<times> nat) list" where
  "rust_one_tick_fixed = [@FIXED@]"
definition rust_one_tick_port_masks :: "16 word list" where
  "rust_one_tick_port_masks = [@PORT_MASKS@]"
definition rust_one_tick_guard :: "nat \<Rightarrow> nat list \<Rightarrow> (nat \<times> nat) list \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_one_tick_guard frame seam marks lo hi \<longleftrightarrow>
    frame < 8 \<and> seam = [0,1,2,3,4,5] \<and>
    marks = [the (rust_chart_point frame (@M0X@,@M0Y@)), the (rust_chart_point frame (@M1X@,@M1Y@))] \<and>
    lo = 0 \<and> hi = 6"

definition rust_one_tick_add :: "(16 word \<times> 16 word \<times> 16 word \<times> 16 word) \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word \<times> 16 word \<times> 16 word)" where
  "rust_one_tick_add planes input = (case planes of (a,b,c,d) \<Rightarrow>
    (a XOR input, b XOR (a AND input), c XOR (b AND a AND input),
     d XOR (c AND b AND a AND input)))"

definition rust_one_tick_fixed_indices :: "nat \<Rightarrow> nat list" where
  "rust_one_tick_fixed_indices mark = (if mark = 0 then [@FIXED0@] else [@FIXED1@])"

definition rust_one_tick_inlet_masks :: "nat \<Rightarrow> 16 word list" where
  "rust_one_tick_inlet_masks mark = (if mark = 0 then [@INLETS0@]
    else [@INLETS1@])"

definition rust_one_tick_factor :: "6 word \<Rightarrow> nat \<Rightarrow> 16 word" where
  "rust_one_tick_factor fixed mark =
    (let n = length (filter (bit fixed) (rust_one_tick_fixed_indices mark));
         inputs = replicate n (NOT 0) @ rust_one_tick_inlet_masks mark;
         planes = foldl rust_one_tick_add (0,0,0,0) inputs;
         alive = (if bit fixed (if mark = 0 then 2 else 3) then NOT 0 else 0)
     in case planes of (a,b,c,d) \<Rightarrow> b AND NOT c AND NOT d AND (a OR alive))"
"#;
