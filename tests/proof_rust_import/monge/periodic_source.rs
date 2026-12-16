//! Check the bounded periodic-parent source guard and physical reader.
use syn::{ImplItem, Item, parse_quote};

pub fn translate(source: &str, helper: &str) -> Result<String, String> {
    crate::morton::checked_expression(helper)?;
    let file = syn::parse_file(source).map_err(|error| error.to_string())?;
    super::check_rust_namespace_allow(
        &file,
        &[
            "PeriodicSource",
            "read_periodic_16",
            "packed_source_16",
            "read_packed_16",
        ],
        &[
            ("PeriodicSource", "struct"),
            ("read_periodic_16", "fn"),
            ("packed_source_16", "fn"),
            ("read_packed_16", "fn"),
        ],
    )?;
    let structure: syn::ItemStruct = parse_quote! {
        #[derive(Clone, Copy)]
        pub(super) struct PeriodicSource { words: [u64; 2], frame: Symmetry, level: u32, }
    };
    let mut shapes = file.items.iter().filter_map(|item| match item {
        Item::Struct(item) if item.ident == "PeriodicSource" => Some(item),
        _ => None,
    });
    if shapes.next() != Some(&structure) || shapes.next().is_some() {
        return Err("changed periodic source fields".into());
    }
    let expected: syn::ImplItemFn = parse_quote! {
        pub(super) fn periodic_source_16(&self, root: NodeId, origin: (Coord, Coord),) -> Option<PeriodicSource> {
            if origin != (self.current_origin_x, self.current_origin_y) { return None; }
            let level = self.engine.node_columns.level(root);
            if level != 4 && level != 5 { return None; }
            let identity = self.engine.node_columns.identity_ref(root);
            let frame = identity.frame();
            let meta = self.engine.canonical_caches.shapes[identity.index()];
            let children = meta.key.children;
            if meta.prefix.bit_len != 128 { return None; }
            if level == 4 {
                if children[0] != children[2] || children[1] != children[3] { return None; }
            } else if children.iter().any(|child| *child != children[0])
                || meta.stabilizer & (1 << (Symmetry::MirrorXRotate180 as u8)) == 0 { return None; }
            Some(PeriodicSource { words: meta.prefix.words, frame, level, })
        }
    };
    let mut methods = file.items.iter().filter_map(|item| match item {
        Item::Impl(item) if item.trait_.is_none() && matches!(item.self_ty.as_ref(), syn::Type::Path(path) if path.qself.is_none() && path.path.is_ident("HashLifeSession")) => Some(item),
        _ => None,
    }).flat_map(|owner| owner.items.iter()).filter_map(|item| match item {
        ImplItem::Fn(item) if item.sig.ident == "periodic_source_16" => Some(item),
        _ => None,
    });
    let actual = methods.next().ok_or("missing periodic source guard")?;
    if methods.next().is_some()
        || actual.vis != expected.vis
        || actual.sig != expected.sig
        || actual.block != expected.block
    {
        return Err("changed periodic source guard".into());
    }
    let expected: syn::ItemFn = parse_quote! {
        pub(super) fn read_periodic_16(source: PeriodicSource, x: u8, y: u8) -> bool {
            let side = 1_usize << source.level;
            let (x, y) = source.frame.transform_coords(usize::from(x), usize::from(y), side - 1);
            let Some((slot, offset)) = crate::hashlife::morton::periodic_slot(source.level, x, y) else {
                return false;
            };
            source.words[slot] & (1_u64 << (63 - offset)) != 0
        }
    };
    let mut readers = file.items.iter().filter_map(|item| match item {
        Item::Fn(item) if item.sig.ident == "read_periodic_16" => Some(item),
        _ => None,
    });
    if readers.next() != Some(&expected) || readers.next().is_some() {
        return Err("changed periodic source reader".into());
    }
    let packed: [syn::ItemFn; 2] = [
        parse_quote! {
            #[cfg(feature = "packed-leaf")]
            pub(super) fn packed_source_16(session: &HashLifeSession, root: NodeId) -> [u64; 4] {
                let parent = if session.engine.node_columns.level(root) == 5 {
                    session.engine.node_columns.quadrants(root)[0]
                } else { root };
                session.engine.node_columns.quadrants(parent)
                    .map(|child| session.engine.packed_level_three_word(child))
            }
        },
        parse_quote! {
            #[cfg(feature = "packed-leaf")]
            pub(super) fn read_packed_16(words: [u64; 4], x: u8, y: u8) -> bool {
                let x = usize::from(x);
                let y = usize::from(y);
                let quadrant = crate::hashlife::tile_layout::slot(2,x,y);
                words[quadrant] & (1_u64 << crate::hashlife::tile_layout::bit(x,y)) != 0
            }
        },
    ];
    for expected in packed {
        let mut functions = file.items.iter().filter_map(|item| match item {
            Item::Fn(item) if item.sig.ident == expected.sig.ident => Some(item),
            _ => None,
        });
        if functions.next() != Some(&expected) || functions.next().is_some() {
            return Err(format!("changed packed source {}", expected.sig.ident));
        }
    }
    Ok(r#"definition rust_monge_prefix_admitted :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool \<Rightarrow> bool" where
  "rust_monge_prefix_admitted origin_ok level width nw ne sw se vertical =
    (origin_ok \<and> (level = 4 \<or> level = 5) \<and> width = 128 \<and>
     (if level = 4 then \<not> (nw \<noteq> sw \<or> ne \<noteq> se)
      else \<not> ((\<exists>c \<in> set [nw,ne,sw,se]. c \<noteq> nw) \<or> \<not> vertical)))"

definition rust_monge_prefix_bit :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_monge_prefix_bit w0 w1 level x y =
    (let xx = x mod 16; yy = y mod 16;
         row = (if level = 4 then yy mod 8 else if yy \<ge> 8 then 15 - yy else yy)
     in case rust_morton_address (xx mod 8) row of None \<Rightarrow> False
        | Some offset \<Rightarrow> bit (if xx div 8 = 0 then w0 else w1) (63 - offset))"

definition rust_monge_owner_xy :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "rust_monge_owner_xy level f x y =
    (case rust_d4_coordinate f (int (2^level - (1::nat))) (int x) (int y) of
      (u,v) \<Rightarrow> (nat u,nat v))"

definition rust_monge_framed_bit :: "64 word \<Rightarrow> 64 word \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_monge_framed_bit w0 w1 level f x y =
     (case rust_monge_owner_xy level f x y of (u,v) \<Rightarrow> rust_monge_prefix_bit w0 w1 level u v)"

definition rust_periodic_read :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> ((nat \<times> nat) \<Rightarrow> (nat \<times> nat)) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_periodic_read upper_rows physical_to_owner x y = (case physical_to_owner (x,y) of (u,v) \<Rightarrow> upper_rows u (v mod 8))"
definition rust_packed_parent_read :: "(nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_packed_parent_read tiles x y = tiles (2 * (y div 8) + x div 8) (x mod 8) (y mod 8)"
definition rust_tiled_periodic_read :: "(nat \<Rightarrow> nat \<Rightarrow> bool) \<Rightarrow> ((nat \<times> nat) \<Rightarrow> (nat \<times> nat)) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_tiled_periodic_read upper_rows physical_to_owner x y =
    (case physical_to_owner (x,y) of (u,v) \<Rightarrow> let a = u mod 16; b = v mod 16 in upper_rows a (if b < 8 then b else 15-b))"
"#.into())
}
