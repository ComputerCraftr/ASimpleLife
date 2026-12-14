//! Source-linked FAQ physical node reader with abstract immutable arena access.
use syn::{ImplItem, Item, parse_quote};

pub fn translate(source: &str) -> Result<String, String> {
    let file = syn::parse_file(source).map_err(|e| e.to_string())?;
    let mut fs = file.items.iter().filter_map(|item|match item {
        Item::Impl(i) if i.trait_.is_none() && matches!(i.self_ty.as_ref(),syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("HashLifeEngine")) => Some(&i.items), _ => None,
    }).flatten().filter_map(|item| match item { ImplItem::Fn(f) if f.sig.ident=="node_cell_alive" => Some(f), _=>None });
    let f = fs.next().ok_or("node reader missing")?;
    let signature: syn::Signature = parse_quote!(fn node_cell_alive(&self, mut node: NodeId, origin_x: Coord, origin_y: Coord, x: Coord, y: Coord,) -> bool);
    if fs.next().is_some() || !f.attrs.is_empty() || f.sig != signature {
        return Err("node reader signature".into());
    }
    let expected: syn::Block = parse_quote!({
        #[cfg(all(test, feature = "packed-leaf"))]
        packed_leaf::assert_coordinate_unpacking_allowed();
        let mut level = self.node_columns.level(node);
        let mut relative_x = i128::from(x) - i128::from(origin_x);
        let mut relative_y = i128::from(y) - i128::from(origin_y);
        let size = 1_i128 << level;
        if relative_x < 0 || relative_y < 0 || relative_x >= size || relative_y >= size {
            return false;
        }
        while level != 0 {
            if self.node_columns.population(node) == 0 {
                return false;
            }
            let half = 1_i128 << (level - 1);
            let east = relative_x >= half;
            let south = relative_y >= half;
            if east {
                relative_x -= half;
            }
            if south {
                relative_y -= half;
            }
            let quadrants = self.node_columns.quadrants(node);
            node = quadrants[usize::from(south) * 2 + usize::from(east)];
            level -= 1;
        }
        self.node_columns.population(node) != 0
    });
    if f.block != expected {
        return Err("unsupported physical node traversal".into());
    }
    Ok(r#"fun rust_faq_node_walk :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool" where
  "rust_faq_node_walk pop child 0 node x y = (pop node \<noteq> 0)"
| "rust_faq_node_walk pop child (Suc level) node x y =
    (if pop node = 0 then False else
       (let half = (2::int)^level; east = (x \<ge> half); south = (y \<ge> half);
            quadrant = (if south then 2 else 0) + (if east then 1 else 0)
        in rust_faq_node_walk pop child level (child node quadrant)
          (if east then x-half else x) (if south then y-half else y)))"
definition rust_faq_node_sample :: "(nat \<Rightarrow> nat) \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> int \<Rightarrow> bool" where
  "rust_faq_node_sample pop child level node ox oy x y =
    (let rx=x-ox; ry=y-oy; size=(2::int)^level in
      if rx < 0 \<or> ry < 0 \<or> rx \<ge> size \<or> ry \<ge> size then False
      else rust_faq_node_walk pop child level node rx ry)"
"#.into())
}
