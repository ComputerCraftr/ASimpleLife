//! Checked e91 pooled-node write and remap sequencing. The associated HOL
//! model still assumes live rows, initialized exclusive storage, and a checked
//! mark/claim relation; this source check is not an interruption proof.
use super::gc_reserved::method;
use syn::{Stmt, parse_quote};

fn ordered(stmts: &[Stmt], expected: &[Stmt]) -> Result<(), String> {
    let mut previous = None;
    for (expected_index, needle) in expected.iter().enumerate() {
        let mut matches = stmts.iter().enumerate().filter(|(_, stmt)| *stmt == needle);
        let (index, _) = matches
            .next()
            .ok_or_else(|| format!("missing pooled repack statement {expected_index}"))?;
        if matches.next().is_some() || previous.is_some_and(|old| old >= index) {
            return Err("ambiguous or reordered pooled repack statement".into());
        }
        previous = Some(index);
    }
    Ok(())
}

pub(super) fn verify(file: &syn::File) -> Result<(), String> {
    verify_for(file, false)
}

pub(super) fn verify_block(file: &syn::File) -> Result<(), String> {
    verify_for(file, true)
}

pub fn verify_split_repack(arena: &str, pool: &str) -> Result<(), String> {
    let file = syn::parse_file(arena).map_err(|e| e.to_string())?;
    super::gc_pool_address::verify_block_pool_access(&file, pool)?;
    super::gc_pool_packed::verify_arena_lanes(&file)?;
    super::gc_pool_repack_detail::verify(&file)?;
    verify_block(&file)
}

fn verify_for(file: &syn::File, block: bool) -> Result<(), String> {
    let quadrants = method(file, "NodeColumns", "quadrants")?;
    let quadrant_expr: syn::Expr = parse_quote!([
        self.child_for_quadrant(node, 0),
        self.child_for_quadrant(node, 1),
        self.child_for_quadrant(node, 2),
        self.child_for_quadrant(node, 3),
    ]);
    let expected_quadrants = Stmt::Expr(quadrant_expr, None);
    if quadrants.last() != Some(&expected_quadrants) {
        return Err("quadrant order changed".into());
    }
    if block {
        let expected: syn::Block = parse_quote!({
            #[cfg(feature = "future-memory-audit")]
            self.note_quadrant_read();
            [
                self.child_for_quadrant(node, 0),
                self.child_for_quadrant(node, 1),
                self.child_for_quadrant(node, 2),
                self.child_for_quadrant(node, 3),
            ]
        });
        let child: syn::Block = parse_quote!({
            #[cfg(feature = "pooled-loader-scratch")]
            {
                self.child_word(node.index(), which)
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                let (segment, row) = self.location(node.index());
                match which {
                    0 => segment.nws[row],
                    1 => segment.nes[row],
                    2 => segment.sws[row],
                    _ => segment.ses[row],
                }
            }
        });
        if quadrants != expected.stmts
            || method(file, "NodeColumns", "child_for_quadrant")? != child.stmts
        {
            return Err("split quadrant read projection changed".into());
        }
    }
    let set = method(file, "NodeColumns", "set_quadrants")?;
    let set_loop: Stmt = parse_quote!(
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(node.index(), which, child);
        }
    );
    let set_destructure: Stmt = parse_quote!(let [_nw, _ne, _sw, _se] = children;);
    ordered(set, &[set_loop, set_destructure]).map_err(|e| format!("set_quadrants: {e}"))?;
    if block {
        let expected: syn::Block = parse_quote!({
            #[cfg(feature = "pooled-loader-scratch")]
            for (which, child) in children.iter().copied().enumerate() {
                self.set_child_word(node.index(), which, child);
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            let (segment, row) = self.location_mut(node.index());
            let [_nw, _ne, _sw, _se] = children;
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                segment.nws[row] = _nw;
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                segment.nes[row] = _ne;
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                segment.sws[row] = _sw;
            }
            #[cfg(not(feature = "pooled-loader-scratch"))]
            {
                segment.ses[row] = _se;
            }
        });
        if set != expected.stmts {
            return Err("split quadrant write projection changed".into());
        }
    }
    let write = method(file, "NodeColumns", "write_node")?;
    let write_steps: Vec<Stmt> = vec![
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            {
                self.set_population_word(index, false, population.lo);
                self.set_population_word(index, true, population.hi);
            }
        ),
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            for (which, child) in children.iter().copied().enumerate() {
                self.set_child_word(index, which, child);
            }
        ),
        if block {
            parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(index, false, u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity"),);)
        } else {
            parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(index, false, u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity"));)
        },
        parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(index, true, u8::from(population.saturated));),
        parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_identity_ref(node_id(index), identity_ref);),
    ];
    ordered(write, &write_steps).map_err(|e| format!("write_node: {e}"))?;
    let copy = method(file, "NodeColumns", "copy_node")?;
    let copy_steps: Vec<Stmt> = vec![
        parse_quote!(if source == target {
            return;
        }),
        parse_quote!(let source_id = node_id(source);),
        parse_quote!(let level = self.level(source_id);),
        parse_quote!(let population = self.population_stat(source_id);),
        parse_quote!(let children = self.quadrants(source_id);),
        parse_quote!(let identity = self.identity_ref(source_id);),
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            {
                self.set_population_word(target, false, population.lo);
                self.set_population_word(target, true, population.hi);
            }
        ),
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            for (which, child) in children.iter().copied().enumerate() {
                self.set_child_word(target, which, child);
            }
        ),
        if block {
            parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(target, false, u8::try_from(level).or_invariant("node level exceeds u8"),);)
        } else {
            parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(target, false, u8::try_from(level).or_invariant("node level exceeds u8"));)
        },
        parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_byte_word(target, true, u8::from(population.saturated));),
        parse_quote!(
            #[cfg(feature = "pooled-loader-scratch")]
            {
                let generation = self.u32_word(target, true);
                self.set_u32_word(target, true, generation & !SLOT_FREE);
            }
        ),
        parse_quote!(#[cfg(feature = "pooled-loader-scratch")] self.set_identity_ref(node_id(target), identity);),
    ];
    ordered(copy, &copy_steps).map_err(|e| format!("copy_node: {e}"))?;
    let remap: syn::Block = parse_quote!({
        let index = old_node.index();
        if index >= self.capacity() {
            return None;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let remapped = self.segments[index >> NODE_SEGMENT_SHIFT].remap[index & NODE_SEGMENT_MASK];
        #[cfg(feature = "pooled-loader-scratch")]
        let remapped = self.child_word(index, 4);
        (remapped != NodeId::MAX).then_some(remapped)
    });
    if method(file, "NodeColumns", "remap")? != remap.stmts {
        return Err("pooled remap read changed".into());
    }
    let set_remap: syn::Block = parse_quote!({
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let segment = &mut self.segments[old_index >> NODE_SEGMENT_SHIFT];
            segment.remap[old_index & NODE_SEGMENT_MASK] = new_node;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_child_word(old_index, 4, new_node);
    });
    let clear_remap: syn::Block = parse_quote!({
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            let (segment, row) = self.location_mut(node.index());
            segment.remap[row] = NodeId::MAX;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_child_word(node.index(), 4, NodeId::MAX);
    });
    if method(file, "NodeColumns", "set_remap")? != set_remap.stmts
        || method(file, "NodeColumns", "clear_node_remap")? != clear_remap.stmts
    {
        return Err("pooled remap write changed".into());
    }
    Ok(())
}
