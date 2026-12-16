//! Source checks for loaded-only activation of an initialized typed pool.
//! Establishing that the blocks are initialized and exclusively owned at the
//! caller is a separate lifecycle invariant.
use super::gc_reserved::method_item_with_attrs;
use syn::{Expr, parse_quote, visit::Visit};

pub fn translate(block: &str, grid: &str, build: &str) -> Result<String, String> {
    // The same checked indexing projection also binds header count and tile
    // block width; this model does not infer a target-dependent width.
    let addressing = super::gc_pool_address::verify_block_index(block)?;
    let pool = syn::parse_file(block).map_err(|e| e.to_string())?;
    let grid = syn::parse_file(grid).map_err(|e| e.to_string())?;
    let build = syn::parse_file(build).map_err(|e| e.to_string())?;
    let capacity = method_item_with_attrs(&pool, "BlockPool", "tile_capacity", &[])?;
    let expected_capacity: syn::Block = parse_quote!({
        if self.legacy_mode {
            return self.legacy.capacity();
        }
        self.blocks
            .len()
            .saturating_sub(HEADER_BLOCKS)
            .saturating_mul(TILES_PER_BLOCK)
    });
    let visible: syn::Visibility = parse_quote!(pub(in crate::hashlife));
    if capacity.sig != parse_quote!(fn tile_capacity(&self) -> usize)
        || capacity.vis != visible
        || capacity.block != expected_capacity
    {
        return Err("changed initialized pool capacity".into());
    }
    let activate = method_item_with_attrs(&pool, "BlockPool", "activate_initialized_spare", &[])?;
    let expected_activate: syn::Block = parse_quote!({
        if !self.legacy_mode {
            self.tile_len = self.tile_capacity();
        }
    });
    if activate.sig != parse_quote!(fn activate_initialized_spare(&mut self))
        || activate.vis != visible
        || activate.block != expected_activate
    {
        return Err("changed initialized pool activation".into());
    }
    let init = method_item_with_attrs(&pool, "BlockPool", "initialize", &[])?;
    let expected_init: syn::Block = parse_quote!({
        if tiles == 0 || self.legacy_mode {
            return true;
        }
        let Some(needed) = tiles.div_ceil(TILES_PER_BLOCK).checked_add(HEADER_BLOCKS) else {
            return false;
        };
        if needed > self.blocks.capacity() {
            return false;
        }
        if self.blocks.is_empty() {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks
                .push(Block::Join(Some(JoinWorkspace::default())));
        }
        #[cfg(feature = "future-memory-audit")]
        if self.blocks.len() == 1 {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks.push(Block::Relocation(None));
        }
        let empty = LoanTile {
            key_words: [0; 2],
            payload: 0,
        };
        while self.blocks.len() < needed {
            let units = std::mem::size_of::<Block>().div_ceil(std::mem::size_of::<u64>()) * 2;
            if *budget < units {
                return false;
            }
            *budget -= units;
            self.blocks.push(Block::Tiles([empty; TILES_PER_BLOCK]));
        }
        true
    });
    if init.sig != parse_quote!(fn initialize(&mut self, tiles: usize, budget: &mut usize) -> bool)
        || init.vis != visible
        || init.block != expected_init
    {
        return Err("changed bounded typed-block initialization".into());
    }
    let block_enum: syn::ItemEnum = parse_quote! {
        enum Block {
            Tiles([LoanTile; TILES_PER_BLOCK]),
            Join(Option<JoinWorkspace>),
            #[cfg(feature = "future-memory-audit")]
            Relocation(Option<RelocationPlan>),
        }
    };
    if pool
        .items
        .iter()
        .filter(|item| matches!(item, syn::Item::Enum(e) if *e == block_enum))
        .count()
        != 1
    {
        return Err("changed typed pool variants".into());
    }
    let into = method_item_with_attrs(&grid, "HashLifeGridPreparation", "into_parts", &[])?;
    let expected_into: syn::Block = parse_quote!({
        self.abort_admission();
        #[cfg(all(feature = "pooled-loader-scratch", feature = "reserved-gc-step"))]
        if self.loaded {
            self.tiles.activate_initialized_spare();
        }
        #[cfg(feature = "pooled-loader-scratch")]
        if self
            .session
            .engine
            .node_columns
            .install_unused_loader_pool(&mut self.tiles)
        {
            self.session
                .memory_budget
                .sync_retained(self.session.allocated_bytes());
        }
        (self.session, self.grid)
    });
    if into.sig != parse_quote!(fn into_parts(mut self) -> (HashLifeSession, BitGrid))
        || into.vis != parse_quote!(pub)
        || into.block != expected_into
    {
        return Err("changed loaded-only spare handoff".into());
    }
    struct FindInit<'a> {
        arms: Vec<&'a syn::Arm>,
        loaded_writes: Vec<&'a syn::ExprAssign>,
    }
    impl<'a> Visit<'a> for FindInit<'a> {
        fn visit_arm(&mut self, arm: &'a syn::Arm) {
            if arm.pat == parse_quote!(Phase::Initialize) {
                self.arms.push(arm);
            }
            syn::visit::visit_arm(self, arm);
        }
        fn visit_expr_assign(&mut self, assignment: &'a syn::ExprAssign) {
            if *assignment.left == parse_quote!(self.loaded) {
                self.loaded_writes.push(assignment);
            }
            syn::visit::visit_expr_assign(self, assignment);
        }
    }
    let mut found = FindInit {
        arms: Vec::new(),
        loaded_writes: Vec::new(),
    };
    found.visit_file(&grid);
    found.visit_file(&build);
    let [arm] = found.arms.as_slice() else {
        return Err("changed initialize phase count".into());
    };
    let expected_arm: syn::Arm = parse_quote!(
        #[cfg(feature = "pooled-loader-scratch")]
        Phase::Initialize => {
            if self.tiles.initialize(self.pool_target, &mut remaining) {
                self.phase = Phase::Scan;
            } else { break; }
        }
    );
    if **arm != expected_arm {
        return Err("changed initialization-to-scan transition".into());
    }
    let [loaded] = found.loaded_writes.as_slice() else {
        return Err("changed loaded assignment count".into());
    };
    if *loaded.right != parse_quote!(true) {
        return Err("changed loaded assignment value".into());
    }
    let poll =
        method_item_with_attrs(&build, "HashLifeGridPreparation", "poll_bounded_build", &[])?;
    let Some(syn::Stmt::Expr(Expr::Match(result), None)) = poll.block.stmts.last() else {
        return Err("changed build result dispatch".into());
    };
    let Some(success) = result
        .arms
        .iter()
        .find(|arm| arm.pat == parse_quote!(Ok(Some(root))))
    else {
        return Err("missing build success arm".into());
    };
    let Expr::Block(body) = success.body.as_ref() else {
        return Err("changed build success body".into());
    };
    let success_prefix: [syn::Stmt; 6] = [
        parse_quote!(if cancelled.load(Ordering::Relaxed) {
            self.session.engine.scheduler_active = false;
            return Some(Err(GridPreparationError::Cancelled));
        }),
        parse_quote!(let Some(geometry) = self.geometry else {
            self.session.engine.scheduler_active = false;
            return Some(Err(GridPreparationError::UnsupportedGeometry));
        };),
        parse_quote!(self.session.engine.scheduler_active = false;),
        parse_quote!(self.session.ensure_active_run();),
        parse_quote!(self.session.current_root = Some(root);),
        parse_quote!(self.session.engine.record_retained_root(root);),
    ];
    if !body.block.stmts.starts_with(&success_prefix) {
        return Err("changed cancellation or root publication before loaded".into());
    }
    let Some(syn::Stmt::Expr(Expr::Assign(assignment), Some(_))) = body
        .block
        .stmts
        .get(body.block.stmts.len().saturating_sub(2))
    else {
        return Err("loaded is not immediately before successful return".into());
    };
    if assignment != *loaded
        || body.block.stmts.last() != Some(&syn::Stmt::Expr(parse_quote!(Some(Ok(true))), None))
    {
        return Err("changed loaded publication".into());
    }
    Ok(addressing
        + r#"definition rust_gc_spare_activate :: "bool \<Rightarrow> bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "rust_gc_spare_activate loaded legacy logical initialized headers tiles_per_block max_usize =
    (if loaded \<and> \<not> legacy then min max_usize ((initialized - headers) * tiles_per_block) else logical)"

datatype rust_gc_block_kind = GcJoin | GcRelocation | GcTiles

definition rust_gc_init_step :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> rust_gc_block_kind list \<Rightarrow> (nat \<times> rust_gc_block_kind list) option" where
  "rust_gc_init_step audit needed units budget blocks =
    (if budget < units then None
     else if blocks = [] then Some (budget - units, [GcJoin])
     else if audit \<and> length blocks = 1 then Some (budget - units, blocks @ [GcRelocation])
     else if length blocks < needed then Some (budget - units, blocks @ [GcTiles])
     else None)"
"#)
}
