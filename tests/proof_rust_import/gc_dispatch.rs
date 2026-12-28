//! Source-to-relation dispatch for the GC translations in the staged proof runner.
use std::collections::HashMap;

use crate::proof_donors::{self, Donor};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Relation {
    SegmentInitialization,
    ShapeRetention,
    Directory,
    PoolRoutes,
    PoolPacked,
    PoolEpoch,
    Mark,
    Walk,
    SlotWindow,
    ReservedStack,
    RetryIdentity,
    Jump,
    PoolSpare,
    PoolLayout,
    Publication,
    ShapeCoverage,
    ShapeActive,
    ShapeTail,
    ShapeBacking,
    BatchOwner,
    ResultOwners,
    Pages,
    PagesOwned,
    PagesIdle,
    IdlePoll,
    TaskSlots,
    Pressure,
    PressurePublication,
    Slot,
    Vacancy,
    Restore,
    ShortContinuation,
    Backoff,
}

pub struct Translation {
    pub relation: Relation,
    pub callable: &'static str,
    pub donors: &'static [Donor],
    translate: fn(&[&str]) -> Result<String, String>,
}

fn segment_initialization(sources: &[&str]) -> Result<String, String> {
    let [segment] = sources else {
        return Err("wrong segment source arity".into());
    };
    crate::gc_pool_init::translate(segment)
}

fn shape_retention(sources: &[&str]) -> Result<String, String> {
    let [table, controls, reclaim] = sources else {
        return Err("wrong shape source arity".into());
    };
    crate::gc_shape_retention::translate(table, controls, reclaim)
}

fn run_pool_spare(sources: &[&str]) -> Result<String, String> {
    let [block_pool, grid_preparation, grid_preparation_build] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pool_spare::translate(block_pool, grid_preparation, grid_preparation_build)
}

fn run_pool_layout(sources: &[&str]) -> Result<String, String> {
    let [prepared_segment] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pool_layout::translate(prepared_segment)
}

fn run_publication(sources: &[&str]) -> Result<String, String> {
    let [hashlife, arena_storage] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_publication::translate(hashlife, arena_storage)
}

fn run_shape_coverage(sources: &[&str]) -> Result<String, String> {
    let [shape_mark] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_shape_coverage::translate(shape_mark)
}

fn run_shape_active(sources: &[&str]) -> Result<String, String> {
    let [shape_mark] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_shape_active::translate(shape_mark)
}

fn run_shape_tail(sources: &[&str]) -> Result<String, String> {
    let [shape_rows, shape_trim, gc] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_shape_tail::translate(shape_rows, shape_trim, gc)
}

fn run_shape_backing(sources: &[&str]) -> Result<String, String> {
    let [shape_rows, memory, mandatory_nodes] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_shape_tail::translate_backing(shape_rows, memory, mandatory_nodes)
}

fn run_batch_owner(sources: &[&str]) -> Result<String, String> {
    let [batch_prepare, memory] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_batch_owner::translate(batch_prepare, memory)
}

fn run_result_owners(sources: &[&str]) -> Result<String, String> {
    let [cache_lifecycle] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pages::verify_result_owners(cache_lifecycle)
}

fn run_pages(sources: &[&str]) -> Result<String, String> {
    let [bounded_release, transform, dense, tail, shape_reclaim] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pages::translate(bounded_release, transform, dense, tail, shape_reclaim)
}

fn run_pages_owned(sources: &[&str]) -> Result<String, String> {
    let [tail, root_walk] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pages::translate_owned(tail, root_walk)
}

fn run_pages_idle(sources: &[&str]) -> Result<String, String> {
    let [active, dense] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pages::translate_idle(active, dense)
}

fn run_idle_poll(sources: &[&str]) -> Result<String, String> {
    let [advance, bounded_release, reclamation] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_idle_poll::translate(advance, bounded_release, reclamation)
}

fn run_task_slots(sources: &[&str]) -> Result<String, String> {
    let [slots, deps, discovery] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_task_slots::translate(slots, deps, discovery)
}

fn run_pressure(sources: &[&str]) -> Result<String, String> {
    let [mandatory, discovery_arena, cache_lifecycle, memory] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pressure::translate(mandatory, discovery_arena, cache_lifecycle, memory)
}

fn run_pressure_publication(sources: &[&str]) -> Result<String, String> {
    let [d4_results, d4_flush, memory] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_pressure::translate_publication(d4_results, d4_flush, memory)
}

fn run_slot(sources: &[&str]) -> Result<String, String> {
    let [slot_search] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_slot::translate(slot_search)
}

fn run_vacancy(sources: &[&str]) -> Result<String, String> {
    let [preflight] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_reserved::translate_vacancy(preflight)
}

fn run_restore(sources: &[&str]) -> Result<String, String> {
    let [session_source] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_reserved::translate_restore(session_source)
}

fn run_short_continuation(sources: &[&str]) -> Result<String, String> {
    let [stream, owner] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_short_continuation::translate(stream, owner)
}

fn run_backoff(sources: &[&str]) -> Result<String, String> {
    let [pressure_retry, session_source] = sources else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_backoff::translate(pressure_retry, session_source)
}

fn run_directory(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        prepared_columns,
        batch_prepare,
        manifest,
        block_pool,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_directory::translate_split(
        (arena, arena_pooled_access, arena_storage, arena_compaction),
        prepared_columns,
        batch_prepare,
        manifest,
        block_pool,
    )
}

fn run_pool_routes(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        prepared_segment,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_pool_routes::translate(prepared_segment, &joined)
}

fn run_pool_packed(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        handles,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_pool_packed::translate(&joined, handles)
}

fn run_pool_epoch(sources: &[&str]) -> Result<String, String> {
    let [arena, arena_pooled_access, arena_storage, arena_compaction] = sources else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_pool_epoch::translate(&joined)
}

fn run_mark(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        gc,
        block_pool,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_mark::render_gc_mark_block(&joined, gc, block_pool)
}

fn run_walk(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        root_walk,
        gc,
        block_pool,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_walk::translate_block(root_walk, gc, &joined, block_pool)
}

fn run_slot_window(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        slot_search,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_slot::translate_window(slot_search, &joined)
}

fn run_reserved_stack(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        stream,
        memory,
        owner,
        errors,
        block_pool,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_reserved::translate_block_stack(stream, memory, owner, errors, (&joined, block_pool))
}

fn run_retry_identity(sources: &[&str]) -> Result<String, String> {
    let [
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
        memory,
        mandatory_nodes,
        memory_lifetime,
        transform_growth,
        session_source,
        gc,
        block_pool,
        prepared_segment,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    let joined = crate::gc_arena_split::assemble(
        arena,
        arena_pooled_access,
        arena_storage,
        arena_compaction,
    )?;
    crate::gc_retry_identity::translate_block(
        memory,
        mandatory_nodes,
        memory_lifetime,
        transform_growth,
        session_source,
        gc,
        (&joined, block_pool, prepared_segment),
    )
}

fn run_jump(sources: &[&str]) -> Result<String, String> {
    let [
        jump_collection,
        owner,
        jump_error,
        session_source,
        jump_cancellation,
    ] = sources
    else {
        return Err("wrong GC source arity".into());
    };
    crate::gc_jump::translate(
        jump_collection,
        owner,
        jump_error,
        session_source,
        jump_cancellation,
    )
}

pub const TRANSLATIONS: &[Translation] = &[
    Translation {
        relation: Relation::Directory,
        callable: "gc_directory::translate_split",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::PREPARED_COLUMNS,
            proof_donors::BATCH_PREPARE,
            proof_donors::MANIFEST,
            proof_donors::BLOCK_POOL,
        ],
        translate: run_directory,
    },
    Translation {
        relation: Relation::PoolRoutes,
        callable: "gc_pool_routes::translate",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::PREPARED_SEGMENT,
        ],
        translate: run_pool_routes,
    },
    Translation {
        relation: Relation::PoolPacked,
        callable: "gc_pool_packed::translate",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::HANDLES,
        ],
        translate: run_pool_packed,
    },
    Translation {
        relation: Relation::PoolEpoch,
        callable: "gc_pool_epoch::translate",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
        ],
        translate: run_pool_epoch,
    },
    Translation {
        relation: Relation::Mark,
        callable: "gc_mark::render_gc_mark_block",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::GC,
            proof_donors::BLOCK_POOL,
        ],
        translate: run_mark,
    },
    Translation {
        relation: Relation::Walk,
        callable: "gc_walk::translate_block",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::ROOT_WALK,
            proof_donors::GC,
            proof_donors::BLOCK_POOL,
        ],
        translate: run_walk,
    },
    Translation {
        relation: Relation::SlotWindow,
        callable: "gc_slot::translate_window",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::SLOT_SEARCH,
        ],
        translate: run_slot_window,
    },
    Translation {
        relation: Relation::ReservedStack,
        callable: "gc_reserved::translate_block_stack",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::STREAM,
            proof_donors::MEMORY,
            proof_donors::OWNER,
            proof_donors::ERRORS,
            proof_donors::BLOCK_POOL,
        ],
        translate: run_reserved_stack,
    },
    Translation {
        relation: Relation::RetryIdentity,
        callable: "gc_retry_identity::translate_block",
        donors: &[
            proof_donors::ARENA,
            proof_donors::ARENA_POOLED_ACCESS,
            proof_donors::ARENA_STORAGE,
            proof_donors::ARENA_COMPACTION,
            proof_donors::MEMORY,
            proof_donors::MANDATORY_NODES,
            proof_donors::MEMORY_LIFETIME,
            proof_donors::TRANSFORM_GROWTH,
            proof_donors::SESSION_SOURCE,
            proof_donors::GC,
            proof_donors::BLOCK_POOL,
            proof_donors::PREPARED_SEGMENT,
        ],
        translate: run_retry_identity,
    },
    Translation {
        relation: Relation::Jump,
        callable: "gc_jump::translate",
        donors: &[
            proof_donors::JUMP_COLLECTION,
            proof_donors::OWNER,
            proof_donors::JUMP_ERROR,
            proof_donors::SESSION_SOURCE,
            proof_donors::JUMP_CANCELLATION,
        ],
        translate: run_jump,
    },
    Translation {
        relation: Relation::PoolSpare,
        callable: "gc_pool_spare::translate",
        donors: &[
            proof_donors::BLOCK_POOL,
            proof_donors::GRID_PREPARATION,
            proof_donors::GRID_PREPARATION_BUILD,
        ],
        translate: run_pool_spare,
    },
    Translation {
        relation: Relation::PoolLayout,
        callable: "gc_pool_layout::translate",
        donors: &[proof_donors::PREPARED_SEGMENT],
        translate: run_pool_layout,
    },
    Translation {
        relation: Relation::Publication,
        callable: "gc_publication::translate",
        donors: &[proof_donors::HASHLIFE, proof_donors::ARENA_STORAGE],
        translate: run_publication,
    },
    Translation {
        relation: Relation::ShapeCoverage,
        callable: "gc_shape_coverage::translate",
        donors: &[proof_donors::SHAPE_MARK],
        translate: run_shape_coverage,
    },
    Translation {
        relation: Relation::ShapeActive,
        callable: "gc_shape_active::translate",
        donors: &[proof_donors::SHAPE_MARK],
        translate: run_shape_active,
    },
    Translation {
        relation: Relation::ShapeTail,
        callable: "gc_shape_tail::translate",
        donors: &[
            proof_donors::SHAPE_ROWS,
            proof_donors::SHAPE_TRIM,
            proof_donors::GC,
        ],
        translate: run_shape_tail,
    },
    Translation {
        relation: Relation::ShapeBacking,
        callable: "gc_shape_tail::translate_backing",
        donors: &[
            proof_donors::SHAPE_ROWS,
            proof_donors::MEMORY,
            proof_donors::MANDATORY_NODES,
        ],
        translate: run_shape_backing,
    },
    Translation {
        relation: Relation::BatchOwner,
        callable: "gc_batch_owner::translate",
        donors: &[proof_donors::BATCH_PREPARE, proof_donors::MEMORY],
        translate: run_batch_owner,
    },
    Translation {
        relation: Relation::ResultOwners,
        callable: "gc_pages::verify_result_owners",
        donors: &[proof_donors::CACHE_LIFECYCLE],
        translate: run_result_owners,
    },
    Translation {
        relation: Relation::Pages,
        callable: "gc_pages::translate",
        donors: &[
            proof_donors::BOUNDED_RELEASE,
            proof_donors::TRANSFORM,
            proof_donors::DENSE,
            proof_donors::TAIL,
            proof_donors::SHAPE_RECLAIM,
        ],
        translate: run_pages,
    },
    Translation {
        relation: Relation::PagesOwned,
        callable: "gc_pages::translate_owned",
        donors: &[proof_donors::TAIL, proof_donors::ROOT_WALK],
        translate: run_pages_owned,
    },
    Translation {
        relation: Relation::PagesIdle,
        callable: "gc_pages::translate_idle",
        donors: &[proof_donors::ACTIVE, proof_donors::DENSE],
        translate: run_pages_idle,
    },
    Translation {
        relation: Relation::IdlePoll,
        callable: "gc_idle_poll::translate",
        donors: &[
            proof_donors::ADVANCE,
            proof_donors::BOUNDED_RELEASE,
            proof_donors::RECLAMATION,
        ],
        translate: run_idle_poll,
    },
    Translation {
        relation: Relation::TaskSlots,
        callable: "gc_task_slots::translate",
        donors: &[
            proof_donors::SLOTS,
            proof_donors::DEPS,
            proof_donors::DISCOVERY,
        ],
        translate: run_task_slots,
    },
    Translation {
        relation: Relation::Pressure,
        callable: "gc_pressure::translate",
        donors: &[
            proof_donors::MANDATORY,
            proof_donors::DISCOVERY_ARENA,
            proof_donors::CACHE_LIFECYCLE,
            proof_donors::MEMORY,
        ],
        translate: run_pressure,
    },
    Translation {
        relation: Relation::PressurePublication,
        callable: "gc_pressure::translate_publication",
        donors: &[
            proof_donors::D4_RESULTS,
            proof_donors::D4_FLUSH,
            proof_donors::MEMORY,
        ],
        translate: run_pressure_publication,
    },
    Translation {
        relation: Relation::Slot,
        callable: "gc_slot::translate",
        donors: &[proof_donors::SLOT_SEARCH],
        translate: run_slot,
    },
    Translation {
        relation: Relation::Vacancy,
        callable: "gc_reserved::translate_vacancy",
        donors: &[proof_donors::PREFLIGHT],
        translate: run_vacancy,
    },
    Translation {
        relation: Relation::Restore,
        callable: "gc_reserved::translate_restore",
        donors: &[proof_donors::SESSION_SOURCE],
        translate: run_restore,
    },
    Translation {
        relation: Relation::ShortContinuation,
        callable: "gc_short_continuation::translate",
        donors: &[proof_donors::STREAM, proof_donors::OWNER],
        translate: run_short_continuation,
    },
    Translation {
        relation: Relation::Backoff,
        callable: "gc_backoff::translate",
        donors: &[proof_donors::PRESSURE_RETRY, proof_donors::SESSION_SOURCE],
        translate: run_backoff,
    },
    Translation {
        relation: Relation::SegmentInitialization,
        callable: "gc_pool_init::translate",
        donors: &[proof_donors::PREPARED_SEGMENT],
        translate: segment_initialization,
    },
    Translation {
        relation: Relation::ShapeRetention,
        callable: "gc_shape_retention::translate",
        donors: &[
            proof_donors::SHAPE_HANDLE,
            proof_donors::PROBE_TABLE,
            proof_donors::SHAPE_RECLAIM,
        ],
        translate: shape_retention,
    },
];

/// Dispatch only a uniquely declared relation, using the already captured staged bytes.
pub fn translate(relation: Relation, contents: &HashMap<&str, String>) -> Result<String, String> {
    let mut matches = TRANSLATIONS
        .iter()
        .filter(|entry| entry.relation == relation);
    let entry = matches.next().ok_or("undeclared GC relation")?;
    if matches.next().is_some() {
        return Err("ambiguous GC relation".into());
    }
    let sources = entry
        .donors
        .iter()
        .map(|donor| {
            contents
                .get(donor.alias)
                .map(String::as_str)
                .ok_or_else(|| format!("missing GC donor: {}", donor.path))
        })
        .collect::<Result<Vec<_>, _>>()?;
    (entry.translate)(&sources)
}
