use super::super::memory::{AllocationBoundaryError, HashLifeAllocationFailure, checked_capacity};
use super::super::{
    EngineAllocationFailure, EngineIdCapacity, HASHLIFE_FULL_GRID_MAX_CHUNKS,
    HASHLIFE_FULL_GRID_MAX_POPULATION,
};
#[cfg(test)]
use super::HashLifeAdvanceError;
use super::{
    BitGrid, Coord, Cursor, GridExtractionError, GridExtractionPolicy, HashLifeAllocationClass,
    HashLifeConversionError, HashLifeEngine, HashLifeLimits, HashLifeMaterializationError,
    HashLifeSession, NodeId, PopulationCount, Read, RequiredExt, wide_allocated_bytes,
};

fn default_full_grid_policy() -> GridExtractionPolicy {
    GridExtractionPolicy::FullGridIfUnder {
        max_population: u128::from(HASHLIFE_FULL_GRID_MAX_POPULATION),
        max_chunks: HASHLIFE_FULL_GRID_MAX_CHUNKS,
        max_bounds_span: Coord::MAX,
    }
}

impl HashLifeSession {
    pub fn sample_grid(&mut self) -> Result<BitGrid, GridExtractionError> {
        self.extract_grid(default_full_grid_policy())
    }

    /// Reads one universe cell directly from the current DAG without materialization.
    pub fn sample_cell(&self, x: Coord, y: Coord) -> Option<bool> {
        let root = self.current_root?;
        Some(
            self.engine
                .node_cell_alive(root, self.current_origin_x, self.current_origin_y, x, y),
        )
    }

    pub fn sample_region(
        &mut self,
        min_x: Coord,
        min_y: Coord,
        max_x: Coord,
        max_y: Coord,
    ) -> Option<BitGrid> {
        let root = self.current_root?;
        self.engine
            .stats
            .materialization
            .clipped_viewport_extractions += 1;
        self.engine
            .node_to_grid(
                root,
                self.current_origin_x,
                self.current_origin_y,
                GridExtractionPolicy::BoundedRegion {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                },
            )
            .ok()
    }

    pub(crate) fn with_id_capacity_headroom(
        node_headroom: usize,
        canonical_headroom: usize,
    ) -> Self {
        let mut session = Self::default();
        session.engine.id_capacity = EngineIdCapacity {
            node_count: session
                .engine
                .node_count()
                .saturating_add(node_headroom)
                .min(EngineIdCapacity::FULL.node_count),
            canonical_count: session
                .engine
                .canonical_caches
                .shape_intern
                .len()
                .saturating_add(canonical_headroom)
                .min(EngineIdCapacity::FULL.canonical_count),
        };
        session
    }

    pub fn configure_allocation_failure(&mut self, failure: Option<HashLifeAllocationFailure>) {
        self.allocation_gate.configure(failure);
    }

    pub(crate) fn check_allocation_gate(
        &mut self,
        class: HashLifeAllocationClass,
        requested_bytes: u128,
    ) -> Result<(), HashLifeConversionError> {
        self.allocation_gate
            .check(class, requested_bytes)
            .map_err(|error| {
                conversion_budget_error(
                    error,
                    wide_allocated_bytes(self.engine.allocated_bytes()),
                    requested_bytes,
                    self.limits,
                )
            })
    }

    pub fn try_load_grid(&mut self, grid: &BitGrid) -> Result<(), HashLifeConversionError> {
        self.try_load_grid_at_generation(grid, 0)
    }

    pub(crate) fn try_load_grid_at_generation(
        &mut self,
        grid: &BitGrid,
        generation: u64,
    ) -> Result<(), HashLifeConversionError> {
        self.collect_before_allocation();
        let published = self.published_state();
        let retained_before = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget.sync_retained(retained_before);
        let estimated_nodes = u128::try_from(grid.chunk_count())
            .unwrap_or(u128::MAX)
            .saturating_mul(64)
            .saturating_add(64);
        let candidate_bytes = estimated_nodes.saturating_mul(64);
        self.check_allocation_gate(HashLifeAllocationClass::Embed, candidate_bytes)?;
        checked_capacity::<NodeId>(estimated_nodes).map_err(|error| {
            HashLifeConversionError::AllocationFailed {
                requested_bytes: allocation_error_bytes(error, candidate_bytes),
            }
        })?;
        self.memory_budget
            .reserve_candidate(candidate_bytes)
            .map_err(|error| {
                conversion_budget_error(error, retained_before, candidate_bytes, self.limits)
            })?;
        self.ensure_active_run();
        self.engine
            .begin_allocation_transaction(self.limits.hard_memory_bytes);
        let (root, origin_x, origin_y) = match self.engine.try_embed_grid_state(grid) {
            Ok(embedded) => embedded,
            Err(error) => {
                self.memory_budget.release_candidate(candidate_bytes);
                self.memory_budget
                    .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
                self.restore_published_state(published);
                if let Some(failure) = self.engine.take_allocation_failure() {
                    self.engine.clear_transient_state(false);
                    return Err(conversion_engine_failure(failure));
                }
                return Err(HashLifeConversionError::CoordinateRangeExceeded { axis: error.axis });
            }
        };
        if let Some(failure) = self.engine.take_allocation_failure() {
            self.memory_budget.release_candidate(candidate_bytes);
            self.memory_budget
                .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
            self.restore_published_state(published);
            self.engine.clear_transient_state(false);
            return Err(conversion_engine_failure(failure));
        }
        let retained_after = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget
            .commit_replacement(retained_before, retained_after, candidate_bytes);
        if retained_after > self.limits.hard_memory_bytes {
            self.restore_published_state(published);
            return Err(HashLifeConversionError::MemoryBudgetExceeded {
                retained_bytes: retained_after,
                candidate_bytes,
                limit_bytes: self.limits.hard_memory_bytes,
            });
        }
        self.current_root = Some(root);
        self.engine.record_retained_root(root);
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.current_generation = generation;
        self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
        self.checkpoint_level = None;
        self.root_is_centered = false;
        self.sampled_bounds = Some(grid.bounds());
        self.sampled_checkpoint = None;
        Ok(())
    }

    pub fn load_snapshot_string(&mut self, snapshot: &str) -> Result<(), HashLifeConversionError> {
        self.load_snapshot_reader(Cursor::new(snapshot.as_bytes()))
    }

    pub fn load_snapshot_owned(
        &mut self,
        snapshot: &super::super::OwnedHashLifeSnapshot,
    ) -> Result<(), HashLifeConversionError> {
        self.load_snapshot_reader(Cursor::new(snapshot.as_bytes()))
    }

    pub fn load_snapshot_reader(
        &mut self,
        mut reader: impl Read,
    ) -> Result<(), HashLifeConversionError> {
        let mut prefix = [0_u8; crate::persistence::HASHLIFE_BINARY_MAGIC.len()];
        let mut length = 0;
        while length < prefix.len() {
            match reader.read(&mut prefix[length..]) {
                Ok(0) => break,
                Ok(read) => length += read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(HashLifeConversionError::Snapshot(error.into())),
            }
        }
        let binary = prefix[..length] == *crate::persistence::HASHLIFE_BINARY_MAGIC.as_bytes();
        let replay = Cursor::new(prefix)
            .take(u64::try_from(length).or_invariant("prefix length"))
            .chain(reader);
        if binary {
            return self.load_binary_snapshot_reader(replay);
        }
        self.collect_before_allocation();
        let available = self
            .limits
            .hard_memory_bytes
            .saturating_sub(self.allocated_bytes());
        let snapshot = super::super::snapshot::read_snapshot_with_limit(replay, available)
            .map_err(|error| match error.allocation_bytes() {
                Some(requested_bytes) => {
                    HashLifeConversionError::AllocationFailed { requested_bytes }
                }
                None => HashLifeConversionError::Snapshot(error),
            })?;
        self.load_parsed_snapshot(snapshot)
    }

    pub fn load_binary_snapshot_reader(
        &mut self,
        mut reader: impl Read,
    ) -> Result<(), HashLifeConversionError> {
        let magic_text = crate::persistence::HASHLIFE_BINARY_MAGIC.as_bytes();
        let mut magic = [0_u8; crate::persistence::HASHLIFE_BINARY_MAGIC.len()];
        reader
            .read_exact(&mut magic)
            .map_err(|error| HashLifeConversionError::Snapshot(error.into()))?;
        let mut newline = [0_u8; 1];
        reader
            .read_exact(&mut newline)
            .map_err(|error| HashLifeConversionError::Snapshot(error.into()))?;
        if magic.as_slice() != magic_text || newline != *b"\n" {
            return Err(HashLifeConversionError::Snapshot(
                super::super::HashLifeSnapshotError::new("unsupported binary snapshot version"),
            ));
        }
        self.load_streamed_snapshot(|engine| engine.import_binary_snapshot(&mut reader))
    }

    pub fn load_macrocell_reader(
        &mut self,
        reader: impl Read,
    ) -> Result<(), HashLifeConversionError> {
        self.load_streamed_snapshot(|engine| engine.import_macrocell(reader))
    }

    fn load_streamed_snapshot(
        &mut self,
        import: impl FnOnce(
            &mut HashLifeEngine,
        )
            -> Result<(NodeId, Coord, Coord, u64), super::super::HashLifeSnapshotError>,
    ) -> Result<(), HashLifeConversionError> {
        self.collect_before_allocation();
        let published = self.published_state();
        let retained_before = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget.sync_retained(retained_before);
        self.check_allocation_gate(HashLifeAllocationClass::SnapshotImport, 1024)?;
        self.ensure_active_run();
        self.engine
            .begin_allocation_transaction(self.limits.hard_memory_bytes);
        let imported = import(&mut self.engine);
        let failure = self.engine.take_allocation_failure();
        let (root, origin_x, origin_y, generation) = match (imported, failure) {
            (_, Some(failure)) => {
                self.restore_published_state(published);
                self.engine.clear_transient_state(false);
                self.memory_budget
                    .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
                return Err(conversion_engine_failure(failure));
            }
            (Err(error), None) => {
                self.restore_published_state(published);
                self.memory_budget
                    .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
                return Err(HashLifeConversionError::Snapshot(error));
            }
            (Ok(result), None) => result,
        };
        let retained_after = wide_allocated_bytes(self.engine.allocated_bytes());
        if retained_after > self.limits.hard_memory_bytes {
            self.restore_published_state(published);
            self.memory_budget.sync_retained(retained_after);
            return Err(HashLifeConversionError::MemoryBudgetExceeded {
                retained_bytes: retained_after,
                candidate_bytes: 0,
                limit_bytes: self.limits.hard_memory_bytes,
            });
        }
        self.memory_budget.sync_retained(retained_after);
        self.current_root = Some(root);
        self.engine.record_retained_root(root);
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.current_generation = generation;
        self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
        self.checkpoint_level = None;
        self.root_is_centered = false;
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
        Ok(())
    }

    fn load_parsed_snapshot(
        &mut self,
        snapshot: super::super::snapshot::ParsedHashLifeSnapshot,
    ) -> Result<(), HashLifeConversionError> {
        let published = self.published_state();
        let retained_before = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget.sync_retained(retained_before);
        let candidate_bytes = snapshot.estimated_import_bytes();
        self.check_allocation_gate(HashLifeAllocationClass::SnapshotImport, candidate_bytes)?;
        checked_capacity::<u8>(candidate_bytes).map_err(|error| {
            HashLifeConversionError::AllocationFailed {
                requested_bytes: allocation_error_bytes(error, candidate_bytes),
            }
        })?;
        self.memory_budget
            .reserve_candidate(candidate_bytes)
            .map_err(|error| {
                conversion_budget_error(error, retained_before, candidate_bytes, self.limits)
            })?;
        self.ensure_active_run();
        self.engine
            .begin_allocation_transaction(self.limits.hard_memory_bytes);
        let imported = self.engine.import_snapshot(snapshot);
        let (root, origin_x, origin_y, generation) = match imported {
            Ok(imported) => imported,
            Err(error) => {
                self.memory_budget.release_candidate(candidate_bytes);
                self.memory_budget
                    .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
                self.restore_published_state(published);
                if let Some(failure) = self.engine.take_allocation_failure() {
                    self.engine.clear_transient_state(false);
                    return Err(conversion_engine_failure(failure));
                }
                if let Some(requested_bytes) = error.allocation_bytes() {
                    return Err(HashLifeConversionError::AllocationFailed { requested_bytes });
                }
                return Err(HashLifeConversionError::Snapshot(error));
            }
        };
        if let Some(failure) = self.engine.take_allocation_failure() {
            self.memory_budget.release_candidate(candidate_bytes);
            self.memory_budget
                .sync_retained(wide_allocated_bytes(self.engine.allocated_bytes()));
            self.restore_published_state(published);
            self.engine.clear_transient_state(false);
            return Err(conversion_engine_failure(failure));
        }
        let retained_after = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget
            .commit_replacement(retained_before, retained_after, candidate_bytes);
        if retained_after > self.limits.hard_memory_bytes {
            self.restore_published_state(published);
            return Err(HashLifeConversionError::MemoryBudgetExceeded {
                retained_bytes: retained_after,
                candidate_bytes,
                limit_bytes: self.limits.hard_memory_bytes,
            });
        }
        self.current_root = Some(root);
        self.engine.record_retained_root(root);
        self.current_origin_x = origin_x;
        self.current_origin_y = origin_y;
        self.current_generation = generation;
        self.checkpoint_epoch = self.checkpoint_epoch.wrapping_add(1);
        self.checkpoint_level = None;
        self.root_is_centered = false;
        self.sampled_bounds = None;
        self.sampled_checkpoint = None;
        Ok(())
    }

    pub(crate) fn try_extract_grid_for_conversion(
        &mut self,
        policy: GridExtractionPolicy,
    ) -> Result<BitGrid, HashLifeMaterializationError> {
        let retained = wide_allocated_bytes(self.engine.allocated_bytes());
        self.memory_budget.sync_retained(retained);
        let candidate_bytes = self
            .population_count()
            .map(PopulationCount::lower_bound)
            .unwrap_or(0)
            .saturating_mul(32)
            .max(1_024);
        self.check_allocation_gate(HashLifeAllocationClass::Materialize, candidate_bytes)
            .map_err(HashLifeMaterializationError::Conversion)?;
        checked_capacity::<u8>(candidate_bytes).map_err(|error| {
            HashLifeMaterializationError::Conversion(HashLifeConversionError::AllocationFailed {
                requested_bytes: allocation_error_bytes(error, candidate_bytes),
            })
        })?;
        self.memory_budget
            .reserve_candidate(candidate_bytes)
            .map_err(|error| {
                HashLifeMaterializationError::Conversion(conversion_budget_error(
                    error,
                    retained,
                    candidate_bytes,
                    self.limits,
                ))
            })?;
        let candidate = match self.extract_grid(policy) {
            Ok(candidate) => candidate,
            Err(error) => {
                self.memory_budget.release_candidate(candidate_bytes);
                return Err(HashLifeMaterializationError::Extraction(error));
            }
        };
        self.memory_budget.release_candidate(candidate_bytes);
        let actual_candidate = wide_allocated_bytes(candidate.allocated_bytes());
        if retained.saturating_add(actual_candidate) > self.limits.hard_memory_bytes {
            return Err(HashLifeMaterializationError::Conversion(
                HashLifeConversionError::MemoryBudgetExceeded {
                    retained_bytes: retained,
                    candidate_bytes: actual_candidate,
                    limit_bytes: self.limits.hard_memory_bytes,
                },
            ));
        }
        Ok(candidate)
    }
}

fn allocation_error_bytes(error: AllocationBoundaryError, fallback: u128) -> u128 {
    match error {
        AllocationBoundaryError::BudgetExceeded { requested, .. } => requested,
        AllocationBoundaryError::ByteCountOverflow | AllocationBoundaryError::CapacityOverflow => {
            fallback
        }
    }
}

fn conversion_budget_error(
    error: AllocationBoundaryError,
    retained_bytes: u128,
    candidate_bytes: u128,
    limits: HashLifeLimits,
) -> HashLifeConversionError {
    match error {
        AllocationBoundaryError::BudgetExceeded { .. } => {
            HashLifeConversionError::MemoryBudgetExceeded {
                retained_bytes,
                candidate_bytes,
                limit_bytes: limits.hard_memory_bytes,
            }
        }
        AllocationBoundaryError::ByteCountOverflow | AllocationBoundaryError::CapacityOverflow => {
            HashLifeConversionError::AllocationFailed {
                requested_bytes: candidate_bytes,
            }
        }
    }
}

fn conversion_engine_failure(failure: EngineAllocationFailure) -> HashLifeConversionError {
    match failure {
        EngineAllocationFailure::Cancelled => HashLifeConversionError::Cancelled,
        EngineAllocationFailure::Allocation { requested_bytes } => {
            HashLifeConversionError::AllocationFailed { requested_bytes }
        }
        EngineAllocationFailure::NodeIdExhausted => HashLifeConversionError::NodeIdExhausted,
        EngineAllocationFailure::CanonicalReferenceExhausted => {
            HashLifeConversionError::CanonicalReferenceExhausted
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BitGrid, Coord, HashLifeAdvanceError, HashLifeAllocationClass, HashLifeAllocationFailure,
        HashLifeConversionError, HashLifeSession, NodeId, RequiredExt,
    };
    use crate::RequiredErrorExt;

    #[test]
    fn shared_dag_snapshot_preserves_each_physical_frame_and_evolution() {
        use crate::bitgrid::BitGrid;
        use crate::symmetry::D4Symmetry;

        // The source-coordinate table is independent of the engine's D4 code.
        let source_at = |symmetry: D4Symmetry, x: usize, y: usize| match symmetry {
            D4Symmetry::Identity => (x, y),
            D4Symmetry::Rotate90 => (7 - y, x),
            D4Symmetry::Rotate180 => (7 - x, 7 - y),
            D4Symmetry::Rotate270 => (y, 7 - x),
            D4Symmetry::MirrorX => (7 - x, y),
            D4Symmetry::MirrorXRotate90 => (7 - y, 7 - x),
            D4Symmetry::MirrorXRotate180 => (x, 7 - y),
            D4Symmetry::MirrorXRotate270 => (y, x),
        };
        let asymmetric = (1_u64 << 9) | (1 << 10) | (1 << 18) | (1 << 34) | (1 << 45);
        let symmetric = (1_u64 << 27) | (1 << 28) | (1 << 35) | (1 << 36);
        for bits in [asymmetric, symmetric] {
            for (frame, symmetry) in D4Symmetry::ALL.into_iter().enumerate() {
                let mut source = HashLifeSession::new();
                let tile = crate::hashlife::scheduler::packed_parent::tile_node(
                    &mut source.engine,
                    bits,
                    8,
                );
                let tile = source.engine.transform_node(tile, symmetry);
                let root = source.engine.join(tile, tile, tile, tile);
                source.current_root = Some(root);
                source.current_origin_x = -19;
                source.current_origin_y = 23;
                source.engine.record_retained_root(root);
                let mut cells = Vec::new();
                for y in 0..16 {
                    for x in 0..16 {
                        let (sx, sy) = source_at(symmetry, x % 8, y % 8);
                        if bits & (1_u64 << (sy * 8 + sx)) != 0 {
                            cells.push((
                                i64::try_from(x).or_invariant("fixture x") - 19,
                                i64::try_from(y).or_invariant("fixture y") + 23,
                            ));
                        }
                    }
                }
                let expected = BitGrid::from_cells(&cells);
                assert_eq!(
                    source.sample_grid().or_invariant("source samples"),
                    expected,
                    "physical source frame {frame}"
                );
                let snapshot = source
                    .export_snapshot_owned()
                    .or_invariant("snapshot exports")
                    .or_invariant("fixture snapshot exists");
                let mut restored = HashLifeSession::new();
                restored
                    .load_snapshot_owned(&snapshot)
                    .or_invariant("snapshot imports");
                assert_eq!(
                    restored.sample_grid().or_invariant("restored samples"),
                    expected,
                    "snapshot physical frame {frame}"
                );
                restored.advance_root(2).or_invariant("two ticks advance");
                let expected = crate::life::step_grid(&crate::life::step_grid(&expected));
                assert_eq!(
                    restored.sample_grid().or_invariant("advanced samples"),
                    expected,
                    "snapshot evolution frame {frame}"
                );
            }
        }
    }

    #[test]
    fn fixed_v1_snapshot_reconstructs_all_child_frames() {
        use crate::bitgrid::BitGrid;

        // Fixed wire records are deliberately not generated by the current writer.
        for (children, expected) in [
            ("N0@0 N0@1 N0@2 N0@3", [(0, 0), (2, 1), (1, 3), (3, 2)]),
            ("N0@4 N0@5 N0@6 N0@7", [(1, 0), (3, 1), (0, 3), (2, 2)]),
        ] {
            let snapshot = format!(
                "# hashlife-snapshot v1\ngeneration 7\norigin 0 0\nroot N1@0\nnodes 2\nnode 1 L@0 D@0 D@0 D@0\nnode 2 {children}\n"
            );
            let mut session = HashLifeSession::new();
            session
                .load_snapshot_string(&snapshot)
                .or_invariant("v1 snapshot imports");
            assert_eq!(session.generation(), 7);
            assert_eq!(
                session.sample_grid().or_invariant("v1 snapshot samples"),
                BitGrid::from_cells(&expected)
            );
        }
    }

    #[test]
    fn h2_snapshot_round_trip_recomputes_facts_and_preserves_alignment() {
        let mut source = HashLifeSession::new();
        source.engine.future_state.experimental.h2_empty_guard = true;
        let word = (1 << 18) | (1 << 27) | (1 << 36);
        let tile =
            crate::hashlife::scheduler::packed_parent::tile_node(&mut source.engine, word, 8);
        let empty = source.engine.empty(3);
        // Span both outer quadrants. The session's centered expansion then
        // shifts by whole 8-cell tiles and preserves the certified alignment.
        let root = source.engine.join(tile, empty, empty, tile);
        source.current_root = Some(root);
        source.current_origin_x = -17;
        source.current_origin_y = 23;
        source.engine.record_retained_root(root);
        let original = source.sample_grid().or_invariant("fixture samples");
        let expected = crate::life::step_grid(&crate::life::step_grid(&original));
        let snapshot = source
            .export_snapshot_owned()
            .or_invariant("snapshot exports")
            .or_invariant("loaded state has a snapshot");

        let mut restored = HashLifeSession::new();
        restored.engine.future_state.experimental.h2_empty_guard = true;
        restored
            .load_snapshot_owned(&snapshot)
            .or_invariant("snapshot loads");
        assert_eq!(
            restored
                .sample_grid()
                .or_invariant("restored state samples"),
            original
        );
        let restored_root = restored.current_root.or_invariant("snapshot has a root");
        assert!(restored.engine.h2_empty_certified(restored_root));
        let hits = restored.engine.stats.scheduler.h2_guard.hits;
        restored.advance_root(2).or_invariant("two ticks advance");
        assert!(restored.engine.stats.scheduler.h2_guard.hits > hits);
        assert_eq!(
            restored
                .sample_grid()
                .or_invariant("advanced state samples"),
            expected
        );
    }

    #[test]
    fn unrepresentable_full_coordinate_span_fails_without_replacing_authoritative_state() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0)]))
            .or_invariant("baseline grid should load");
        let before = session
            .export_snapshot_owned()
            .or_invariant("baseline snapshot should export");

        let extreme = BitGrid::from_cells(&[(Coord::MIN, 0), (Coord::MAX, 0)]);
        let error = session
            .try_load_grid(&extreme)
            .error_or_invariant("full coordinate span should fail typed conversion");
        assert!(
            matches!(
                error,
                HashLifeConversionError::CoordinateRangeExceeded { .. }
            ),
            "full coordinate span returned wrong error: {error:?}"
        );
        assert_eq!(session.generation(), 0, "failure changed generation");
        assert_eq!(
            session
                .export_snapshot_owned()
                .or_invariant("authoritative state should remain exportable"),
            before,
            "failure replaced authoritative root"
        );
    }

    #[test]
    fn recursive_node_growth_failure_returns_typed_zero_progress_and_preserves_root() {
        let mut session = HashLifeSession::new();
        session
            .try_load_grid(&BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]))
            .or_invariant("blinker should load");
        let before = session
            .export_snapshot_owned()
            .or_invariant("baseline snapshot should export");
        session.configure_allocation_failure(Some(HashLifeAllocationFailure {
            class: HashLifeAllocationClass::ArenaGrowth,
            ordinal: 1,
        }));

        let error = session
            .advance_root(1)
            .error_or_invariant("full mandatory arena should reject recursive growth");

        assert!(
            matches!(
                error,
                HashLifeAdvanceError::AllocationFailed {
                    completed_generations: 0,
                    reached_generation: 0,
                    ..
                }
            ),
            "recursive allocation failure returned wrong progress: {error:?}"
        );
        assert_eq!(session.generation(), 0);
        assert_eq!(
            session
                .export_snapshot_owned()
                .or_invariant("failed session should remain exportable"),
            before,
            "failed recursive growth replaced the authoritative root"
        );
    }

    #[test]
    fn grid_conversion_reports_node_id_exhaustion_without_using_the_remap_sentinel() {
        let mut session = HashLifeSession::with_id_capacity_headroom(0, usize::MAX);
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]);

        let error = session
            .try_load_grid(&grid)
            .error_or_invariant("bounded node-ID space should reject new nodes");

        assert_eq!(error, HashLifeConversionError::NodeIdExhausted);
        assert!(!session.is_loaded(), "failed conversion published a root");
        assert!(
            session.engine.node_columns.remap(NodeId::MAX).is_none(),
            "reserved remap sentinel became a valid node ID"
        );
    }

    #[test]
    fn grid_conversion_reports_canonical_reference_exhaustion() {
        let mut session = HashLifeSession::with_id_capacity_headroom(usize::MAX, 0);
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]);

        let error = session
            .try_load_grid(&grid)
            .error_or_invariant("bounded canonical-reference space should reject new shapes");

        assert_eq!(error, HashLifeConversionError::CanonicalReferenceExhausted);
        assert!(!session.is_loaded(), "failed conversion published a root");
    }

    #[test]
    fn advancement_reports_node_id_exhaustion_with_zero_uncommitted_progress() {
        let grid = BitGrid::from_cells(&[(0, 0), (1, 0), (2, 0)]);
        let (session, error) = (0..512)
            .find_map(|node_headroom| {
                let mut session =
                    HashLifeSession::with_id_capacity_headroom(node_headroom, usize::MAX);
                session.try_load_grid(&grid).ok()?;
                let error = session.advance_root(1).err()?;
                matches!(error, HashLifeAdvanceError::NodeIdExhausted { .. })
                    .then_some((session, error))
            })
            .or_invariant("bounded ID probe should reach advancement exhaustion");

        assert_eq!(
            error,
            HashLifeAdvanceError::NodeIdExhausted {
                starting_generation: 0,
                requested_delta: 1,
                completed_generations: 0,
                reached_generation: 0,
            }
        );
        assert_eq!(session.generation(), 0, "failed segment committed progress");
    }
}
