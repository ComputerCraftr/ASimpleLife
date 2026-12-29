# Documentation

Choose a guide for the task you want to do.

## Use ASimpleLife

- The [user guide](using-asimplelife.md) covers run modes, controls,
  classification, formats and resource limits.
- The [Brainfuck tools guide](brainfuck.md) explains program inspection,
  C emission and physical Life boards. Follow the
  [QFT CPU walkthrough](bf-qftasm.md) for a concrete run.

## Architecture and proofs

- [HashLife behavior](future-recurrence.md) describes defaults, recurrence,
  caches and experimental queries.
- [Reserved steps](reserved-step.md) explains bounded work and pressure controls.
- [Portable kernels](portable-hashlife-kernels.md) covers backend selection and
  comparisons.
- The [proof guide](../proofs/README.md) describes source-linked Isabelle
  obligations and their limits.
- [Binary snapshots](research/binary_snapshot_format.md) and the
  [bounded shared miter](research/bounded-shared-miter.md) cover format and proof
  design.

## Develop and validate

- [Contributing](../CONTRIBUTING.md) covers local checks, source policy and
  commits.
- The [test build inventory](test-build-inventory.md) lists CI configurations
  and platform-specific coverage.
- [Generated-C tests](generated-c-tests.md) and
  [source-check boundaries](source-check-boundaries.md) explain how checks work
  and what they establish.
- The [dependency refresh record](dependency-upgrade-status.md) provides
  historical context. Use the current manifest and lockfile for current versions.
