# Benchmark materials

Run benchmark commands from the repository root. Portable workload inputs
live in `fixtures/`; reusable registration and qualification policies live
in `policies/`. The `drivers/` package contains the runners, and `tests/`
checks their gates without running performance workloads.

For example, use `python3 -B -m benchmarks.drivers.hashlife_promotion --help`
or `python3 -B -m unittest discover -s benchmarks/tests`. The former direct
script paths still launch the same drivers. They also resolve old root-level
fixture and policy input paths; outputs are never redirected.

Machine-specific registrations, raw results and logs belong under the
ignored `evidence/` directory, not in this tree. See the
[qualification guide](../docs/future-recurrence.md) for the applicable
workloads, controls and limits before measuring a candidate.
