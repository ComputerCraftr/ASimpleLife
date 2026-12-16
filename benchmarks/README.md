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

The supervised short-continuation evaluation is available through
`python3 -B -m benchmarks.drivers.hashlife_short_promotion --help`. Its `plan`
command creates a new plan from five distinct seeds; `build` creates the four
stock, candidate, stock-audit, and candidate-audit binaries and the watchdog
from one clean revision. `register` pins their build manifest and the plan. The
`run --case NAME` command measures one registered case through the supervisor.
Run it once for each planned case, then use `finish` to recheck all evidence,
including dispatch, allocation, memory, scalar outputs and paired timings. Its
result covers timing and memory; source proof, cancellation, and platform checks
remain separate.
After the continuation becomes default, the version 2 registration builds stock
with `--no-default-features` and the remaining default roots explicitly enabled.
It checks Cargo’s resolved feature sets to reject mislabeled arms. Version 1
receipts retain their original build semantics at their registered revision.
Keep the resulting machine-local registration and evidence in ignored storage.
