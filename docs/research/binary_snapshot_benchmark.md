# Binary snapshot comparison

A binary snapshot keeps shared Life regions compressed. These preliminary measurements compare it directly with the existing text DAG snapshot, not with expanded coordinate text. The format was opt-in when these measurements were taken.

On Apple Silicon, at worktree digest `3839a81858182a4a562351a726a87d8dd07d074c7afae1d9c1c4324ff880cbd6` on `b35bad5`, the release test used one excluded warmup and seven alternating in-process pairs. Times are medians; the engine-scoped peak excludes the output byte buffer and is not process RSS. Raw logs are kept under `target/future-measurements/leased-20261211-032820-30629/` in the measurement checkout.

| Family | Text / binary bytes | Text / binary write µs | Text / binary read µs | Text / binary scoped peak bytes |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 1035 / 61 | 44.500 / 0.709 | 11.041 / 5.542 | 334500 / 319772 |
| Shared | 683 / 500 | 60.542 / 58.750 | 19.875 / 16.666 | 341840 / 340644 |
| Dense | 680 / 482 | 193.334 / 194.500 | 134.250 / 132.666 | 418548 / 415412 |
| Sparse | 2371 / 1351 | 337.917 / 303.625 | 130.875 / 125.375 | 587248 / 525076 |

This is an in-memory codec comparison, not a public disk-path or responsiveness qualification. It does not establish disk-path responsiveness or peak process memory. Reproduce with `cargo test --locked --release --lib binary_benchmark_against_text_dag -- --ignored --nocapture` under the shared host validation lease.

## Public disk measurements

A separate native Apple Silicon run measured atomic headless CLI exports and
one-frame open/render operations through the Rust watchdog. Each family used
one excluded warmup and seven alternating fresh-process pairs. All exported
states matched the independently decoded fixture cells and all paired state
digests matched. The ratios below are median paired binary/text elapsed times.

| Fixture | Text bytes | Binary bytes | Export ratio | Open/render ratio |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 250 | 61 | 0.997 | 1.011 |
| Shared gliders | 832 | 507 | 0.986 | 0.966 |
| Dense | 856 | 509 | 1.002 | 1.004 |
| Far sparse | 2,443 | 1,377 | 1.155 | 1.013 |

The far-sparse export regression leaves binary writes opt-in. This run
recorded child process RSS alongside time. The earlier in-memory comparison
reports tracked engine storage. Local raw samples, digests, and source and
executable pins are under
`target/future-measurements/binary-disk-fixtures/`.
