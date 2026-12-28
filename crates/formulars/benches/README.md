# Benchmarks

There are two benchmarks with the same workloads:

- `instructions` counts CPU instructions. CI uses it to compare pull requests.
- `benchmark` measures time. Run it on a quiet machine.

## Instruction counts

[Gungraun](https://github.com/gungraun/gungraun) runs each workload once under
Valgrind and counts its instructions. Unlike time, the counts hardly depend on the
machine or on what else runs on it. They don't include work inside the operating
system, such as page faults, so measure the time of changes that mainly affect memory.

Running it needs Linux, Valgrind and the `gungraun-runner` that matches the version of
`gungraun` in `Cargo.lock`:

```sh
cargo install --locked gungraun-runner@0.20.2
cargo bench --locked --bench instructions -- --save-baseline=base
# Change something
cargo bench --locked --bench instructions -- --baseline=base
```

Callgrind only counts the thread that runs the benchmark. The setup therefore tells
Polars not to use its thread pool. Creating the data, fitting the model for `transform`,
one warm-up run and dropping the results aren't counted.

The Benchmarks workflow compares each pull request's merge commit with its exact base
(the merge commit's first parent) and fails if a workload needs over 2% more
instructions. Manual runs accept any two revisions. Choose the same revision twice for a
control run. If the base doesn't have this benchmark, or uses another version of
Gungraun, the workflow only reports the candidate.

Results are compared by name. Give a workload a new name when its formula changes.

## Time

The arguments are the number of rows and of measured samples (defaults: 1000000 and 10).
The result is JSON with the raw samples in milliseconds, the output shapes and the
configuration. This prints the mean of each workload:

```sh
POLARS_MAX_THREADS=1 cargo bench --locked --bench benchmark -- 1000000 10 > /tmp/bench.json
jq -r '.samples | group_by([.formula, .operation])[]
  | [.[0].formula, .[0].operation, (map(.elapsed_ms) | add / length)] | @tsv' /tmp/bench.json
```

Creating the data, one warm-up run, inspecting the output and dropping the results
aren't timed. `transform` reuses a model that was fitted before.

## Workloads

Each formula is measured for parsing plus fitting, and for transforming with a fitted
model. Both include building the design matrix. 90% of the rows are fully finite. The
others contain nulls, NaN or infinities.

- `categorical` applies `C` to a string column, `integer` encodes it as a fixed effect.
  Their `_native` counterparts use a categorical copy of the same column, because that
  takes a different code path. The copy is made during setup.
- `mixed_interactions` expands to every interaction of two numeric and two categorical
  columns, so its terms share categorical and numeric parts.
- `many_levels` interacts 90 values with up to 20 years. Selecting linearly independent
  columns takes a large part of fitting it.
- `fixed_effects` combines numeric controls, their interaction and a log transform with
  firm and year-by-group fixed effects. There are up to 10,000 firms and 20 years.
- The two polynomial workloads produce null rows for nulls, NaN and infinities. They
  need at least four distinct finite values.
