//! Counts the instructions of each workload under Valgrind.
//!
//! Run on Linux with `cargo bench --bench instructions`.

mod workloads;

use formulars::{BuiltFormulas, ColumnSelection, parse};
use gungraun::prelude::*;
use gungraun::{Callgrind, EventKind};
use polars_async::executor::ALLOW_RAYON_THREADS;
use std::hint::black_box;
use std::mem::forget;
use workloads::sample_data;

const ROWS: usize = 100_000;

/// `fit` and `transform` leave building the columns to `design`
fn build_designs(models: &BuiltFormulas) {
    for model in models {
        black_box(model.design().unwrap());
    }
}

/// The measured part of a benchmark. Everything before it is setup.
type Run = Box<dyn FnOnce()>;

fn prepare_parse_and_fit(formula: &'static str) -> Run {
    // Callgrind only counts the thread that runs the benchmark, so Polars has to stay on it
    ALLOW_RAYON_THREADS.set(false);
    let data = sample_data(ROWS).unwrap();
    // The first run also initialises Polars, which isn't part of the workload
    build_designs(
        &parse(formula)
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap(),
    );
    Box::new(move || {
        let fitted = parse(black_box(formula))
            .unwrap()
            .fit(black_box(&data), ColumnSelection::FullRank)
            .unwrap();
        build_designs(&fitted);
        // Dropping the result and the data isn't part of the workload
        forget(black_box((fitted, data)));
    })
}

fn prepare_transform(formula: &'static str) -> Run {
    ALLOW_RAYON_THREADS.set(false);
    let data = sample_data(ROWS).unwrap();
    let fitted = parse(formula)
        .unwrap()
        .fit(&data, ColumnSelection::FullRank)
        .unwrap();
    build_designs(&fitted.transform(&data).unwrap());
    Box::new(move || {
        let transformed = black_box(&fitted).transform(black_box(&data)).unwrap();
        build_designs(&transformed);
        forget(black_box((transformed, fitted, data)));
    })
}

// Results are compared by name, so a name should always stand for the same formula
#[library_benchmark(setup = prepare_parse_and_fit)]
#[bench::numeric_interaction("y ~ a*b")]
#[bench::expressions("y ~ log(a) + sqrt(b)")]
#[bench::raw_polynomial("y ~ poly(a, degree=3, raw=true)")]
#[bench::orthogonal_polynomial("y ~ poly(a, degree=3)")]
#[bench::categorical("y ~ C(g1)")]
#[bench::categorical_native("y ~ C(g_cat)")]
#[bench::categorical_year("y ~ C(year)")]
#[bench::integer("y ~ a | g1")]
#[bench::integer_native("y ~ a | g_cat")]
#[bench::numeric_by_categorical("y ~ a:C(g1)")]
#[bench::categorical_by_categorical("y ~ C(g1):C(year)")]
#[bench::fixed_effects("y ~ a*b + log(a) | firm + year:g1")]
#[bench::mixed_interactions("y ~ a*b*C(g1)*C(g2)")]
#[bench::many_levels("y ~ C(a)*C(year)")]
fn parse_and_fit(run: Run) {
    run();
}

#[library_benchmark(setup = prepare_transform)]
#[bench::numeric_interaction("y ~ a*b")]
#[bench::expressions("y ~ log(a) + sqrt(b)")]
#[bench::raw_polynomial("y ~ poly(a, degree=3, raw=true)")]
#[bench::orthogonal_polynomial("y ~ poly(a, degree=3)")]
#[bench::categorical("y ~ C(g1)")]
#[bench::categorical_native("y ~ C(g_cat)")]
#[bench::categorical_year("y ~ C(year)")]
#[bench::integer("y ~ a | g1")]
#[bench::integer_native("y ~ a | g_cat")]
#[bench::numeric_by_categorical("y ~ a:C(g1)")]
#[bench::categorical_by_categorical("y ~ C(g1):C(year)")]
#[bench::fixed_effects("y ~ a*b + log(a) | firm + year:g1")]
#[bench::mixed_interactions("y ~ a*b*C(g1)*C(g2)")]
#[bench::many_levels("y ~ C(a)*C(year)")]
fn transform(run: Run) {
    run();
}

library_benchmark_group!(name = formulas, benchmarks = [parse_and_fit, transform]);

main!(
    config = LibraryBenchmarkConfig::default()
        .env("POLARS_MAX_THREADS", "1")
        .tool(Callgrind::with_args(["--cache-sim=no"]).format([EventKind::Ir])),
    library_benchmark_groups = formulas
);
