//! Counts the instructions of each workload under Valgrind.
//!
//! Run on Linux with `cargo bench --bench instructions`.

use formulars::{ColumnSelection, parse};
use gungraun::prelude::*;
use gungraun::{Callgrind, EventKind};
use polars::prelude::*;
use polars_async::executor::ALLOW_RAYON_THREADS;
use std::hint::black_box;
use std::mem::forget;

const ROWS: usize = 100_000;

/// Deterministic mixed inputs, the same as in `benchmark.rs`
fn sample_data(rows: usize) -> PolarsResult<DataFrame> {
    // Every tenth row is exceptional; each numeric exception occurs once per 40 rows.
    let numeric = |i: usize, value: f64| match i % 40 {
        9 => None,
        19 => Some(f64::NAN),
        29 => Some(f64::INFINITY),
        39 => Some(f64::NEG_INFINITY),
        _ => Some(value),
    };

    let mut data = df!(
        "y" => (0..rows).map(|i| numeric(i, i as f64)).collect::<Vec<_>>(),
        "a" => (0..rows).map(|i| numeric(i, 1.0 + (i % 100) as f64)).collect::<Vec<_>>(),
        "b" => (0..rows).map(|i| numeric(i, 1.0 + (i % 73) as f64)).collect::<Vec<_>>(),
        "g1" => (0..rows).map(|i| {
            if i % 10 == 9 {
                None
            } else if i % 2 == 0 {
                Some("first")
            } else {
                Some("second")
            }
        }).collect::<Vec<_>>(),
        "g2" => (0..rows).map(|i| ["low", "middle", "high"][i % 3]).collect::<Vec<_>>(),
        "firm" => (0..rows).map(|i| format!("firm_{}", i % 10_000)).collect::<Vec<_>>(),
        "year" => (0..rows).map(|i| 2000 + ((i / 10_000) % 20) as i32).collect::<Vec<_>>(),
    )?;
    let categorical = data
        .column("g1")?
        .cast(&DataType::from_categories(Categories::random(
            "formula-benchmarks".into(),
            CategoricalPhysical::U32,
        )))?
        .with_name("g_cat".into());
    data.with_column(categorical)?;
    Ok(data)
}

/// The measured part of a benchmark. Everything before it is setup.
type Run = Box<dyn FnOnce()>;

fn prepare_parse_and_fit(formula: &'static str) -> Run {
    // Callgrind only counts the thread that runs the benchmark, so Polars has to stay on it
    ALLOW_RAYON_THREADS.set(false);
    let data = sample_data(ROWS).unwrap();
    // The first run also initialises Polars, which isn't part of the workload
    drop(
        parse(formula)
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap(),
    );
    Box::new(move || {
        let fitted = parse(black_box(formula))
            .unwrap()
            .fit(black_box(&data), ColumnSelection::FullRank)
            .unwrap();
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
    drop(fitted.transform(&data).unwrap());
    Box::new(move || {
        let transformed = black_box(&fitted).transform(black_box(&data)).unwrap();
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
