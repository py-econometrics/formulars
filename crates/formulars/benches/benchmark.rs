//! Run with `cargo bench --bench benchmark -- [rows] [samples]`.

mod results;
mod workloads;

use formulars::{BuiltFormulas, ColumnSelection, Role, parse};
use results::{ModelShape, Operation, Output, Results, Sample};
use std::env;
use std::hint::black_box;
use std::time::Instant;
use workloads::sample_data;

fn measure_samples(
    formula: &str,
    operation: Operation,
    samples: usize,
    mut run: impl FnMut() -> BuiltFormulas,
) -> Vec<Sample> {
    drop(black_box(run())); // One unreported warm-up.
    (0..samples)
        .map(|sample| {
            let start = Instant::now();
            let output = black_box(run());
            for model in &output {
                black_box(model.design().expect("valid design"));
            }
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            // Inspect and drop the output after timing.
            Sample {
                formula: formula.to_owned(),
                operation,
                sample,
                iterations: 1,
                elapsed_ms,
                output: model_shapes(&output),
            }
        })
        .collect()
}

fn model_shapes(models: &BuiltFormulas) -> Output {
    Output::Fitted {
        models: models
            .iter()
            .map(|model| ModelShape {
                left: model
                    .select(&[Role::Dependent])
                    .expect("benchmark has a dependent expression")
                    .design()
                    .expect("valid dependent design")
                    .shape(),
                right: model
                    .select(&[Role::Independent])
                    .expect("benchmark has an independent expression")
                    .design()
                    .expect("valid independent design")
                    .shape(),
                fixed_effects: model
                    .select(&[Role::FixedEffect])
                    .ok()
                    .map(|model| model.design().expect("valid fixed-effect design").shape()),
            })
            .collect(),
    }
}

fn main() {
    let mut args = env::args().skip(1).filter(|arg| arg != "--bench");
    let rows = args.next().map_or(1_000_000, |arg| arg.parse().unwrap());
    let samples = args.next().map_or(10, |arg| arg.parse().unwrap());

    let data = sample_data(rows).unwrap();
    let mut results = Results {
        rows,
        threads: env::var("POLARS_MAX_THREADS").ok(),
        samples: Vec::new(),
    };
    for source in [
        "y ~ a*b",
        "y ~ log(a) + sqrt(b)",
        "y ~ poly(a, degree=3, raw=true)",
        "y ~ poly(a, degree=3)",
        "y ~ C(g1)",
        "y ~ C(g_cat)",
        "y ~ C(year)",
        "y ~ a | g1",
        "y ~ a | g_cat",
        "y ~ a:C(g1)",
        "y ~ C(g1):C(year)",
        "y ~ a*b + log(a) | firm + year:g1",
        "y ~ a*b*C(g1)*C(g2)",
        "y ~ C(a)*C(year)",
    ] {
        results.samples.extend(measure_samples(
            source,
            Operation::ParseAndFit,
            samples,
            || {
                parse(black_box(source))
                    .unwrap()
                    .fit(black_box(&data), ColumnSelection::FullRank)
                    .unwrap()
            },
        ));
        let fitted = parse(source)
            .unwrap()
            .fit(&data, ColumnSelection::FullRank)
            .unwrap();
        results.samples.extend(measure_samples(
            source,
            Operation::Transform,
            samples,
            || fitted.transform(black_box(&data)).unwrap(),
        ));
    }
    println!("{}", serde_json::to_string_pretty(&results).unwrap());
}
