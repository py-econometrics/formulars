use polars::prelude::*;

/// Deterministic mixed inputs
pub fn sample_data(rows: usize) -> PolarsResult<DataFrame> {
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
