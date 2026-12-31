//! `center(x)`, `scale(x)` and `standardize(x)`, which learn the mean (and standard deviation)
//! of `x` when fitting and reuse them when transforming new data.

use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::{ArgumentCount, TransformDefinition, TransformError};
use crate::fit::Definition;
use polars::prelude::{Column, DataFrame, DataType, IntoLazy, NULL, col, lit, when};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StandardizeDefinition {
    // The degrees of freedom that the standard deviation loses, `None` for `center(x)`
    ddof: Option<u8>,
}

impl StandardizeDefinition {
    /// `center(x)`: subtract the fitted mean.
    pub(crate) const CENTER: Self = Self { ddof: None };
    /// `scale(x)`: subtract the fitted mean and divide by the fitted sample
    /// standard deviation, as R's `scale()`.
    pub(crate) const SCALE: Self = Self { ddof: Some(1) };
    /// `standardize(x)`: subtract the fitted mean and divide by the fitted
    /// population standard deviation, as Patsy's `standardize()`.
    pub(crate) const STANDARDIZE: Self = Self { ddof: Some(0) };
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct StandardizeState {
    mean: f64,
    // `None` for `center(x)`
    deviation: Option<f64>,
}

impl TransformDefinition for StandardizeDefinition {
    fn name(&self) -> &'static str {
        match self.ddof {
            None => "center",
            Some(0) => "standardize",
            Some(_) => "scale",
        }
    }

    fn expands(&self) -> bool {
        false
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1)
    }
}

/// The input column, with a Boolean as 0/1
fn numeric_input(inputs: &PreparedInput) -> Result<Column, TransformError> {
    let (field, input) = inputs.single()?;
    validate_numeric_field(field)?;
    Ok(if input.dtype().is_bool() {
        input.cast(&DataType::Float64)?
    } else {
        input.clone()
    })
}

impl Definition<StandardizeState> for StandardizeDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, inputs: &PreparedInput) -> Result<StandardizeState, TransformError> {
        let input = numeric_input(inputs)?;
        // Skip non-finite values
        let input = input.as_materialized_series();
        let values = input.filter(&input.is_finite()?)?;
        let mean = values.mean().ok_or_else(|| {
            TransformError::NumericalError("no finite values to compute the mean of".into())
        })?;
        if !mean.is_finite() {
            return Err(TransformError::NumericalError(
                "the mean must be finite".into(),
            ));
        }
        let deviation = if let Some(ddof) = self.ddof {
            // Constant columns may end up with non-zero deviation due to rounding
            if values.min_reduce()? == values.max_reduce()? {
                return Err(TransformError::NumericalError(
                    "the input is constant".into(),
                ));
            }
            let deviation = values
                .std(ddof)
                .filter(|deviation| deviation.is_finite() && *deviation > 0.0)
                .ok_or_else(|| {
                    TransformError::NumericalError(
                        "the standard deviation must be positive and finite".into(),
                    )
                })?;
            Some(deviation)
        } else {
            None
        };
        Ok(StandardizeState { mean, deviation })
    }

    fn transform(
        &self,
        state: &StandardizeState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let input = numeric_input(inputs)?;
        // Non-finite values become missing
        let column = col(input.name().clone());
        let finite = when(column.clone().is_finite())
            .then(column)
            .otherwise(lit(NULL));
        let centered = finite - lit(state.mean);
        let expression = match state.deviation {
            Some(deviation) => centered / lit(deviation),
            None => centered,
        }
        .alias(output_column_name(0));
        let output = input.into_frame().lazy().select([expression]).collect()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, ModelError};
    use polars::prelude::{DataFrame, DataType, df};

    /// The columns of `source` for `input`, after fitting it on `training`
    fn columns(
        source: &str,
        training: &DataFrame,
        input: &DataFrame,
    ) -> Result<Vec<Vec<Option<f64>>>, ModelError> {
        let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
        let models = models
            .fit(training, ColumnSelection::All)?
            .transform(input)?;
        let frame = models.iter().next().unwrap().design().unwrap();
        let columns = frame.columns().iter();
        Ok(columns
            .map(|column| column.f64().unwrap().iter().collect())
            .collect())
    }

    #[test]
    fn statistics_are_learned_once_and_reused() {
        let training = df!("x" => [1.0, 3.0, 5.0]).unwrap();
        let input = df!("x" => [1.0, 7.0]).unwrap();
        let population = (8.0_f64 / 3.0).sqrt();
        for (source, expected) in [
            ("center(x)", [-2.0, 4.0]),
            ("scale(x)", [-1.0, 2.0]),
            ("standardize(x)", [-2.0 / population, 4.0 / population]),
        ] {
            let columns = columns(source, &training, &input).unwrap();
            assert_eq!(columns, [expected.map(Some)], "{source}");
        }
    }

    #[test]
    fn nonfinite_values_are_skipped_and_missing() {
        let data = df!("x" => [1.0, 0.0, 3.0, 1.0, 5.0], "z" => [1.0, 0.0, 1.0, 0.0, 1.0]).unwrap();
        for (source, bound) in [("center(div(x, z))", 2.0), ("scale(div(x, z))", 1.0)] {
            let expected = [Some(-bound), None, Some(0.0), None, Some(bound)];
            assert_eq!(
                columns(source, &data, &data).unwrap(),
                [expected],
                "{source}"
            );
        }
    }

    #[test]
    fn center_accepts_a_constant_column() {
        let data = df!("x" => [2.0, 2.0]).unwrap();
        let columns = columns("center(x)", &data, &data).unwrap();
        assert_eq!(columns, [[Some(0.0), Some(0.0)]]);
    }

    #[test]
    fn float32_is_kept() {
        let data = df!("x" => [1.0_f32, 3.0]).unwrap();
        for source in ["center(x)", "scale(x)"] {
            let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
            let models = models.fit(&data, ColumnSelection::All).unwrap();
            let frame = models.iter().next().unwrap().design().unwrap();
            assert_eq!(frame[0].dtype(), &DataType::Float32, "{source}");
        }
    }

    #[test]
    fn inputs_without_finite_values_are_rejected() {
        let data = df!("x" => [f64::NAN]).unwrap();
        for source in ["center(x)", "scale(x)"] {
            assert!(columns(source, &data, &data).is_err(), "{source}");
        }
    }

    #[test]
    fn scale_rejects_inputs_without_a_usable_deviation() {
        for values in [
            // The computed deviation is about 1.7e-17, not zero
            [0.1, 0.1, 0.1],
            [f64::MAX, f64::MAX, f64::MAX],
            [-f64::MAX, 0.0, f64::MAX],
            [1e-200, 2e-200, 3e-200],
        ] {
            let data = df!("x" => values).unwrap();
            assert!(columns("scale(x)", &data, &data).is_err(), "{values:?}");
        }
    }
}
