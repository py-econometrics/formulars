//! `bs(x)`, the B-spline basis of R's `splines::bs()`, which learns its knots from `x` when
//! fitting and reuses them when transforming new data.

use super::input::{PreparedInput, output_column_name, validate_numeric_field};
use super::render::render_scalar;
use super::{ArgumentCount, ParameterValue, TransformDefinition, TransformError, call_name};
use crate::fit::Definition;
use crate::formula::ComponentKey;
use polars::prelude::{
    AnyValue, ChunkCompareIneq, Column, DataFrame, DataType, Float64Chunked, IntoColumn,
    PlSmallStr, QuantileMethod, Scalar,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The treatment of values outside of the bounds
#[derive(Clone, Copy, Debug, PartialEq)]
enum Extrapolation {
    /// They are an error
    Raise,
    /// They count as the nearest bound
    Clip,
    /// They are missing
    Na,
    /// Every function of the basis is zero
    Zero,
    /// The polynomials next to the bounds continue
    Extend,
}

impl Extrapolation {
    const ALL: [Self; 5] = [Self::Raise, Self::Clip, Self::Na, Self::Zero, Self::Extend];

    fn name(self) -> &'static str {
        match self {
            Self::Raise => "raise",
            Self::Clip => "clip",
            Self::Na => "na",
            Self::Zero => "zero",
            Self::Extend => "extend",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SplineDefinition {
    /// The number of columns
    df: usize,
    /// The inner knots in ascending order, or `None` for quantiles of the training data
    knots: Option<Vec<f64>>,
    degree: usize,
    include_intercept: bool,
    /// The smallest value of the training data unless given
    lower_bound: Option<f64>,
    /// The largest value of the training data unless given
    upper_bound: Option<f64>,
    extrapolation: Extrapolation,
}

impl SplineDefinition {
    pub(crate) const DF_PARAMETER: &str = "df";
    pub(crate) const KNOTS_PARAMETER: &str = "knots";
    pub(crate) const DEGREE_PARAMETER: &str = "degree";
    pub(crate) const INTERCEPT_PARAMETER: &str = "include_intercept";
    pub(crate) const LOWER_PARAMETER: &str = "lower_bound";
    pub(crate) const UPPER_PARAMETER: &str = "upper_bound";
    pub(crate) const EXTRAPOLATION_PARAMETER: &str = "extrapolation";

    pub(crate) fn from_parameters(
        df: Option<ParameterValue>,
        knots: Option<ParameterValue>,
        degree: Option<ParameterValue>,
        include_intercept: Option<ParameterValue>,
        lower_bound: Option<ParameterValue>,
        upper_bound: Option<ParameterValue>,
        extrapolation: Option<ParameterValue>,
    ) -> Result<Self, TransformError> {
        let degree = count(Self::DEGREE_PARAMETER, degree)?.unwrap_or(3);
        let include_intercept = match include_intercept.as_ref().map(scalar) {
            None => false,
            Some(Some(AnyValue::Boolean(value))) => value,
            Some(_) => {
                return Err(TransformError::InvalidParameter(
                    "`include_intercept` must be a boolean".into(),
                ));
            }
        };
        let extrapolation = match &extrapolation {
            None => Extrapolation::Raise,
            Some(value) => Extrapolation::ALL
                .into_iter()
                .find(|mode| scalar(value) == Some(AnyValue::String(mode.name())))
                .ok_or_else(|| {
                    let names = Extrapolation::ALL.map(|mode| format!("'{}'", mode.name()));
                    TransformError::InvalidParameter(format!(
                        "`extrapolation` must be one of {}",
                        names.join(", "),
                    ))
                })?,
        };
        let minimum = degree + usize::from(include_intercept);
        let (df, knots) = match (df, knots) {
            (df, None) => (count(Self::DF_PARAMETER, df)?.unwrap_or(minimum), None),
            // An empty list is the default, so that both spellings are one term
            (None, Some(ParameterValue::List(knots))) if knots.is_empty() => (minimum, None),
            (None, Some(ParameterValue::List(knots))) => {
                let mut knots = knots
                    .into_iter()
                    .map(|knot| number(Self::KNOTS_PARAMETER, &ParameterValue::Scalar(knot)))
                    .collect::<Result<Vec<_>, _>>()?;
                knots.sort_by(f64::total_cmp);
                (minimum + knots.len(), Some(knots))
            }
            (None, Some(_)) => {
                return Err(TransformError::InvalidParameter(
                    "`knots` must be a list".into(),
                ));
            }
            (Some(_), Some(_)) => {
                return Err(TransformError::InvalidParameter(
                    "`df` and `knots` are mutually exclusive".into(),
                ));
            }
        };
        if df < minimum {
            return Err(TransformError::InvalidParameter(format!(
                "`df` must be at least {minimum}"
            )));
        }
        Ok(Self {
            df,
            knots,
            degree,
            include_intercept,
            lower_bound: lower_bound
                .map(|bound| number(Self::LOWER_PARAMETER, &bound))
                .transpose()?,
            upper_bound: upper_bound
                .map(|bound| number(Self::UPPER_PARAMETER, &bound))
                .transpose()?,
            extrapolation,
        })
    }

    /// The position of the first basis function that is a column
    fn first(&self) -> usize {
        usize::from(!self.include_intercept)
    }

    pub(super) fn components(&self) -> Vec<ComponentKey> {
        (self.first()..self.first() + self.df)
            .map(|position| ComponentKey::Scalar(Scalar::from(position as i64)))
            .collect()
    }
}

fn scalar(value: &ParameterValue) -> Option<AnyValue<'_>> {
    match value {
        ParameterValue::Scalar(value) => Some(value.as_any_value()),
        _ => None,
    }
}

fn count(name: &str, value: Option<ParameterValue>) -> Result<Option<usize>, TransformError> {
    match value.as_ref().map(scalar) {
        None => Ok(None),
        Some(Some(AnyValue::Int64(value @ 1..))) => Ok(Some(value as usize)),
        Some(_) => Err(TransformError::InvalidParameter(format!(
            "`{name}` must be a positive integer"
        ))),
    }
}

fn number(name: &str, value: &ParameterValue) -> Result<f64, TransformError> {
    match scalar(value) {
        // Not back to `i64`, which would turn 2^63 into `i64::MAX`
        Some(AnyValue::Int64(value)) if value as f64 as i128 != i128::from(value) => {
            Err(TransformError::InvalidParameter(format!(
                "`{name}` cannot be {value}, which has no exact floating-point value"
            )))
        }
        Some(AnyValue::Int64(value)) => Ok(value as f64),
        Some(AnyValue::Float64(value)) => Ok(value),
        _ => Err(TransformError::InvalidParameter(format!(
            "`{name}` must be a number"
        ))),
    }
}

/// Renders `value` as it is written in a formula
fn render_parameter(value: &ParameterValue) -> String {
    match value {
        ParameterValue::Scalar(value) if value.dtype().is_string() => {
            format!("'{}'", render_scalar(value))
        }
        ParameterValue::Scalar(value) => render_scalar(value),
        ParameterValue::List(values) => {
            let values = values.iter().map(render_scalar).collect::<Vec<_>>();
            format!("[{}]", values.join(", "))
        }
        ParameterValue::Map(_) => unreachable!("no parameter is a map"),
    }
}

impl TransformDefinition for SplineDefinition {
    fn name(&self) -> &'static str {
        "bs"
    }

    fn expands(&self) -> bool {
        true
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::Exactly(1)
    }

    fn parameters(&self) -> BTreeMap<&'static str, ParameterValue> {
        let knots = match &self.knots {
            None => (
                Self::DF_PARAMETER,
                ParameterValue::Scalar(Scalar::from(self.df as i64)),
            ),
            Some(knots) => (
                Self::KNOTS_PARAMETER,
                ParameterValue::List(knots.iter().copied().map(Scalar::from).collect()),
            ),
        };
        let mut parameters = BTreeMap::from([
            knots,
            (
                Self::DEGREE_PARAMETER,
                ParameterValue::Scalar(Scalar::from(self.degree as i64)),
            ),
            (
                Self::INTERCEPT_PARAMETER,
                ParameterValue::Scalar(Scalar::from(self.include_intercept)),
            ),
        ]);
        for (name, bound) in [
            (Self::LOWER_PARAMETER, self.lower_bound),
            (Self::UPPER_PARAMETER, self.upper_bound),
        ] {
            if let Some(bound) = bound {
                parameters.insert(name, ParameterValue::Scalar(Scalar::from(bound)));
            }
        }
        if self.extrapolation != Extrapolation::Raise {
            let name = PlSmallStr::from_static(self.extrapolation.name());
            let value = ParameterValue::Scalar(Scalar::from(name));
            parameters.insert(Self::EXTRAPOLATION_PARAMETER, value);
        }
        parameters
    }

    fn call_name(&self, arguments: &[&str]) -> PlSmallStr {
        let keywords = self
            .parameters()
            .iter()
            .map(|(name, value)| format!("{name}={}", render_parameter(value)))
            .collect::<Vec<_>>();
        let keywords = keywords.iter().map(String::as_str);
        call_name(self.name(), arguments.iter().copied().chain(keywords))
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct SplineState {
    /// The knots in ascending order, with each boundary repeated `degree + 1` times
    knots: Vec<f64>,
}

impl SplineState {
    /// Computes the `values.len()` basis functions that are not zero at `x`, and returns the
    /// position of the first one
    fn evaluate(&self, x: f64, values: &mut [f64]) -> usize {
        let knots = &self.knots;
        let degree = values.len() - 1;
        // The interval between two knots that holds `x` or is the nearest to it. The last one is
        // closed, so that it holds the upper bound even if it has no width because an inner knot
        // lies there too
        let next = knots
            .partition_point(|&knot| knot <= x.max(knots[0]))
            .min(knots.len() - values.len());

        // Cox-de Boor: the functions of each degree are weighted sums of those one degree lower
        values[0] = 1.0;
        for order in 1..=degree {
            let mut carried = 0.0;
            for index in 0..order {
                let (left, right) = (knots[next + index - order], knots[next + index]);
                if left == right {
                    // Without a width, the function keeps all of its weight
                    values[index] += carried;
                    carried = 0.0;
                    continue;
                }
                let scaled = values[index] / (right - left);
                values[index] = carried + (right - x) * scaled;
                carried = (x - left) * scaled;
            }
            values[order] = carried;
        }
        next - 1 - degree
    }
}

impl Definition<SplineState> for SplineDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, inputs: &PreparedInput) -> Result<SplineState, TransformError> {
        let (field, input) = inputs.single()?;
        validate_numeric_field(field)?;
        let input = input.as_materialized_series().cast(&DataType::Float64)?;
        let values = input.filter(&input.is_finite()?)?;
        let lower = self.lower_bound.or(values.min::<f64>()?);
        let upper = self.upper_bound.or(values.max::<f64>()?);
        let (Some(lower), Some(upper)) = (lower, upper) else {
            return Err(TransformError::NumericalError(
                "no finite values to place the knots at".into(),
            ));
        };
        if lower >= upper {
            return Err(TransformError::NumericalError(format!(
                "the input has no range between {lower} and {upper}"
            )));
        }

        // Values outside of the bounds do not move the quantiles
        let values = values.filter(&(values.gt_eq(lower)? & values.lt_eq(upper)?))?;

        let given = self.knots.as_deref().unwrap_or_default();
        if let Some(knot) = given.iter().find(|&&knot| knot < lower || knot > upper) {
            return Err(TransformError::InvalidParameter(format!(
                "the knot {knot} is outside of the bounds {lower} and {upper}"
            )));
        }

        // Zero if the knots are given
        let quantiles = self.df - self.degree - usize::from(self.include_intercept) - given.len();
        let mut knots = vec![lower; self.degree + 1];
        // R and Formulaic round the probabilities like this. Among tied values, the last digit can
        // decide whether a knot equals them or lies just above
        let step = 1.0 / (quantiles + 1) as f64;
        for index in 1..=quantiles {
            let probability = index as f64 * step;
            let knot = values.quantile_reduce(probability, QuantileMethod::Linear)?;
            knots.push(knot.as_any_value().extract().ok_or_else(|| {
                TransformError::NumericalError(format!("no values between {lower} and {upper}"))
            })?);
        }
        knots.extend(given);
        knots.resize(knots.len() + self.degree + 1, upper);
        // The basis divides by the distances between the knots
        let mut widths = knots.windows(2).map(|pair| pair[1] - pair[0]);
        if (upper - lower).is_infinite()
            || widths.any(|width| width > 0.0 && width.recip().is_infinite())
        {
            return Err(TransformError::NumericalError(
                "the knots are too far apart or too close together".into(),
            ));
        }
        Ok(SplineState { knots })
    }

    fn transform(
        &self,
        state: &SplineState,
        inputs: &PreparedInput,
    ) -> Result<DataFrame, TransformError> {
        let (_, input) = inputs.single()?;
        let (lower, upper) = (state.knots[0], state.knots[state.knots.len() - 1]);
        let height = input.len();
        // Non-finite values become missing
        let mut columns = vec![vec![None; height]; self.first() + self.df];
        let mut values = vec![0.0; self.degree + 1];
        for (row, x) in input.cast(&DataType::Float64)?.f64()?.iter().enumerate() {
            let Some(mut x) = x.filter(|x| x.is_finite()) else {
                continue;
            };
            let outside = x < lower || x > upper;
            match self.extrapolation {
                Extrapolation::Raise if outside => {
                    return Err(TransformError::NumericalError(format!(
                        "{x} is outside of the bounds {lower} and {upper}"
                    )));
                }
                Extrapolation::Na if outside => continue,
                Extrapolation::Clip => x = x.clamp(lower, upper),
                _ => {}
            }
            columns
                .iter_mut()
                .for_each(|column| column[row] = Some(0.0));
            if outside && self.extrapolation == Extrapolation::Zero {
                continue;
            }
            let first = state.evaluate(x, &mut values);
            for (column, &value) in columns[first..].iter_mut().zip(&values) {
                column[row] = Some(value);
            }
        }
        let columns = columns
            .into_iter()
            .skip(self.first())
            .enumerate()
            .map(|(position, values)| {
                let values = values.into_iter().collect::<Float64Chunked>();
                values.with_name(output_column_name(position)).into_column()
            })
            .collect::<Vec<Column>>();
        Ok(DataFrame::new(height, columns)?)
    }
}

#[cfg(test)]
mod tests {
    use crate::{ColumnSelection, ModelError};
    use polars::prelude::{DataFrame, df};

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

    fn data(x: &[f64]) -> DataFrame {
        df!("x" => x).unwrap()
    }

    /// Checks the row of `source` at `x`, after fitting it on `training`
    fn assert_row(source: &str, training: &[f64], x: f64, expected: &[f64]) {
        let columns = columns(source, &data(training), &data(&[x])).unwrap();
        let actual = columns.iter().map(|column| column[0].unwrap());
        let actual = actual.collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len(), "{source}");
        for (left, right) in actual.iter().zip(expected) {
            assert!((left - right).abs() < 1e-9, "{source} at {x}: {actual:?}");
        }
    }

    #[test]
    fn basis_matches_r() {
        // `splines::bs(x, df = 4, degree = 2)`, without and with `intercept = TRUE`
        let training = [0.0, 1.0, 2.0, 4.0, 8.0];
        for (x, expected) in [
            (0.0, [0.0, 0.0, 0.0, 0.0]),
            (1.0, [0.7125, 0.225, 0.0, 0.0]),
            (4.0, [0.0, 0.5142857143, 0.4653061224, 0.0204081633]),
            (8.0, [0.0, 0.0, 0.0, 1.0]),
        ] {
            assert_row("bs(x, 4, degree=2)", &training, x, &expected);
        }
        let source = "bs(x, 4, degree=2, include_intercept=true)";
        assert_row(source, &training, 0.0, &[1.0, 0.0, 0.0, 0.0]);
        assert_row(source, &training, 1.0, &[0.25, 0.6875, 0.0625, 0.0]);
    }

    #[test]
    fn repeated_knots_select_the_right_column() {
        // Two inner knots at the upper bound, then one; the values are those of R
        let training = [0.0, 1.0, 1.0, 1.0, 1.0];
        for source in ["bs(x, 3, degree=1)", "bs(x, 3, degree=2)"] {
            assert_row(source, &training, 1.0, &[0.0, 1.0, 0.0]);
        }
        // The knot at 3/5 lies just above 3
        let training = [0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let expected = [0.0, 1.0, 0.0, 0.0, 0.0];
        assert_row("bs(x, 5, degree=1)", &training, 3.0, &expected);
    }

    #[test]
    fn given_knots_replace_the_quantiles() {
        let training = [0.0, 1.0, 2.0, 8.0];
        assert_row("bs(x, knots=[4], degree=1)", &training, 1.0, &[0.25, 0.0]);
        let source = "bs(x, knots=[4], degree=1, include_intercept=true)";
        assert_row(source, &training, 1.0, &[0.75, 0.25, 0.0]);
        // As in R, knots on the upper bound move the largest value to another column
        let source = "bs(x, knots=[8, 8], degree=1)";
        assert_row(source, &training, 8.0, &[0.0, 1.0, 0.0]);
    }

    #[test]
    fn given_knots_must_be_in_the_range_of_the_data() {
        let data = data(&[0.0, 8.0]);
        for source in ["bs(x, knots=[-1])", "bs(x, knots=[4, 9])"] {
            assert!(columns(source, &data, &data).is_err(), "{source}");
        }
    }

    #[test]
    fn bounds_replace_the_range_of_the_data() {
        // The knots are 0, 3 and 8
        let source = "bs(x, 2, degree=1, lower_bound=0, upper_bound=8)";
        for (x, expected) in [(1.5, [0.5, 0.0]), (8.0, [0.0, 1.0])] {
            assert_row(source, &[2.0, 3.0, 4.0], x, &expected);
        }
    }

    #[test]
    fn given_bounds_need_no_data() {
        let source = "bs(x, degree=1, lower_bound=0, upper_bound=2)";
        for training in [data(&[]), df!("x" => [None::<f64>; 2]).unwrap()] {
            let columns = columns(source, &training, &data(&[1.0])).unwrap();
            assert_eq!(columns, [[Some(0.5)]]);
        }
    }

    #[test]
    fn extrapolation_sets_the_values_outside_of_the_bounds() {
        // One line from 0 at the lower bound to 1 at the upper bound
        let (training, input) = (data(&[0.0, 4.0]), data(&[-2.0, 1.0, 5.0]));
        for (extrapolation, expected) in [
            ("clip", [Some(0.0), Some(0.25), Some(1.0)]),
            ("na", [None, Some(0.25), None]),
            ("zero", [Some(0.0), Some(0.25), Some(0.0)]),
            ("extend", [Some(-0.5), Some(0.25), Some(1.25)]),
        ] {
            let source = format!("bs(x, degree=1, extrapolation='{extrapolation}')");
            let columns = columns(&source, &training, &input).unwrap();
            assert_eq!(columns, [expected], "{source}");
        }
        // As in Formulaic, an inner knot on the upper bound makes the first column flat above it
        let source = "bs(x, degree=1, knots=[1], extrapolation='extend')";
        assert_row(source, &[0.0, 1.0], 1.5, &[1.0, 0.0]);
    }

    #[test]
    fn quantiles_are_taken_within_the_bounds() {
        // The knots are 0, 3 and 8
        let source = "bs(x, 2, degree=1, lower_bound=0, upper_bound=8, extrapolation='clip')";
        assert_row(source, &[2.0, 3.0, 4.0, 9.0], 1.5, &[0.5, 0.0]);
    }

    #[test]
    fn new_data_reuses_the_fitted_knots() {
        // The knots are 0, 2 and 4
        let training = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert_row("bs(x, 2, degree=1)", &training, 3.0, &[0.5, 0.5]);
        for outside in [-1.0, 5.0] {
            let result = columns("bs(x)", &data(&training), &data(&[outside]));
            assert!(result.is_err(), "{outside}");
        }
    }

    #[test]
    fn missing_and_nonfinite_values_are_missing_in_every_column() {
        let input = df!("x" => [None, Some(f64::NAN), Some(f64::INFINITY)]).unwrap();
        let columns = columns("bs(x, 3)", &data(&[0.0, 1.0]), &input).unwrap();
        assert_eq!(columns, [[None; 3]; 3]);
    }

    #[test]
    fn fit_rejects_inputs_without_a_range() {
        for values in [&[2.0, 2.0][..], &[], &[f64::INFINITY]] {
            let data = data(values);
            assert!(columns("bs(x)", &data, &data).is_err(), "{values:?}");
        }
        let data = data(&[2.0, 3.0]);
        for source in [
            "bs(x, lower_bound=5)",
            "bs(x, lower_bound=4, upper_bound=1)",
        ] {
            let error = columns(source, &data, &data).unwrap_err().to_string();
            assert!(error.contains("has no range between"), "{error}");
        }
        let source = "bs(x, 4, lower_bound=5, upper_bound=6, extrapolation='clip')";
        let error = columns(source, &data, &data).unwrap_err().to_string();
        assert!(error.contains("no values between 5 and 6"), "{error}");
    }

    #[test]
    fn fit_rejects_knots_with_unusable_distances() {
        // The last case has a usable range, but not next to its inner knot
        for (source, values) in [
            ("bs(x)", [-1e308, 0.0, 1e308]),
            ("bs(x)", [0.0, 5e-311, 1e-310]),
            ("bs(x, 4)", [0.0, 5e-311, 1.0]),
        ] {
            let data = data(&values);
            assert!(columns(source, &data, &data).is_err(), "{values:?}");
        }
    }
}
