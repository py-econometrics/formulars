mod categorical;
mod codes;
mod expression;
mod grouped;
mod input;
mod integer;
mod interaction;
mod polynomial;
mod standardize;
pub mod state;
pub(crate) mod user;

pub(crate) use categorical::{CategoricalDefinition, CategoricalState};
pub(crate) use codes::Codes;
pub(crate) use expression::ExpressionTransform;
pub(crate) use grouped::GroupedTransform;
pub use input::ArgumentCount;
use input::PreparedInput;
pub(crate) use input::numeric_column;
pub(crate) use integer::IntegerEncodingDefinition;
pub(crate) use interaction::{InteractionDefinition, InteractionState};
pub(crate) use polynomial::PolynomialDefinition;
pub(crate) use standardize::StandardizeDefinition;
use standardize::StandardizeState;
pub use state::{StateValue, TransformState};
use std::collections::BTreeMap;
pub(crate) use user::UserDefinition;
use user::{UserError, UserState, UserTransform};

use crate::fit::{Fit, Mode};
use crate::formula::{Component, ComponentKey, Components};
use crate::render::{render_call, render_parameter_value};
pub(crate) use crate::transform::integer::IntegerEncodingState;
use crate::transform::polynomial::PolynomialState;
use crate::transform::state::ExportState;
use polars::error::PolarsError;
use polars::prelude::{Column, DataFrame, IntoColumn, PlSmallStr, Scalar};
use polars_arrow::bitmap::Bitmap;
use rmp_serde::{decode, encode};

#[derive(Clone, Debug, PartialEq)]
pub enum ParameterValue {
    Scalar(Scalar),
    List(Vec<Scalar>),
    Map(Vec<(PlSmallStr, ParameterValue)>),
}

#[derive(Clone, Debug)]
pub(crate) struct FactorData {
    /// Each row's code of a categorical, else `None`
    codes: Option<Codes>,
    values: Vec<Column>,
}

impl FactorData {
    pub(crate) fn new(codes: Option<Codes>, values: Vec<Column>) -> Self {
        Self { codes, values }
    }

    pub(crate) fn codes(&self) -> Option<&Codes> {
        self.codes.as_ref()
    }

    pub(crate) fn values(&self) -> &[Column] {
        &self.values
    }

    pub(crate) fn with_names(self, names: impl IntoIterator<Item = PlSmallStr>) -> Self {
        let values = self.values.into_iter().zip(names);
        let values = values.map(|(column, name)| column.with_name(name));
        Self {
            values: values.collect(),
            ..self
        }
    }

    pub(crate) fn width(&self) -> usize {
        match (&self.codes, self.values.len()) {
            (Some(codes), 0) => codes.kept() as usize,
            (Some(codes), values) => codes.kept() as usize * values,
            (None, values) => values,
        }
    }

    pub(crate) fn nullify_rows(&mut self, valid: &Bitmap) {
        if let Some(codes) = &mut self.codes {
            codes.codes = nullify_rows(&codes.codes, valid);
        }
        for column in &mut self.values {
            *column = nullify_rows(column, valid);
        }
    }
}

fn nullify_rows(column: &Column, valid: &Bitmap) -> Column {
    if column.null_count() == valid.unset_bits() {
        // Every invalid row is already null in the column
        return column.clone();
    }
    let series = column.as_materialized_series();
    let validity = match series.rechunk_validity() {
        Some(validity) => &validity & valid,
        None => valid.clone(),
    };
    series.with_validity(Some(validity)).into_column()
}

impl From<DataFrame> for FactorData {
    fn from(frame: DataFrame) -> Self {
        Self::new(None, frame.into_columns())
    }
}

impl From<Codes> for FactorData {
    fn from(codes: Codes) -> Self {
        Self::new(Some(codes), Vec::new())
    }
}

impl From<Column> for FactorData {
    fn from(column: Column) -> Self {
        Self::new(None, vec![column])
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum Transform {
    Expression(ExpressionTransform),
    C(Fit<CategoricalDefinition, CategoricalState>),
    Poly(Fit<PolynomialDefinition, PolynomialState>),
    Standardize(Fit<StandardizeDefinition, StandardizeState>),
    F(Fit<IntegerEncodingDefinition, IntegerEncodingState>),
    G(GroupedTransform),
    Interaction(Fit<InteractionDefinition, InteractionState>),
    User(Fit<UserDefinition, UserState>),
}

pub(crate) trait TransformDefinition {
    fn name(&self) -> &str;

    fn render(&self, arguments: &[&str]) -> PlSmallStr {
        let keywords = self
            .parameters()
            .iter()
            .map(|(name, value)| format!("{name}={}", render_parameter_value(value)))
            .collect::<Vec<_>>();
        let keywords = keywords.iter().map(String::as_str);
        render_call(self.name(), arguments.iter().copied().chain(keywords))
    }

    fn column_name(&self, arguments: &[&str], key: Option<&ComponentKey>) -> PlSmallStr {
        let rendered = self.render(arguments);
        match key {
            None => rendered,
            Some(key) => format!("{rendered}[{}]", self.render_key(key)).into(),
        }
    }

    fn render_key(&self, key: &ComponentKey) -> String {
        match key {
            ComponentKey::Scalar(label) => self.render_label(label),
            ComponentKey::Tuple(parts) => parts
                .iter()
                .map(|part| self.render_key(part))
                .collect::<Vec<_>>()
                .join(":"),
        }
    }

    fn render_label(&self, label: &Scalar) -> String {
        label.as_any_value().str_value().into_owned()
    }

    fn argument_count(&self) -> ArgumentCount;

    /// Whether `f(x, z, w)` is `f(f(x, z), w)`
    fn associates_left(&self) -> bool {
        false
    }

    /// Whether `f(x, z)` is `f(z, x)`
    fn commutes(&self) -> bool {
        false
    }

    fn accepts_expanding(&self) -> bool {
        false
    }

    fn deduplicate_inputs(&self) -> bool {
        false
    }

    fn parameters(&self) -> BTreeMap<&str, ParameterValue> {
        BTreeMap::new()
    }
}

impl Transform {
    fn definition(&self) -> &dyn TransformDefinition {
        match self {
            Self::Expression(expression) => expression,
            Self::C(categorical) => categorical.definition(),
            Self::Poly(polynomial) => polynomial.definition(),
            Self::Standardize(standardize) => standardize.definition(),
            Self::F(integer) => integer.definition(),
            Self::G(grouped) => grouped,
            Self::Interaction(interaction) => interaction.definition(),
            Self::User(user) => user.definition(),
        }
    }

    pub(crate) fn name(&self) -> &str {
        self.definition().name()
    }

    pub(crate) fn argument_count(&self) -> ArgumentCount {
        self.definition().argument_count()
    }

    pub(crate) fn associates_left(&self) -> bool {
        self.definition().associates_left()
    }

    pub(crate) fn commutes(&self) -> bool {
        self.definition().commutes()
    }

    pub(crate) fn accepts_expanding(&self) -> bool {
        self.definition().accepts_expanding()
    }

    pub(crate) fn parameters(&self) -> BTreeMap<&str, ParameterValue> {
        self.definition().parameters()
    }

    pub(crate) fn column_name(&self, arguments: &[&str], key: Option<&ComponentKey>) -> PlSmallStr {
        self.definition().column_name(arguments, key)
    }

    fn input(&self, arguments: &[&FactorData]) -> Result<PreparedInput, TransformError> {
        let inputs = arguments
            .iter()
            .flat_map(|argument| argument.values().iter().cloned())
            .collect::<Vec<_>>();
        PreparedInput::new(&inputs, self.definition().deduplicate_inputs())
    }

    pub(crate) fn is_stateless(&self) -> bool {
        match self {
            Self::Expression(_) | Self::G(_) => true,
            Self::User(user) => matches!(user.definition().transform, UserTransform::Stateless(_)),
            Self::C(_)
            | Self::Poly(_)
            | Self::Standardize(_)
            | Self::F(_)
            | Self::Interaction(_) => false,
        }
    }

    /// Whether the transform uses its arguments' values only as labels
    pub(crate) fn reads_arguments_as_labels(&self) -> bool {
        match self {
            Self::C(_) | Self::F(_) => true,
            Self::Poly(_)
            | Self::Standardize(_)
            | Self::Interaction(_)
            | Self::Expression(_)
            | Self::User(_)
            | Self::G(_) => false,
        }
    }

    /// The output for `arguments`, and the newly fitted transform when fitting
    pub(crate) fn evaluate(
        &self,
        arguments: &[&FactorData],
        mode: Mode,
    ) -> Result<(Option<Self>, FactorData), TransformError> {
        #[cfg(test)]
        if mode == Mode::Fit {
            FIT_CALLS.set(FIT_CALLS.get() + 1);
        }

        let (fitted, output) = match self {
            Self::C(categorical) => {
                let (fitted, output) = categorical.evaluate(&self.input(arguments)?, mode)?;
                (fitted.map(Self::C), output.into())
            }
            Self::Interaction(interaction) => {
                // A `Definition`'s input can't borrow, so the interaction gets clones of the data
                let inputs = arguments
                    .iter()
                    .map(|&argument| argument.clone())
                    .collect::<Vec<_>>();
                let (fitted, output) = interaction.evaluate(&inputs, mode)?;
                (fitted.map(Self::Interaction), output)
            }
            Self::Poly(polynomial) => {
                let (fitted, output) = polynomial.evaluate(&self.input(arguments)?, mode)?;
                (fitted.map(Self::Poly), output.into())
            }
            Self::Standardize(standardize) => {
                let (fitted, output) = standardize.evaluate(&self.input(arguments)?, mode)?;
                (fitted.map(Self::Standardize), output.into())
            }
            Self::F(integer) => {
                let (fitted, output) = integer.evaluate(&self.input(arguments)?, mode)?;
                (fitted.map(Self::F), output.into())
            }
            Self::User(user) => {
                let (fitted, output) = user.evaluate(&self.input(arguments)?, mode)?;
                (fitted.map(Self::User), output.into())
            }
            Self::Expression(expression) => {
                let output = expression.transform(&self.input(arguments)?)?;
                let fitted = (mode == Mode::Fit).then(|| Self::Expression(expression.clone()));
                (fitted, output.into())
            }
            Self::G(grouped) => {
                let output = grouped.transform(&self.input(arguments)?)?;
                let fitted = (mode == Mode::Fit).then(|| Self::G(grouped.clone()));
                (fitted, output.into())
            }
        };
        Ok((fitted, output))
    }

    pub(crate) fn save(&self, output: &mut Vec<u8>) -> Result<(), encode::Error> {
        match self {
            Self::C(categorical) => categorical.save(output),
            Self::Interaction(interaction) => interaction.save(output),
            Self::Poly(polynomial) => polynomial.save(output),
            Self::Standardize(standardize) => standardize.save(output),
            Self::F(integer) => integer.save(output),
            Self::User(user) => user.save(output),
            Self::Expression(_) | Self::G(_) => Ok(()),
        }
    }

    pub(crate) fn restore(&self, input: &mut &[u8]) -> Result<Self, decode::Error> {
        Ok(match self {
            Self::C(categorical) => Self::C(categorical.restore(input)?),
            Self::Interaction(interaction) => Self::Interaction(interaction.restore(input)?),
            Self::Poly(polynomial) => Self::Poly(polynomial.restore(input)?),
            Self::Standardize(standardize) => Self::Standardize(standardize.restore(input)?),
            Self::F(integer) => Self::F(integer.restore(input)?),
            Self::User(user) => Self::User(user.restore(input)?),
            Self::Expression(expression) => Self::Expression(expression.clone()),
            Self::G(grouped) => Self::G(grouped.clone()),
        })
    }

    /// The output columns of a fitted transform, including omitted ones
    pub(crate) fn components(&self) -> Result<Components<Component>, TransformError> {
        let components = match self {
            Self::C(categorical) => return Ok(categorical.fitted_state()?.components()),
            Self::Poly(polynomial) => {
                polynomial.fitted_state()?;
                polynomial.definition().components()
            }
            Self::Standardize(standardize) => {
                standardize.fitted_state()?;
                Components::Single(())
            }
            Self::F(integer) => {
                integer.fitted_state()?;
                Components::Single(())
            }
            Self::User(user) => user.fitted_state()?.components.clone(),
            Self::Expression(_) => Components::Single(()),
            Self::G(grouped) => grouped.components(),
            Self::Interaction(_) => unreachable!(
                "the contributions of an interaction's columns are its arguments' contributions"
            ),
        };
        Ok(components.map(|()| Component::default()))
    }

    pub(crate) fn state(&self) -> Option<TransformState> {
        match self {
            Self::C(categorical) => categorical.state().map(|_| TransformState::default()),
            Self::Poly(polynomial) => polynomial.state().map(|_| TransformState::default()),
            Self::Standardize(standardize) => {
                standardize.state().map(|_| TransformState::default())
            }
            Self::F(integer) => integer.state().map(ExportState::export_state),
            Self::User(user) => user.state().map(ExportState::export_state),

            Self::Expression(_) => Some(TransformState::default()),
            Self::G(_) => Some(TransformState::default()),
            // Interactions are internal, so they expose no state
            Self::Interaction(_) => None,
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Counts the fit calls on the current test thread.
    pub(crate) static FIT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
pub enum TransformError {
    NotFitted,
    InputCountMismatch {
        expected: ArgumentCount,
        actual: usize,
    },
    InputNamesMismatch {
        expected: Vec<PlSmallStr>,
        actual: Vec<PlSmallStr>,
    },
    InputTypeMismatch {
        name: PlSmallStr,
        expected: String,
        actual: String,
    },
    NonNumericInput {
        name: PlSmallStr,
        actual: String,
    },
    NumericalError(String),
    InvalidParameter(String),
    /// An error in a user-defined transform
    User(UserError),
    Polars(PolarsError),
}

impl From<PolarsError> for TransformError {
    fn from(error: PolarsError) -> Self {
        Self::Polars(error)
    }
}

impl std::error::Error for TransformError {}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::User(error) => error.fmt(f),
            Self::NotFitted => f.write_str("cannot transform before fitting"),
            Self::InputCountMismatch { expected, actual } => {
                write!(
                    f,
                    "number of input columns: expected {expected}, received {actual}"
                )
            }
            Self::InputNamesMismatch { expected, actual } => {
                write!(f, "expected input names {expected:?}, received {actual:?}")
            }
            Self::InputTypeMismatch {
                name,
                expected,
                actual,
            } => {
                write!(f, "input `{name}`: expected {expected}, received {actual}")
            }
            Self::NonNumericInput { name, actual } => write!(
                f,
                "column `{name}`: expected a primitive numeric dtype, received {actual}",
            ),
            Self::NumericalError(message) => f.write_str(message),
            Self::InvalidParameter(message) => f.write_str(message),
            Self::Polars(error) => error.fmt(f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::DataType;

    #[test]
    fn numeric_functions_reject_other_types() {
        let x = Column::new("x".into(), [1, 0]);
        for dtype in [DataType::String, DataType::Date] {
            let z = Column::new("z".into(), [1.0, 2.0]);
            let data = DataFrame::new(2, vec![x.cast(&dtype).unwrap(), z]).unwrap();
            for source in [
                "log(x)",
                "sub(z, x)",
                "center(x)",
                "scale(x)",
                "poly(x, 1)",
                "poly(x, 1, raw=true)",
            ] {
                let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
                let result = models.fit(&data, crate::ColumnSelection::All);
                assert!(result.is_err(), "{source} of {dtype}");
            }
        }
    }

    #[test]
    fn numeric_functions_read_booleans_as_zero_or_one() {
        let booleans = polars::df!(
            "b" => [Some(true), Some(false), Some(false), None],
            "x" => [2.0, 3.0, 4.0, 5.0],
        )
        .unwrap();
        let mut numbers = booleans.clone();
        let b = booleans.column("b").unwrap().cast(&DataType::Float64);
        numbers.with_column(b.unwrap()).unwrap();
        for source in [
            "exp(b)",
            "sub(1, b)",
            "mul(b, x)",
            "center(b)",
            "scale(b)",
            "poly(b, 1)",
            "poly(b, 1, raw=true)",
        ] {
            let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
            let [design, expected] = [&booleans, &numbers].map(|data| {
                let models = models.fit(data, crate::ColumnSelection::All).unwrap();
                let new = models.fitted().transform(data).unwrap();
                [&models, &new].map(|models| models.iter().next().unwrap().design().unwrap())
            });
            for (design, expected) in design.iter().zip(&expected) {
                assert!(design.equals_missing(expected), "{source}: {design}");
            }
        }
    }

    #[test]
    fn integer_arithmetic_is_done_in_floats() {
        let data = polars::df!("x" => [1_u8, 200], "z" => [2_u8, 100], "n" => [-1, -1]).unwrap();
        for (source, expected) in [
            ("div(x, z)", [0.5, 2.0]),
            ("sub(x, z)", [-1.0, 100.0]),
            ("add(x, z)", [3.0, 300.0]),
            ("mul(x, z)", [2.0, 20_000.0]),
            ("pow(z, n)", [0.5, 0.01]),
        ] {
            let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
            let models = models.fit(&data, crate::ColumnSelection::All).unwrap();
            let design = models.iter().next().unwrap().design().unwrap();
            let values = design.columns()[0].f64().unwrap().to_vec();
            assert_eq!(values, expected.map(Some), "{source}");
        }
    }

    #[test]
    fn functions_reject_a_wrong_number_of_arguments() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 1.0]).unwrap();
        for source in [
            "log(x, z)",
            "pow(x)",
            "pow(x, z, x)",
            "add(x)",
            "sub(x)",
            "center(x, z)",
            "scale(x, z)",
        ] {
            let models = crate::parse(&format!("0 ~ {source} - 1")).unwrap();
            let result = models.fit(&data, crate::ColumnSelection::All);
            assert!(result.is_err(), "{source}");
        }
    }
}
