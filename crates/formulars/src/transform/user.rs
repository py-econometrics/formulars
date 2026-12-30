//! Transforms that the caller supplies, for example from Python

use super::input::{PreparedInput, validate_numeric_field};
use super::{ArgumentCount, ParameterValue, TransformDefinition, TransformError};
use crate::ComponentKey;
use crate::fit::Definition;
use crate::parse::can_be_defined;
use crate::render::render_label;
use polars::prelude::{Column, DataFrame, DataType, PlSmallStr, PolarsResult, Scalar};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::Arc;

/// The error of a user-defined transform
pub type UserError = Box<dyn std::error::Error + Send + Sync>;

/// A transform without state. It receives all rows, and is called again for new data.
///
/// Rows with equal arguments must get equal values: `y ~ f(k) | k` leaves out `f(k)`, because the
/// fixed effect already contains every function of `k`.
pub trait StatelessTransform: Any + Debug + Send + Sync {
    fn transform(&self, call: &UserCall) -> Result<UserOutput, UserError>;
}

#[derive(Clone, Debug)]
pub enum UserTransform {
    Stateless(Arc<dyn StatelessTransform>),
}

impl UserTransform {
    /// For getting back the type that implements the trait
    pub fn as_any(&self) -> &dyn Any {
        match self {
            Self::Stateless(transform) => transform.as_ref(),
        }
    }
}

/// Transforms are only equal to themselves
impl PartialEq for UserTransform {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::addr_eq(self.as_any(), other.as_any())
    }
}

/// The arguments of a call
pub struct UserCall {
    pub arguments: Vec<UserArgument>,
    pub keywords: BTreeMap<String, ParameterValue>,
}

pub enum UserArgument {
    Input(Column),
    Literal(Scalar),
}

/// One value per row, or several columns with names
pub enum UserOutput {
    Column(Column),
    Columns(DataFrame),
}

/// Transforms that formulas can call besides the built-in ones
#[derive(Clone, Debug, Default)]
pub struct UserTransforms(Arc<BTreeMap<String, UserTransform>>);

impl UserTransforms {
    pub fn new(
        transforms: impl IntoIterator<Item = (String, UserTransform)>,
    ) -> Result<Self, String> {
        let transforms = transforms.into_iter().collect::<BTreeMap<_, _>>();
        match transforms.keys().find(|name| !can_be_defined(name)) {
            Some(name) => Err(format!("`{name}` is built in or not a valid name")),
            None => Ok(Self(Arc::new(transforms))),
        }
    }

    pub(crate) fn get(&self, name: &str) -> Option<&UserTransform> {
        self.0.get(name)
    }
}

/// A call of `transform`
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct UserDefinition {
    pub(crate) name: String,
    pub(crate) transform: UserTransform,
    /// The value of each argument that is a literal
    pub(crate) literals: Vec<Option<Scalar>>,
    pub(crate) keywords: BTreeMap<String, ParameterValue>,
}

impl UserDefinition {
    fn call(&self, input: &PreparedInput) -> PolarsResult<UserCall> {
        let columns = input.frame.columns().iter().zip(&input.fields);
        let arguments = columns
            .zip(&self.literals)
            .map(|((column, field), literal)| {
                if let Some(literal) = literal {
                    return Ok(UserArgument::Literal(literal.clone()));
                }
                let column = match column.dtype() {
                    // The codes of a categorical differ between processes
                    DataType::Categorical(..) => column.cast(&DataType::String)?,
                    _ => column.clone(),
                };
                Ok(UserArgument::Input(column.with_name(field.name().clone())))
            })
            .collect::<PolarsResult<_>>()?;
        Ok(UserCall {
            arguments,
            keywords: self.keywords.clone(),
        })
    }

    /// Separates the names of the output columns from the columns, which must be numeric
    fn output(
        &self,
        output: Result<UserOutput, UserError>,
        height: usize,
    ) -> Result<(UserState, DataFrame), TransformError> {
        let (names, frame) = match output.map_err(TransformError::User)? {
            UserOutput::Column(column) => {
                let column = column.with_name(self.name.as_str().into());
                (None, column.into_frame())
            }
            UserOutput::Columns(frame) => (Some(frame.get_column_names_owned()), frame),
        };
        let columns = frame.columns().iter().map(|column| {
            let column = match column.dtype() {
                DataType::Boolean => column.cast(&DataType::Float64)?,
                _ => column.clone(),
            };
            validate_numeric_field(&column.field())?;
            Ok(column)
        });
        let columns = columns.collect::<Result<_, TransformError>>()?;
        Ok((UserState { names }, DataFrame::new(height, columns)?))
    }
}

impl TransformDefinition for UserDefinition {
    fn name(&self) -> &str {
        &self.name
    }

    fn render_key(&self, key: &ComponentKey) -> String {
        render_label(key)
    }

    /// Unknown before fitting
    fn expands(&self) -> bool {
        false
    }

    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::AtLeast(1)
    }

    fn parameters(&self) -> BTreeMap<&str, ParameterValue> {
        let keywords = self.keywords.iter();
        keywords
            .map(|(name, value)| (name.as_str(), value.clone()))
            .collect()
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct UserState {
    /// The names of the output columns. `None` for a single column without a name
    names: Option<Vec<PlSmallStr>>,
}

impl UserState {
    pub(crate) fn components(&self) -> Vec<ComponentKey> {
        match &self.names {
            Some(names) => names
                .iter()
                .map(|name| ComponentKey::Scalar(Scalar::from(name.clone())))
                .collect(),
            None => vec![ComponentKey::None],
        }
    }
}

impl Definition<UserState> for UserDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, input: &PreparedInput) -> Result<UserState, TransformError> {
        Ok(self.fit_transform(input)?.0)
    }

    fn transform(
        &self,
        state: &UserState,
        input: &PreparedInput,
    ) -> Result<DataFrame, TransformError> {
        let (current, output) = self.fit_transform(input)?;
        if current.names != state.names {
            let message = "returned other columns than when it was fitted";
            return Err(TransformError::User(message.into()));
        }
        Ok(output)
    }

    fn fit_transform(
        &self,
        input: &PreparedInput,
    ) -> Result<(UserState, DataFrame), TransformError> {
        let UserTransform::Stateless(transform) = &self.transform;
        let output = transform.transform(&self.call(input)?);
        self.output(output, input.frame.height())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{BuiltFormulas, ColumnSelection, ModelError};
    use polars::prelude::{Categories, ChunkCompareEq, ChunkCompareIneq, IntoColumn, df};

    type Call = fn(&UserCall) -> Result<UserOutput, UserError>;

    #[derive(Debug)]
    pub(crate) struct Closure(pub(crate) Call);

    impl StatelessTransform for Closure {
        fn transform(&self, call: &UserCall) -> Result<UserOutput, UserError> {
            (self.0)(call)
        }
    }

    pub(crate) fn input(call: &UserCall) -> &Column {
        let inputs = call.arguments.iter().find_map(|argument| match argument {
            UserArgument::Input(column) => Some(column),
            UserArgument::Literal(_) => None,
        });
        inputs.expect("a call has an input")
    }

    /// Fits `source`, where `f` is `transform`
    fn fit(
        source: &str,
        transform: UserTransform,
        data: &DataFrame,
    ) -> Result<BuiltFormulas, ModelError> {
        let transforms = UserTransforms::new([("f".to_owned(), transform)]).unwrap();
        let source = format!("0 ~ {source} - 1");
        let formulas = crate::parse_many([source.as_str()], &transforms).unwrap();
        formulas.fit(data, ColumnSelection::All)
    }

    fn design(models: &BuiltFormulas) -> DataFrame {
        models.iter().next().unwrap().design().unwrap()
    }

    /// The columns of `source` for `new` data
    fn columns(
        source: &str,
        transform: Call,
        training: &DataFrame,
        new: &DataFrame,
    ) -> Result<DataFrame, ModelError> {
        let transform = UserTransform::Stateless(Arc::new(Closure(transform)));
        Ok(design(&fit(source, transform, training)?.transform(new)?))
    }

    // Equality of frames ignores the names and dtypes of their columns
    fn assert_same(columns: &DataFrame, expected: PolarsResult<DataFrame>) {
        let expected = expected.unwrap();
        assert_eq!(columns.schema(), expected.schema());
        assert!(columns.equals_missing(&expected), "{columns}");
    }

    #[test]
    fn literals_and_keywords_are_passed_on() {
        let transform = |call: &UserCall| {
            let [
                UserArgument::Literal(first),
                UserArgument::Input(x),
                UserArgument::Literal(last),
            ] = call.arguments.as_slice()
            else {
                panic!("expected a literal, an input and a literal");
            };
            assert_eq!([first, last], [&Scalar::from(3_i64), &Scalar::from(1_i64)]);
            let by = ParameterValue::Scalar(Scalar::from(2_i64));
            assert_eq!(call.keywords, BTreeMap::from([("by".to_owned(), by)]));
            Ok(UserOutput::Column(x.clone()))
        };
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let columns = columns("f(3, x, 1, by=2)", transform, &data, &data).unwrap();
        assert_same(&columns, df!("f(3, x, 1, by=2)" => [1.0, 2.0]));
    }

    pub(crate) fn with_double(call: &UserCall) -> Result<UserOutput, UserError> {
        let x = input(call);
        let columns = vec![x.clone(), (x * 2.0).with_name("`x` doubled".into())];
        let columns = DataFrame::new(x.len(), columns);
        Ok(UserOutput::Columns(columns.unwrap()))
    }

    #[test]
    fn output_columns_keep_their_names() {
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let columns = columns("f(x)", with_double, &data, &data).unwrap();
        let expected = df!("f(x)[`x`]" => [1.0, 2.0], "f(x)[```x`` doubled`]" => [2.0, 4.0]);
        assert_same(&columns, expected);
    }

    #[test]
    fn new_data_must_have_the_same_output_columns() {
        let training = df!("x" => [1.0, 2.0]).unwrap();
        let named_by_height = |call: &UserCall| {
            let x = input(call);
            let name = format!("rows_{}", x.len());
            let column = x.clone().with_name(name.into());
            Ok(UserOutput::Columns(column.into_frame()))
        };
        let result = |new| columns("f(x)", named_by_height, &training, new);
        assert!(result(&training).is_ok());
        let error = result(&training.head(Some(1))).unwrap_err();
        let expected = "f(x): returned other columns than when it was fitted";
        assert_eq!(error.to_string(), expected);
    }

    #[test]
    fn outputs_must_be_one_number_per_row() {
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let shorter: Call = |call| Ok(UserOutput::Column(input(call).head(Some(1))));
        let text: Call = |_| Ok(UserOutput::Column(Column::new("".into(), ["a", "b"])));
        for (transform, expected) in [
            (shorter, "(1) does not match DataFrame height (2)"),
            (text, "expected a primitive numeric dtype, received str"),
        ] {
            let error = columns("f(x)", transform, &data, &data).unwrap_err();
            assert!(error.to_string().ends_with(expected), "{error}");
        }
    }

    #[test]
    fn arguments_must_have_one_column() {
        let data = df!("x" => [1.0, 2.0]).unwrap();
        for source in ["add(f(x), x)", "f(f(x), 2)"] {
            let error = columns(source, with_double, &data, &data).unwrap_err();
            let expected = "number of input columns: expected exactly 2, received 3";
            assert!(error.to_string().ends_with(expected), "{error}");
        }
    }

    #[test]
    fn booleans_are_converted_to_numbers() {
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let transform = |call: &UserCall| {
            let above_one = input(call).f64().unwrap().gt(1.0);
            Ok(UserOutput::Column(above_one.into_column()))
        };
        let columns = columns("f(x)", transform, &data, &data).unwrap();
        assert_same(&columns, df!("f(x)" => [0.0, 1.0]));
    }

    #[test]
    fn rows_with_a_missing_output_are_left_out() {
        let data = df!("x" => [1.0, 0.0, 3.0], "z" => [2.0, 100.0, 4.0]).unwrap();
        let remove_zeros = |call: &UserCall| {
            let x = input(call).f64().unwrap().iter();
            let x = x.map(|x| x.filter(|x| *x != 0.0)).collect::<Vec<_>>();
            Ok(UserOutput::Column(Column::new("".into(), x)))
        };
        let columns = columns("f(x) + center(z)", remove_zeros, &data, &data).unwrap();
        // The mean of `z` is learned without the second row
        let expected = df!(
            "f(x)" => [Some(1.0), None, Some(3.0)],
            "center(z)" => [Some(-1.0), None, Some(1.0)],
        );
        assert_same(&columns, expected);
    }

    #[test]
    fn categoricals_are_passed_as_text() {
        let dtype = DataType::from_categories(Categories::global());
        let firm = Column::new("firm".into(), ["a", "b"]).cast(&dtype).unwrap();
        let data = firm.into_frame();
        let is_a = |call: &UserCall| {
            let is_a = input(call).str().unwrap().equal("a");
            Ok(UserOutput::Column(is_a.into_column()))
        };
        let columns = columns("f(firm)", is_a, &data, &data).unwrap();
        assert_same(&columns, df!("f(firm)" => [1.0, 0.0]));
    }
}
