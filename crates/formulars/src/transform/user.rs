use super::input::{PreparedInput, output_column_name};
use super::state::{ExportState, TransformState};
use super::{ArgumentCount, ParameterValue, Transform, TransformDefinition, TransformError};
use crate::fit::Definition;
use crate::formula::column_validity;
use crate::parse::{is_built_in, is_identifier};
use crate::render::render_label;
use crate::{Components, Formula, Term};
use polars::prelude::{Column, DataFrame, IntoLazy, PlSmallStr, Scalar, all_horizontal};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::Arc;

pub type UserError = Box<dyn std::error::Error + Send + Sync>;

pub trait StatelessTransform: Any + Debug + Send + Sync {
    fn transform(&self, call: &UserCall) -> Result<Components<Column>, UserError>;
}

pub trait StatefulTransform: Any + Debug + Send + Sync {
    fn fit(&self, call: &UserCall) -> Result<TransformState, UserError>;
    /// Transforms the columns of the call, whose literals and keywords are only passed to `fit`
    fn transform(
        &self,
        state: &TransformState,
        columns: &[Column],
    ) -> Result<Components<Column>, UserError>;
}

#[derive(Clone, Debug)]
pub enum UserTransform {
    Stateless(Arc<dyn StatelessTransform>),
    Stateful(Arc<dyn StatefulTransform>),
}

impl PartialEq for UserTransform {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Stateless(left), Self::Stateless(right)) => Arc::ptr_eq(left, right),
            (Self::Stateful(left), Self::Stateful(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }
}

pub struct UserCall {
    pub arguments: Vec<UserArgument>,
    pub keywords: BTreeMap<String, ParameterValue>,
}

pub enum UserArgument {
    Input(Column),
    Literal(Scalar),
}

#[derive(Clone, Debug, Default)]
pub struct UserTransforms {
    transforms: Arc<BTreeMap<String, UserTransform>>,
}

impl UserTransforms {
    pub fn new(
        transforms: impl IntoIterator<Item = (String, UserTransform)>,
    ) -> Result<Self, String> {
        let transforms = transforms.into_iter().collect::<BTreeMap<_, _>>();
        for name in transforms.keys() {
            if !is_identifier(name) {
                return Err(format!("`{name}` is not a valid name"));
            }
            if is_built_in(name) {
                return Err(format!("`{name}` is built in"));
            }
        }
        Ok(Self {
            transforms: Arc::new(transforms),
        })
    }

    pub fn from_formulas<'a>(formulas: impl IntoIterator<Item = &'a Formula>) -> Self {
        let transforms = formulas
            .into_iter()
            .flat_map(Formula::all_terms)
            .flat_map(Term::all_factors)
            .filter_map(|factor| {
                let Transform::User(user) = factor.call()?.transform else {
                    return None;
                };
                let definition = user.definition();
                Some((definition.name.clone(), definition.transform.clone()))
            });
        Self {
            transforms: Arc::new(transforms.collect()),
        }
    }

    pub fn transforms(&self) -> &BTreeMap<String, UserTransform> {
        &self.transforms
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct UserDefinition {
    pub(crate) name: String,
    pub(crate) transform: UserTransform,
    pub(crate) literals: Vec<Option<Scalar>>,
    pub(crate) keywords: BTreeMap<String, ParameterValue>,
}

impl UserDefinition {
    fn call(&self, input: &PreparedInput) -> UserCall {
        let columns = input.frame.columns().iter().zip(&input.fields);
        let arguments = columns
            .zip(&self.literals)
            .map(|((column, field), literal)| {
                if let Some(literal) = literal {
                    return UserArgument::Literal(literal.clone());
                }
                UserArgument::Input(column.clone().with_name(field.name().clone()))
            })
            .collect();
        UserCall {
            arguments,
            keywords: self.keywords.clone(),
        }
    }

    fn output(
        &self,
        state: &TransformState,
        input: &PreparedInput,
    ) -> Result<(Components<()>, DataFrame), TransformError> {
        let call = self.call(input);
        let output = match &self.transform {
            UserTransform::Stateless(transform) => transform.transform(&call),
            UserTransform::Stateful(transform) => {
                let arguments = call.arguments.into_iter();
                let columns = arguments.filter_map(|argument| match argument {
                    UserArgument::Input(column) => Some(column),
                    UserArgument::Literal(_) => None,
                });
                transform.transform(state, &columns.collect::<Vec<_>>())
            }
        }
        .map_err(TransformError::User)?;
        let components = output.clone().map(|_| ());
        let columns = output
            .into_vec()
            .into_iter()
            .enumerate()
            .map(|(position, (_, column))| column.with_name(output_column_name(position)))
            .collect::<Vec<_>>();
        if columns.is_empty() {
            return Err(TransformError::User("returned no columns".into()));
        }
        let rows = input.frame.height();
        if let Some(column) = columns.iter().find(|column| column.len() != rows) {
            let message = format!("returned {} rows instead of {rows}", column.len());
            return Err(TransformError::User(message.into()));
        }
        let frame = DataFrame::new(rows, columns)?;
        // Rows with a missing or infinite argument are left out to avoid learning invalid state
        // Raise if user-defined transform makes invalid values valid to prevent silently ignoring them
        // TODO: This means that currently fillna is rejected and should happen outside of `formulars`
        let finite = |column: &Column| column_validity(column.name().clone(), false);
        let arguments = input.frame.columns().iter().map(finite).collect::<Vec<_>>();
        let values = frame.columns().iter().map(finite).collect::<Vec<_>>();
        let filled = input
            .frame
            .hstack(frame.columns())?
            .lazy()
            .filter(all_horizontal(arguments)?.not())
            .filter(all_horizontal(values)?)
            .collect()?;
        if filled.height() > 0 {
            let message = "returned values for rows that are left out because of missing or \
                           infinite values";
            return Err(TransformError::User(message.into()));
        }
        Ok((components, frame))
    }
}

impl TransformDefinition for UserDefinition {
    fn name(&self) -> &str {
        &self.name
    }

    fn render_label(&self, label: &Scalar) -> String {
        render_label(label)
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
    pub(super) components: Components<()>,
    state: TransformState,
}

impl ExportState for UserState {
    fn export_state(&self) -> TransformState {
        self.state.clone()
    }
}

impl Definition<UserState> for UserDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, input: &PreparedInput) -> Result<UserState, TransformError> {
        let (state, _) = self.fit_transform(input)?;
        Ok(state)
    }

    fn transform(
        &self,
        UserState { components, state }: &UserState,
        input: &PreparedInput,
    ) -> Result<DataFrame, TransformError> {
        let (current, output) = self.output(state, input)?;
        if current != *components {
            let message = "returned other columns than when it was fitted";
            return Err(TransformError::User(message.into()));
        }
        Ok(output)
    }

    fn fit_transform(
        &self,
        input: &PreparedInput,
    ) -> Result<(UserState, DataFrame), TransformError> {
        let state = match &self.transform {
            UserTransform::Stateless(_) => TransformState::default(),
            UserTransform::Stateful(transform) => {
                let valid = PreparedInput {
                    frame: input.frame.drop_nulls::<PlSmallStr>(None)?,
                    fields: input.fields.clone(),
                };
                if valid.frame.height() == 0 {
                    return Err(TransformError::User("no valid rows to fit".into()));
                }
                let call = self.call(&valid);
                transform.fit(&call).map_err(TransformError::User)?
            }
        };
        let (components, output) = self.output(&state, input)?;
        Ok((UserState { components, state }, output))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::ComponentKey;
    use crate::{BuiltFormulas, ColumnSelection, FittedFormula, FittedFormulas};
    use crate::{ModelError, Role, StateValue};
    use polars::prelude::{ChunkAgg, ChunkCompareIneq, IntoColumn, PolarsResult, df};

    type Call = fn(&UserCall) -> Result<Components<Column>, UserError>;

    #[derive(Debug)]
    pub(crate) struct Closure(pub(crate) Call);

    impl StatelessTransform for Closure {
        fn transform(&self, call: &UserCall) -> Result<Components<Column>, UserError> {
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
            Ok(Components::Single(x.clone()))
        };
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let columns = columns("f(3, x, 1, by=2)", transform, &data, &data).unwrap();
        assert_same(&columns, df!("f(3, x, 1, by=2)" => [1.0, 2.0]));
    }

    fn expanded(columns: DataFrame) -> Components<Column> {
        let columns = columns.into_columns().into_iter();
        let key = |column: &Column| ComponentKey::Scalar(Scalar::from(column.name().clone()));
        Components::Expanded(columns.map(|column| (key(&column), column)).collect())
    }

    pub(crate) fn with_double(call: &UserCall) -> Result<Components<Column>, UserError> {
        let x = input(call);
        let columns = vec![x.clone(), (x * 2.0).with_name("`x` doubled".into())];
        let columns = DataFrame::new(x.len(), columns);
        Ok(expanded(columns.unwrap()))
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
            Ok(expanded(column.into_frame()))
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
        let shorter: Call = |call| Ok(Components::Single(input(call).head(Some(1))));
        let text: Call = |_| Ok(Components::Single(Column::new("".into(), ["a", "b"])));
        let nothing: Call = |_| Ok(Components::Expanded(Vec::new()));
        for (transform, expected) in [
            (shorter, "f(x): returned 1 rows instead of 2"),
            (text, "expected a primitive numeric dtype, received str"),
            (nothing, "returned no columns"),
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
            let expected = "an expanding transform cannot be used as a transform argument";
            assert!(error.to_string().ends_with(expected), "{error}");
        }
    }

    #[test]
    fn labels_are_only_encoded_explicitly() {
        let data = df!("x" => [1.0, 2.0]).unwrap();
        let above_one: Call = |call| {
            let above_one = input(call).f64().unwrap().gt(1.0);
            Ok(Components::Single(above_one.into_column()))
        };
        for source in ["f(x)", "f(x):x"] {
            let error = columns(source, above_one, &data, &data).unwrap_err();
            let expected = "column `f(x)`: expected a primitive numeric dtype, received bool";
            assert_eq!(error.to_string(), expected);
        }
        let columns = columns("C(f(x))", above_one, &data, &data).unwrap();
        let expected = df!("C(f(x))[`False`]" => [true, false], "C(f(x))[`True`]" => [false, true]);
        assert_same(&columns, expected);
    }

    #[test]
    fn rows_with_a_missing_output_are_left_out() {
        let data = df!("x" => [1.0, 0.0, 3.0], "z" => [2.0, 100.0, 4.0]).unwrap();
        let remove_zeros = |call: &UserCall| {
            let x = input(call).f64().unwrap().iter();
            let x = x.map(|x| x.filter(|x| *x != 0.0)).collect::<Vec<_>>();
            Ok(Components::Single(Column::new("".into(), x)))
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
    fn rows_that_are_left_out_cannot_be_filled() {
        let fill: Call = |call| {
            let zeros = vec![0.0; input(call).len()];
            Ok(Components::Single(Column::new("".into(), zeros)))
        };
        let complete = df!("x" => [1.0, 2.0], "z" => [1.0, 2.0]).unwrap();
        for data in [
            df!("x" => [Some(1.0), None], "z" => [1.0, 2.0]),
            df!("x" => [1.0, f64::INFINITY], "z" => [1.0, 2.0]),
            df!("x" => [1.0, 2.0], "z" => [Some(1.0), None]),
        ] {
            let error = columns("f(center(x)) + z", fill, &complete, &data.unwrap()).unwrap_err();
            let expected = "f(center(x)): returned values for rows that are left out because of \
                            missing or infinite values";
            assert_eq!(error.to_string(), expected);
        }
    }

    /// Divides by the largest value that it was fitted with
    #[derive(Debug)]
    struct Share;

    impl StatefulTransform for Share {
        fn fit(&self, call: &UserCall) -> Result<TransformState, UserError> {
            let x = input(call).f64().unwrap();
            if x.null_count() > 0 {
                return Err("received a missing value".into());
            }
            let largest = StateValue::Scalar(x.max().unwrap().into());
            Ok(TransformState::new([("largest".to_owned(), largest)]))
        }

        fn transform(
            &self,
            state: &TransformState,
            columns: &[Column],
        ) -> Result<Components<Column>, UserError> {
            let Some(StateValue::Scalar(largest)) = state.get("largest") else {
                return Err("expected the state from `fit`".into());
            };
            let share = &columns[0] / largest.value().extract::<f64>().unwrap();
            Ok(Components::Single(share))
        }
    }

    #[test]
    fn states_are_learned_once_and_reused() {
        let data = df!("x" => [1.0, 4.0]).unwrap();
        let share = UserTransform::Stateful(Arc::new(Share));
        let models = fit("f(x)", share, &data).unwrap();
        assert_same(&design(&models), df!("f(x)" => [0.25, 1.0]));

        let fitted = models.fitted();
        let terms = fitted.iter().next().unwrap().terms(Role::Independent);
        let state = terms[0].term().factors()[0].call().unwrap().state();
        match state.unwrap().get("largest") {
            Some(StateValue::Scalar(largest)) => assert_eq!(largest, &Scalar::from(4.0)),
            state => panic!("expected a scalar, received {state:?}"),
        }

        let saved = fitted.save().unwrap();
        let called = UserTransforms::from_formulas(fitted.iter().map(FittedFormula::formula));
        let restored = FittedFormulas::restore_with(&saved, &called).unwrap();
        let new = df!("x" => [8.0]).unwrap();
        for fitted in [fitted, restored] {
            let models = fitted.transform(&new).unwrap();
            assert_same(&design(&models), df!("f(x)" => [2.0]));
        }
    }

    #[test]
    fn states_are_learned_from_valid_rows() {
        // The largest value is in a row that is left out because of `z`
        let x = [Some(1.0), Some(100.0), None, Some(4.0)];
        let z = [Some(2.0), None, Some(3.0), Some(1.0)];
        let data = df!("x" => x, "z" => z).unwrap();
        let share = UserTransform::Stateful(Arc::new(Share));
        let models = fit("f(x) + z", share, &data).unwrap();
        let expected = df!(
            "f(x)" => [Some(0.25), None, None, Some(1.0)],
            "z" => [Some(2.0), None, None, Some(1.0)],
        );
        assert_same(&design(&models), expected);
        let new = data.reverse();
        let expected = df!(
            "f(x)" => [Some(1.0), None, None, Some(0.25)],
            "z" => [Some(1.0), None, None, Some(2.0)],
        );
        assert_same(&design(&models.transform(&new).unwrap()), expected);

        let share = UserTransform::Stateful(Arc::new(Share));
        let error = fit("f(x) + z", share, &data.slice(1, 2)).unwrap_err();
        assert_eq!(error.to_string(), "f(x): no valid rows to fit");
    }
}
