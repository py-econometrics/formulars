use super::input::{PreparedInput, argument_column_name, output_column_name};
use super::{ArgumentCount, StateValue, TransformDefinition, TransformError};
use crate::TransformState;
use crate::fit::Definition;

use crate::transform::codes::{convert_numbers, map_codes, tuple_codes};
use crate::transform::state::ExportState;
use polars::prelude::{DataFrame, Field, PlSmallStr, PolarsResult};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntegerEncodingDefinition;

impl IntegerEncodingDefinition {
    pub(crate) const NAME: &str = "F";
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct IntegerEncodingState {
    fields: Vec<Field>,
    /// The levels, one column per input, and their codes in `CODE_COLUMN`
    mapping: DataFrame,
}

impl TransformDefinition for IntegerEncodingDefinition {
    fn argument_count(&self) -> ArgumentCount {
        ArgumentCount::AtLeast(1)
    }

    fn deduplicate_inputs(&self) -> bool {
        true
    }

    fn name(&self) -> &str {
        Self::NAME
    }

    /// The names of the distinct arguments, joined by `:`
    fn render(&self, arguments: &[&str]) -> PlSmallStr {
        // Repeated arguments are encoded once, as the inputs are deduplicated
        let mut distinct = Vec::with_capacity(arguments.len());
        for &argument in arguments {
            if !distinct.contains(&argument) {
                distinct.push(argument);
            }
        }
        distinct.join(":").into()
    }
}

impl Definition<IntegerEncodingState> for IntegerEncodingDefinition {
    type Input = PreparedInput;
    type Output = DataFrame;

    fn fit(&self, inputs: &PreparedInput) -> Result<IntegerEncodingState, TransformError> {
        Ok(IntegerEncodingState {
            fields: inputs.fields.clone(),
            mapping: tuple_codes(&inputs.frame)?,
        })
    }

    fn transform(
        &self,
        state: &IntegerEncodingState,
        inputs: &PreparedInput,
    ) -> Result<Self::Output, TransformError> {
        let names = |fields: &[Field]| {
            let names = fields.iter().map(|field| field.name().clone());
            names.collect::<Vec<_>>()
        };
        let (expected, actual) = (names(&state.fields), names(&inputs.fields));
        if actual != expected {
            return Err(TransformError::InputNamesMismatch { expected, actual });
        }
        let columns = inputs.frame.columns().iter().map(|column| {
            let levels = state.mapping.column(column.name())?;
            convert_numbers(column, levels.dtype())
        });
        let columns = columns.collect::<PolarsResult<_>>()?;
        let frame = DataFrame::new(inputs.frame.height(), columns)?;
        let codes = map_codes(&frame, &state.mapping)?;
        Ok(codes.with_name(output_column_name(0)).into_frame())
    }
}

impl IntegerEncodingState {
    /// The fitted levels. The code of a level is its row index in this frame
    pub(crate) fn levels(&self) -> DataFrame {
        let mut levels = self
            .mapping
            .select((0..self.fields.len()).map(argument_column_name))
            .expect("fitted mapping contains each input column");

        let names = self
            .fields
            .iter()
            .map(|field| field.name().as_str())
            .collect::<Vec<_>>();

        levels
            .set_column_names(&names)
            .expect("fitted fields match the level columns");

        levels
    }
}

impl ExportState for IntegerEncodingState {
    fn export_state(&self) -> TransformState {
        TransformState::new([("levels".into(), StateValue::DataFrame(self.levels()))])
    }
}

#[cfg(test)]
mod tests {
    use crate::{BuiltFixedEffect, BuiltFormulas, ColumnSelection};
    use polars::prelude::{
        CategoricalPhysical, Categories, Column, DataFrame, DataType, FrozenCategories, df,
    };

    fn fit(source: &str, data: &DataFrame) -> BuiltFormulas {
        let models = crate::parse(&format!("0 ~ 0 | {source}")).unwrap();
        models.fit(data, ColumnSelection::All).unwrap()
    }

    fn effect(models: &BuiltFormulas) -> BuiltFixedEffect {
        let model = models.iter().next().unwrap();
        model.fixed_effects().next().unwrap()
    }

    fn codes(models: &BuiltFormulas) -> Vec<Option<u32>> {
        effect(models).codes().u32().unwrap().iter().collect()
    }

    /// String, categorical and enum dtypes
    fn dtypes(labels: [&str; 2]) -> [DataType; 3] {
        let categories = Categories::random("tests".into(), CategoricalPhysical::U32);
        let enumeration = FrozenCategories::new(labels).unwrap();
        [
            DataType::String,
            DataType::from_categories(categories),
            DataType::from_frozen_categories(enumeration),
        ]
    }

    #[test]
    fn groups_are_numbered_in_sorted_order() {
        for dtype in dtypes(["a", "b"]) {
            let f = Column::new(
                "f".into(),
                [Some("b"), Some("a"), None, Some("b"), Some("b")],
            );
            let mut data = f.cast(&dtype).unwrap().into_frame();
            data.with_column(Column::new("t".into(), [1, 1, 1, 2, 1]))
                .unwrap();
            for (source, expected) in [
                ("f", [Some(1), Some(0), None, Some(1), Some(1)]),
                ("f:t", [Some(1), Some(0), None, Some(2), Some(1)]),
            ] {
                assert_eq!(codes(&fit(source, &data)), expected, "{source} of {dtype}");
            }
        }
    }

    #[test]
    fn enums_are_numbered_in_the_order_of_their_categories() {
        let [_, _, enumeration] = dtypes(["b", "a"]);
        let f = Column::new("f".into(), ["a", "b"]);
        let mut data = f.cast(&enumeration).unwrap().into_frame();
        data.with_column(Column::new("t".into(), [1, 1])).unwrap();
        for source in ["f", "f:t"] {
            assert_eq!(codes(&fit(source, &data)), [Some(1), Some(0)], "{source}");
        }
    }

    #[test]
    fn prediction_reuses_the_codes_and_unseen_groups_are_missing() {
        for dtype in dtypes(["a", "b"]) {
            let labels = Column::new("f".into(), ["b", "a"]).cast(&dtype).unwrap();
            let models = fit("f", &labels.head(Some(1)).into_frame());
            let prediction = models.transform(&labels.reverse().into_frame()).unwrap();
            assert_eq!(codes(&prediction), [None, Some(0)], "{dtype}");
        }
    }

    #[test]
    fn combinations_are_unseen_even_if_each_value_was_seen() {
        let training = df!("f" => ["a", "b"], "t" => [1, 2]).unwrap();
        let input = df!("f" => ["a", "b"], "t" => [2, 2]).unwrap();
        let prediction = fit("f:t", &training).transform(&input).unwrap();
        assert_eq!(codes(&prediction), [None, Some(1)]);
    }

    #[test]
    fn labels_added_to_a_dictionary_after_the_fit_are_unseen() {
        let [_, categorical, _] = dtypes(["a", "b"]);
        let training = Column::new("f".into(), ["a"]).cast(&categorical).unwrap();
        let models = fit("f", &training.into_frame());
        let input = Column::new("f".into(), ["new", "a"]);
        let input = input.cast(&categorical).unwrap();
        let prediction = models.transform(&input.into_frame()).unwrap();
        assert_eq!(codes(&prediction), [None, Some(0)]);
    }

    #[test]
    fn enums_may_have_many_categories() {
        let labels = (0..65_537).map(|i| i.to_string()).collect::<Vec<_>>();
        let categories = FrozenCategories::new(labels.iter().map(String::as_str)).unwrap();
        let dtype = DataType::from_frozen_categories(categories);
        let f = Column::new("f".into(), ["0", "256", "65536"]);
        let models = fit("f", &f.cast(&dtype).unwrap().into_frame());
        assert_eq!(codes(&models), [0, 1, 2].map(Some));
    }

    #[test]
    fn groups_with_a_missing_value_are_missing() {
        // The value stored under the null is a level
        let data = df!(
            "x" => [0.0, f64::NAN, 0.0, 0.0],
            "z" => [0.0_f32, 0.0, f32::NAN, 0.0],
            "t" => [Some(0), Some(0), Some(0), None],
        )
        .unwrap();
        let models = fit("x:z:t", &data);
        assert_eq!(codes(&models), [Some(0), None, None, None]);
        assert_eq!(effect(&models).levels().height(), 1);
    }

    #[test]
    fn infinite_values_are_groups() {
        let data = df!("x" => [f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        assert_eq!(codes(&fit("x", &data)), [Some(1), Some(0)]);
    }

    #[test]
    fn training_data_without_values_has_no_groups() {
        let models = fit("f", &df!("f" => [None::<i64>]).unwrap());
        let prediction = models.transform(&df!("f" => [1_i64]).unwrap()).unwrap();
        assert_eq!(codes(&prediction), [None]);
    }

    #[test]
    fn empty_input_has_no_codes() {
        let data = df!("f" => ["a"], "t" => [1]).unwrap();
        let prediction = fit("f:t", &data).transform(&data.head(Some(0))).unwrap();
        assert!(codes(&prediction).is_empty());
    }

    #[test]
    fn columns_may_have_internal_names() {
        let data = df!("__code" => ["a", "b"], "__arg_0" => [1, 1]).unwrap();
        let models = fit("`__code`:`__arg_0`", &data);
        assert_eq!(codes(&models), [Some(0), Some(1)]);
    }

    #[test]
    fn levels_are_in_the_order_of_their_codes() {
        for dtype in dtypes(["a", "b"]) {
            let f = Column::new("f".into(), [Some("b"), Some("a"), None]);
            let mut data = f.cast(&dtype).unwrap().into_frame();
            data.with_column(Column::new("t".into(), [1, 1, 1]))
                .unwrap();
            for columns in [&["f"][..], &["f", "t"]] {
                let models = fit(&columns.join(":"), &data);
                let levels = data.select(columns.iter().copied()).unwrap();
                let levels = levels.head(Some(2)).reverse();
                assert_eq!(effect(&models).levels(), &levels, "{dtype}");
                assert_eq!(codes(&models), [Some(1), Some(0), None], "{dtype}");
            }
        }
    }
}
