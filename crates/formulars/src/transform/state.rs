use polars::prelude::{DataFrame, Scalar};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum StateValue {
    Scalar(Scalar),
    DataFrame(DataFrame),
}

impl PartialEq for StateValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Scalar(left), Self::Scalar(right)) => left == right,
            // Polars doesn't compare the names and data types of the columns
            (Self::DataFrame(left), Self::DataFrame(right)) => {
                left.schema() == right.schema() && left == right
            }
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TransformState {
    fields: BTreeMap<String, StateValue>,
}

impl TransformState {
    pub fn new(fields: impl IntoIterator<Item = (String, StateValue)>) -> Self {
        Self {
            fields: fields.into_iter().collect(),
        }
    }
    pub fn get(&self, name: &str) -> Option<&StateValue> {
        self.fields.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &StateValue)> {
        self.fields
            .iter()
            .map(|(name, value)| (name.as_str(), value))
    }
}

pub(crate) trait ExportState {
    fn export_state(&self) -> TransformState;
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::df;

    #[test]
    fn data_frames_are_equal_if_names_types_and_values_are() {
        let value = |frame| StateValue::DataFrame(frame);
        let frame = value(df!("a" => [Some(1.0), None]).unwrap());
        assert_eq!(frame, frame.clone());
        for other in [
            df!("a" => [Some(2.0), None]),
            df!("a" => [Some(1), None]),
            df!("b" => [Some(1.0), None]),
        ] {
            assert_ne!(frame, value(other.unwrap()));
        }
    }
}
