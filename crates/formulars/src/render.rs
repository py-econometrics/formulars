use crate::parse::{Input, is_identifier, parse_scalar};
use crate::transform::ParameterValue;
use crate::transform::user::UserTransforms;
use polars::polars_compute::decimal::DecimalFmtBuffer;
use polars::prelude::{AnyValue, PlSmallStr, Scalar};
use winnow::Parser;

pub(crate) fn render_column_name(name: &str) -> String {
    let can_be_bare = is_identifier(name)
        && parse_scalar
            .parse(Input {
                input: name,
                state: UserTransforms::default(),
            })
            .is_err();

    if can_be_bare {
        name.to_owned()
    } else {
        in_backticks(name)
    }
}

/// Renders the label of an output column. In backticks, since it can contain any character
pub(crate) fn render_label(label: &Scalar) -> String {
    in_backticks(&render_scalar(label))
}

/// Renders a level of a categorical variable as `variable::level`, like `fixest`
pub(crate) fn render_level(variable: &str, level: &Scalar) -> String {
    let level = render_scalar(level);
    // `:` separates the parts of a column
    if level.contains([':', '`']) {
        format!("{variable}::{}", in_backticks(&level))
    } else {
        format!("{variable}::{level}")
    }
}

fn in_backticks(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

pub(crate) fn render_call<'a>(
    name: &str,
    arguments: impl IntoIterator<Item = &'a str>,
) -> PlSmallStr {
    let arguments = arguments.into_iter().collect::<Vec<_>>().join(", ");
    format!("{name}({arguments})").into()
}

/// Renders `scalar` in full. Polars' `Display` abbreviates some types and depends on display
/// settings, and its cast to strings doesn't support all types
pub(crate) fn render_scalar(scalar: &Scalar) -> String {
    match scalar.value().get_str() {
        Some(text) => text.to_owned(),
        None => render(scalar.value().clone()),
    }
}

/// Renders `scalar` as a literal in a formula: `'a'` for text, `2` for a number
pub(crate) fn render_literal(scalar: &Scalar) -> String {
    match scalar.value().get_str() {
        Some(text) => quoted(text),
        None => render_scalar(scalar),
    }
}

/// Uses double quotes if `text` contains a single quote
fn quoted(text: &str) -> String {
    let quote = if text.contains('\'') { '"' } else { '\'' };
    format!("{quote}{text}{quote}")
}

/// Renders `value` the way it is written in a formula, for example `['a', 'b']`
pub(crate) fn render_parameter_value(value: &ParameterValue) -> String {
    match value {
        ParameterValue::Scalar(value) => render_literal(value),
        ParameterValue::List(values) => {
            let values = values.iter().map(render_literal).collect::<Vec<_>>();
            format!("[{}]", values.join(", "))
        }
        ParameterValue::Map(entries) => {
            let entries = entries
                .iter()
                .map(|(name, value)| format!("{}: {}", quoted(name), render_parameter_value(value)))
                .collect::<Vec<_>>();
            format!("{{{}}}", entries.join(", "))
        }
    }
}

fn render(value: AnyValue) -> String {
    // Quotes separate the strings in a list or struct
    if let Some(text) = value.get_str() {
        return format!("{text:?}");
    }
    match value.into_static() {
        AnyValue::Null => "null".into(),
        AnyValue::Boolean(true) => "True".into(),
        AnyValue::Boolean(false) => "False".into(),
        AnyValue::UInt128(value) => value.to_string(),
        value if value.is_integer() => {
            let integer = value.extract::<i128>();
            integer.expect("other integers fit in i128").to_string()
        }
        AnyValue::Float16(value) => format!("{:?}", f32::from(value)),
        AnyValue::Float32(value) => format!("{value:?}"),
        AnyValue::Float64(value) => format!("{value:?}"),
        AnyValue::Decimal(value, _, scale) => {
            let mut buffer = DecimalFmtBuffer::new();
            buffer.format_dec128(value, scale, false, false).to_owned()
        }
        AnyValue::BinaryOwned(value) => format!("b\"{}\"", value.escape_ascii()),
        AnyValue::List(values) | AnyValue::Array(values, _) => {
            format!("[{}]", render_all(values.iter()))
        }
        AnyValue::StructOwned(fields) => format!("{{{}}}", render_all(fields.0.into_iter())),
        // Polars doesn't abbreviate these or apply settings to them
        value @ (AnyValue::Date(_)
        | AnyValue::DatetimeOwned(..)
        | AnyValue::Duration(..)
        | AnyValue::Time(_)) => value.to_string(),
        value => unimplemented!("rendering values of type {}", value.dtype()),
    }
}

fn render_all<'a>(values: impl Iterator<Item = AnyValue<'a>>) -> String {
    values.map(render).collect::<Vec<_>>().join(", ")
}
