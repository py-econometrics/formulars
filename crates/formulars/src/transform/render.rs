use polars::polars_compute::decimal::DecimalFmtBuffer;
use polars::prelude::{AnyValue, Scalar};

/// Renders `scalar` in full. Polars' `Display` abbreviates some types and depends on display
/// settings, and its cast to strings doesn't support all types
pub(crate) fn render_scalar(scalar: &Scalar) -> String {
    match scalar.value().get_str() {
        Some(text) => text.to_owned(),
        None => render(scalar.value().clone()),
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
