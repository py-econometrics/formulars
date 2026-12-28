use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Results {
    pub rows: usize,
    pub threads: Option<String>,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    ParseAndFit,
    Transform,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub formula: String,
    pub operation: Operation,
    pub sample: usize,
    pub iterations: usize,
    pub elapsed_ms: f64,
    pub output: Output,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Output {
    Fitted { models: Vec<ModelShape> },
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ModelShape {
    pub left: (usize, usize),
    pub right: (usize, usize),
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fixed_effects: Option<(usize, usize)>,
}
