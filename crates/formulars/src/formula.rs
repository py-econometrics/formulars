use crate::fit::{Definition, Fit, Mode};
use crate::model::{BuiltFormulas, FittedFormula, ModelError};
use crate::parse::{FORMULA_SEPARATOR, Input, PIPE_SEPARATOR, ParseResult};
use crate::render::{render_column_name, render_level, render_literal};
use crate::selection::ColumnSelection;
use crate::transform::user::UserTransforms;
use crate::transform::{
    ArgumentCount, CategoricalDefinition, CategoricalState, FactorData, GroupedTransform,
    IntegerEncodingDefinition, InteractionDefinition, ParameterValue, Transform, TransformError,
    numeric_column,
};
use crate::{SelectionError, TransformState};
use polars::prelude::{
    BooleanChunked, Column, DataFrame, DataType, Expr, Field, IntoColumn, IntoLazy, PlSmallStr,
    PolarsResult, Scalar,
};
use polars_arrow::bitmap::Bitmap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use winnow::Parser;
use winnow::combinator::fail;
use winnow::error::{ContextError, StrContext, StrContextValue};

pub(crate) fn push_unique<T: PartialEq>(items: &mut Vec<T>, item: T) {
    if !items.contains(&item) {
        items.push(item);
    }
}

fn collect_unique<T: PartialEq>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut unique = Vec::new();
    for item in items {
        push_unique(&mut unique, item);
    }
    unique
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    Dependent,
    Independent,
    FixedEffect,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VariableDefinition {
    name: String,
}

impl VariableDefinition {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

impl TryFrom<Term> for VariableDefinition {
    type Error = ();

    fn try_from(term: Term) -> Result<Self, Self::Error> {
        match term.as_factor().map(|factor| &factor.kind) {
            Some(FactorKind::Variable(variable)) => Ok(variable.definition().clone()),
            _ => Err(()),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct VariableState {
    dtype: DataType,
}

impl Definition<VariableState> for VariableDefinition {
    type Input = Column;
    type Output = Column;

    fn fit(&self, input: &Column) -> Result<VariableState, TransformError> {
        Ok(VariableState {
            dtype: input.dtype().clone(),
        })
    }

    fn transform(&self, state: &VariableState, input: &Column) -> Result<Column, TransformError> {
        let is_text =
            |dtype: &DataType| dtype.is_string() || dtype.is_categorical() || dtype.is_enum();
        // Numbers of another type have the same meaning. Encoders compare them by value
        let are_numbers =
            input.dtype().is_primitive_numeric() && state.dtype.is_primitive_numeric();
        let input = if input.dtype() == &state.dtype || are_numbers {
            input.clone()
        } else if is_text(input.dtype()) && is_text(&state.dtype) {
            // Encoders then find levels by their text. Others are missing, as for the same type
            input.cast(&state.dtype)?
        } else {
            return Err(TransformError::InputTypeMismatch {
                name: input.name().clone(),
                expected: state.dtype.to_string(),
                actual: input.dtype().to_string(),
            });
        };

        Ok(input.with_name(render_column_name(&self.name).into()))
    }
}

#[derive(Clone, Debug)]
pub struct FixedEffect {
    pub(crate) group: Vec<Arc<Factor>>,
    pub(crate) loadings: Vec<Arc<Factor>>,
    pub(crate) intercept: bool,
}

impl FixedEffect {
    pub fn group(&self) -> &[Arc<Factor>] {
        &self.group
    }

    pub fn loadings(&self) -> &[Arc<Factor>] {
        &self.loadings
    }

    pub fn intercept(&self) -> bool {
        self.intercept
    }

    pub fn render(&self) -> String {
        let group = self
            .group
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(":");

        if self.loadings.is_empty() {
            return group;
        }

        let loadings = self
            .loadings
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(", ");

        if self.intercept {
            format!("{group}[{loadings}]")
        } else {
            format!("{group}[[{loadings}]]")
        }
    }
}

/// A fitted fixed effect with its levels
#[derive(Clone, Debug)]
pub struct FittedFixedEffect {
    effect: FixedEffect,
    levels: DataFrame,
}

impl FittedFixedEffect {
    pub(crate) fn new(term: &Term) -> Option<Self> {
        let grouped = term.as_factor()?.call()?;
        let encoder = grouped.inputs().next()?.call()?;
        let Transform::F(integer) = encoder.transform else {
            return None;
        };
        Some(Self {
            effect: term.as_fixed_effect()?,
            levels: integer.state()?.levels(),
        })
    }

    pub fn effect(&self) -> &FixedEffect {
        &self.effect
    }

    /// The fitted levels. The code of a level is its row index in this frame
    pub fn levels(&self) -> &DataFrame {
        &self.levels
    }

    /// The short name of each level as a regressor, such as `f::a:g::1`
    pub fn level_names(&self) -> Vec<String> {
        let variables = self.effect.group.iter().map(|factor| factor.render());
        let variables = variables.zip(self.levels.columns()).collect::<Vec<_>>();
        (0..self.levels.height())
            .map(|row| {
                let parts = variables.iter().map(|(variable, levels)| {
                    let level = levels.get(row).expect("the row is in bounds");
                    let level = Scalar::new(levels.dtype().clone(), level.into_static());
                    render_level(variable, &level)
                });
                parts.collect::<Vec<_>>().join(":")
            })
            .collect()
    }
}

/// A built fixed effect with observation codes, evaluated loadings, and fitted levels
#[derive(Clone, Debug)]
pub struct BuiltFixedEffect {
    fitted: FittedFixedEffect,
    codes: Column,
    loadings: DataFrame,
}

impl BuiltFixedEffect {
    pub(crate) fn new(term: &Term, data: &[Column]) -> Option<Self> {
        let fitted = FittedFixedEffect::new(term)?;
        let (codes, loadings) = data.split_first()?;
        let loadings = DataFrame::new(codes.len(), loadings.to_vec())
            .expect("the columns of a built term have the same height and unique names");

        Some(Self {
            fitted,
            codes: codes.clone(),
            loadings,
        })
    }

    pub fn effect(&self) -> &FixedEffect {
        &self.fitted.effect
    }

    pub fn codes(&self) -> &Column {
        &self.codes
    }

    pub fn loadings(&self) -> &DataFrame {
        &self.loadings
    }

    pub fn intercept(&self) -> bool {
        self.effect().intercept
    }

    /// The fitted levels. The code of a level is its row index in this frame
    pub fn levels(&self) -> &DataFrame {
        &self.fitted.levels
    }

    pub fn render(&self) -> String {
        self.effect().render()
    }
}

#[derive(Debug, PartialEq)]
pub struct Factor {
    pub(crate) kind: FactorKind,
}

#[derive(Debug, PartialEq)]
pub(crate) enum FactorKind {
    Literal(Scalar),
    Variable(Fit<VariableDefinition, VariableState>),
    Call {
        transform: Transform,
        arguments: Vec<Arc<Factor>>,
    },
}

impl From<&str> for Factor {
    fn from(value: &str) -> Self {
        Self {
            kind: FactorKind::Variable(Fit::Unfitted(VariableDefinition {
                name: value.to_owned(),
            })),
        }
    }
}

impl Factor {
    /// Builds a call in its canonical form
    pub(crate) fn from_call(transform: Transform, mut arguments: Vec<Arc<Factor>>) -> Self {
        if !transform.argument_count().accepts(arguments.len()) {
            // Flattening `add(add(x, z))` would hide that an argument is missing
        } else if transform.commutes() {
            arguments = arguments
                .iter()
                .flat_map(|argument| argument.flatten(&transform))
                .cloned()
                .collect();
            sort_factors(&mut arguments);
        } else if transform.associates_left() {
            arguments = [arguments[0].flatten(&transform), &arguments[1..]].concat();
        }
        Self {
            kind: FactorKind::Call {
                transform,
                arguments,
            },
        }
    }

    /// The arguments of a valid call of `transform`, or else the factor itself
    fn flatten(self: &Arc<Self>, transform: &Transform) -> &[Arc<Self>] {
        match self.call() {
            Some(call)
                if call.transform == transform
                    && transform.argument_count().accepts(call.inputs.len()) =>
            {
                call.inputs
            }
            _ => std::slice::from_ref(self),
        }
    }

    pub fn column(&self) -> Option<&str> {
        match &self.kind {
            FactorKind::Variable(variable) => Some(variable.definition().name()),
            _ => None,
        }
    }

    pub fn literal(&self) -> Option<&Scalar> {
        match &self.kind {
            FactorKind::Literal(value) => Some(value),
            _ => None,
        }
    }

    /// Whether `other` is this factor; fitted factors have state and are compared by identity
    fn is_same(self: &Arc<Self>, other: &Arc<Self>) -> bool {
        if self.is_fitted() {
            Arc::ptr_eq(self, other)
        } else {
            self == other
        }
    }

    fn is_fitted(&self) -> bool {
        match &self.kind {
            FactorKind::Literal(_) => false,
            FactorKind::Variable(variable) => variable.state().is_some(),
            FactorKind::Call { arguments, .. } => {
                arguments.iter().any(|argument| argument.is_fitted())
            }
        }
    }

    fn expands(&self) -> Result<bool, TransformError> {
        let expands = match &self.kind {
            FactorKind::Literal(_) | FactorKind::Variable(_) => false,
            FactorKind::Call { transform, .. } => {
                matches!(transform.components()?, Components::Expanded(_))
            }
        };
        Ok(expands)
    }

    fn collect_factors<'a>(self: &'a Arc<Self>, output: &mut Vec<&'a Arc<Self>>) {
        if let FactorKind::Call { arguments, .. } = &self.kind {
            for argument in arguments {
                argument.collect_factors(output);
            }
        }
        output.push(self);
    }

    pub fn call(&self) -> Option<TransformCall<'_>> {
        match &self.kind {
            FactorKind::Call {
                transform,
                arguments,
            } => Some(TransformCall {
                transform,
                inputs: arguments,
            }),
            _ => None,
        }
    }

    fn is_categorical(&self) -> bool {
        matches!(
            self.kind,
            FactorKind::Call {
                transform: Transform::C(_),
                ..
            }
        )
    }

    pub(crate) fn as_categorical(&self) -> Option<(&Factor, &CategoricalState)> {
        let FactorKind::Call {
            transform: Transform::C(categorical),
            arguments,
        } = &self.kind
        else {
            return None;
        };
        Some((arguments.first()?, categorical.state()?))
    }

    /// How many stateful transforms are nested in this factor, e.g., 2 for `scale(log(center(x)))`
    fn stateful_depth(&self) -> usize {
        match &self.kind {
            FactorKind::Literal(_) | FactorKind::Variable(_) => 0,
            FactorKind::Call {
                transform,
                arguments,
            } => {
                arguments
                    .iter()
                    .map(|argument| argument.stateful_depth())
                    .max()
                    .unwrap_or(0)
                    + usize::from(!transform.is_stateless())
            }
        }
    }

    fn is_constant(&self) -> bool {
        self.is_determined_by(&[])
    }

    pub(crate) fn is_determined_by(&self, factors: &[Arc<Factor>]) -> bool {
        factors.iter().any(|factor| factor.as_ref() == self)
            || match &self.kind {
                FactorKind::Literal(_) => true,
                FactorKind::Variable(_) => false,
                FactorKind::Call { arguments, .. } => arguments
                    .iter()
                    .all(|argument| argument.is_determined_by(factors)),
            }
    }

    fn column_metadata(
        self: &Arc<Self>,
        arguments: &[&FittedFactor],
    ) -> Result<Vec<ColumnMetadata>, TransformError> {
        let (transform, components) = match &self.kind {
            FactorKind::Literal(_) | FactorKind::Variable(_) => {
                return Ok(vec![ColumnMetadata {
                    name: self.render().into(),
                    contributions: vec![FactorContribution {
                        factor: Arc::clone(self),
                        key: None,
                        component: Component::default(),
                    }],
                }]);
            }
            FactorKind::Call {
                transform: Transform::Interaction(interaction),
                ..
            } => {
                let state = interaction.fitted_state()?;
                let [left, right] = arguments else {
                    unreachable!("an interaction has two arguments");
                };
                // Interactions are column names joined by `:`
                return Ok(state
                    .pairs(&left.metadata, &right.metadata)
                    .into_iter()
                    .map(|(left, right)| ColumnMetadata {
                        name: format!("{}:{}", left.name, right.name).into(),
                        contributions: left
                            .contributions
                            .iter()
                            .chain(&right.contributions)
                            .cloned()
                            .collect(),
                    })
                    .collect());
            }
            FactorKind::Call { transform, .. } => (transform, transform.components()?),
        };
        let names = arguments
            .iter()
            .flat_map(|argument| &argument.metadata)
            .map(|column| column.name.as_str())
            .collect::<Vec<_>>();
        Ok(components
            .into_vec()
            .into_iter()
            .map(|(key, component)| ColumnMetadata {
                name: transform.column_name(&names, key.as_ref()),
                contributions: vec![FactorContribution {
                    factor: Arc::clone(self),
                    key,
                    component,
                }],
            })
            .collect())
    }

    fn validate(&self) -> Result<(), ValidationError> {
        match &self.kind {
            FactorKind::Variable(_) | FactorKind::Literal(_) => Ok(()),
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let expected = transform.argument_count();

                if !expected.accepts(arguments.len()) {
                    return Err(ValidationError::InvalidArgumentCount {
                        call: self.render(),
                        expected,
                        actual: arguments.len(),
                    });
                }

                for argument in arguments {
                    argument.validate()?;
                }

                Ok(())
            }
        }
    }

    /// Encode string, categorical or enum variable as `C(variable)`
    fn lower(factor: &Arc<Self>, data: &DataFrame) -> Result<Arc<Self>, TransformError> {
        let FactorKind::Variable(variable) = &factor.kind else {
            return Ok(Arc::clone(factor));
        };
        let column = data.column(variable.definition().name())?;
        if !matches!(
            column.dtype(),
            DataType::String | DataType::Categorical(..) | DataType::Enum(..)
        ) {
            return Ok(Arc::clone(factor));
        }

        Ok(Arc::new(Self {
            kind: FactorKind::Call {
                transform: Transform::C(Fit::Unfitted(CategoricalDefinition::new(None, None))),
                arguments: vec![Arc::clone(factor)],
            },
        }))
    }

    pub fn render(&self) -> String {
        self.render_with_key(None)
    }

    fn render_with_key(&self, key: Option<&ComponentKey>) -> String {
        match &self.kind {
            FactorKind::Variable(variable) => render_column_name(&variable.definition().name),
            FactorKind::Literal(value) => render_literal(value),
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| argument.render())
                    .collect::<Vec<_>>();
                let names = arguments.iter().map(String::as_str).collect::<Vec<_>>();
                transform.column_name(&names, key).to_string()
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TransformCall<'a> {
    pub(crate) transform: &'a Transform,
    inputs: &'a [Arc<Factor>],
}

impl<'a> TransformCall<'a> {
    pub fn name(&self) -> &'a str {
        self.transform.name()
    }

    pub fn inputs(&self) -> impl Iterator<Item = &'a Arc<Factor>> + 'a {
        self.inputs.iter()
    }

    pub fn parameters(&self) -> BTreeMap<&'a str, ParameterValue> {
        self.transform.parameters()
    }

    pub fn state(&self) -> Option<TransformState> {
        self.transform.state()
    }
}

#[derive(Clone, Debug)]
pub struct Term {
    kind: TermKind,
}

#[derive(Clone, Debug)]
enum TermKind {
    Intercept,
    Factor(Arc<Factor>),
    Interaction {
        factors: Vec<Arc<Factor>>,
        interaction: Arc<Factor>,
    },
}

// Terms store their factors sorted, so a:b equals b:a
impl PartialEq for Term {
    fn eq(&self, other: &Self) -> bool {
        self.factors() == other.factors()
    }
}

impl FromIterator<Arc<Factor>> for Term {
    fn from_iter<T: IntoIterator<Item = Arc<Factor>>>(factors: T) -> Self {
        let mut factors = collect_unique(factors);
        sort_factors(&mut factors);
        let kind = match factors.as_slice() {
            [] => TermKind::Intercept,
            [factor] => TermKind::Factor(Arc::clone(factor)),
            _ => TermKind::Interaction {
                interaction: interaction(&factors),
                factors,
            },
        };
        Self { kind }
    }
}

/// Sorts `factors` categorical first and then lexicographically by rendered string
fn sort_factors(factors: &mut [Arc<Factor>]) {
    factors.sort_by_cached_key(|factor| (!factor.is_categorical(), factor.render()));
}

/// The unfitted interaction of two or more `factors`
fn interaction(factors: &[Arc<Factor>]) -> Arc<Factor> {
    // The unfitted interaction of `left` and `right`
    let interact = |left: Arc<Factor>, right: Arc<Factor>| {
        Arc::new(Factor {
            kind: FactorKind::Call {
                transform: Transform::Interaction(Fit::Unfitted(InteractionDefinition)),
                arguments: vec![left, right],
            },
        })
    };
    // The categorical factors and the numeric factors are each reduced to their interaction, and
    // the categorical part is the left argument of the interaction of the two parts
    let (categorical, numeric): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| factor.is_categorical());
    [categorical, numeric]
        .into_iter()
        .filter_map(|part| part.into_iter().reduce(interact))
        .reduce(interact)
        .expect("two or more factors have an interaction")
}

impl FromIterator<Factor> for Term {
    fn from_iter<T: IntoIterator<Item = Factor>>(factors: T) -> Self {
        factors.into_iter().map(Arc::new).collect()
    }
}

impl From<Factor> for Term {
    fn from(factor: Factor) -> Self {
        std::iter::once(factor).collect()
    }
}

impl Term {
    const INTERCEPT_COLUMN_NAME: &'static str = "1";

    fn fixed_effect(
        group: Vec<Arc<Factor>>,
        mut loadings: Vec<Arc<Factor>>,
        intercept: bool,
    ) -> Self {
        // Loadings are sorted like the factors of a term, so g[x, z] equals g[z, x]
        sort_factors(&mut loadings);
        let group = Arc::new(Factor {
            kind: FactorKind::Call {
                transform: Transform::F(Fit::Unfitted(IntegerEncodingDefinition)),
                arguments: group,
            },
        });

        Self::from(Factor {
            kind: FactorKind::Call {
                transform: Transform::G(GroupedTransform::new(intercept, loadings.len())),
                arguments: std::iter::once(group).chain(loadings).collect(),
            },
        })
    }

    pub fn as_fixed_effect(&self) -> Option<FixedEffect> {
        // A fixed-effect is defined by the composition of internal transforms G(F(...))
        let FactorKind::Call {
            transform: Transform::G(grouped),
            arguments,
        } = &self.as_factor()?.kind
        else {
            return None;
        };

        let (encoder, loadings) = arguments.as_slice().split_first()?;

        let FactorKind::Call {
            transform: Transform::F(_),
            arguments: group,
        } = &encoder.kind
        else {
            return None;
        };

        Some(FixedEffect {
            group: group.clone(),
            loadings: loadings.to_vec(),
            intercept: grouped.intercept(),
        })
    }

    /// Combines `self` and `other` if they are equal or fixed effects of the same group
    fn absorb(&self, other: &Self) -> Option<Self> {
        if self == other {
            return Some(self.clone());
        }
        match (self.as_fixed_effect(), other.as_fixed_effect()) {
            (Some(effect), Some(other)) if effect.group == other.group => {
                let loadings = effect.loadings.iter().chain(other.loadings.iter());
                Some(Self::fixed_effect(
                    effect.group,
                    collect_unique(loadings.cloned()),
                    effect.intercept || other.intercept,
                ))
            }
            _ => None,
        }
    }

    pub fn factors(&self) -> &[Arc<Factor>] {
        match &self.kind {
            TermKind::Intercept => &[],
            TermKind::Factor(factor) => std::slice::from_ref(factor),
            TermKind::Interaction { factors, .. } => factors,
        }
    }

    /// The source factor for a term's columns
    pub(crate) fn source(&self) -> Option<&Arc<Factor>> {
        match &self.kind {
            TermKind::Intercept => None,
            TermKind::Factor(factor) => Some(factor),
            TermKind::Interaction { interaction, .. } => Some(interaction),
        }
    }

    /// The columns that the term reads
    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        input_names(&[self])
    }

    pub(crate) fn all_factors(&self) -> Vec<&Arc<Factor>> {
        let mut factors = Vec::new();
        if let Some(source) = self.source() {
            source.collect_factors(&mut factors);
        }
        factors
    }

    pub(crate) fn intercept() -> Self {
        Self {
            kind: TermKind::Intercept,
        }
    }

    pub(crate) fn as_factor(&self) -> Option<&Factor> {
        match &self.kind {
            TermKind::Factor(factor) => Some(factor),
            TermKind::Intercept | TermKind::Interaction { .. } => None,
        }
    }

    fn is_intercept(&self) -> bool {
        matches!(self.kind, TermKind::Intercept)
    }

    pub fn render(&self) -> String {
        if self.is_intercept() {
            return "1".to_owned();
        }

        self.factors()
            .iter()
            .map(|factor| factor.render())
            .collect::<Vec<_>>()
            .join(":")
    }

    fn interact(&self, right: &Term) -> Term {
        self.factors()
            .iter()
            .chain(right.factors())
            .cloned()
            .collect()
    }

    fn validate(&self) -> Result<(), ValidationError> {
        for factor in self.factors() {
            factor.validate()?;
            // A constant would duplicate the intercept
            if factor.is_constant() {
                return Err(ValidationError::ConstantFactor(factor.render()));
            }
        }
        Ok(())
    }

    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        self.factors()
            .iter()
            .map(|factor| Factor::lower(factor, data))
            .collect()
    }

    fn fitted(&self, fitted: &[&FittedFactor]) -> FittedTerm {
        let lookup = |factor: &Arc<Factor>| {
            fitted
                .iter()
                .find(|fitted| factor.is_same(&fitted.factor))
                .expect("factor must be transformed before its consumer")
        };
        let kind = match &self.kind {
            TermKind::Intercept => TermKind::Intercept,
            TermKind::Factor(factor) => TermKind::Factor(Arc::clone(&lookup(factor).factor)),
            TermKind::Interaction {
                factors,
                interaction,
            } => TermKind::Interaction {
                factors: factors
                    .iter()
                    .map(|factor| Arc::clone(&lookup(factor).factor))
                    .collect(),
                interaction: Arc::clone(&lookup(interaction).factor),
            },
        };
        let columns = match self.source() {
            Some(source) => lookup(source).metadata.clone(),
            None => vec![ColumnMetadata::intercept()],
        };
        FittedTerm {
            term: Self { kind },
            selected: (0..columns.len())
                .filter(|&position| columns[position].is_kept())
                .collect(),
            columns,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Expression {
    terms: Vec<Term>,
    children: Vec<Formula>,
}

// Expression identity ignores term order.
// This comparison relies on expressions containing no duplicate terms.
impl PartialEq for Expression {
    fn eq(&self, other: &Self) -> bool {
        self.terms.len() == other.terms.len()
            && self.terms.iter().all(|term| other.terms.contains(term))
            && self.children == other.children
    }
}

impl FromIterator<Term> for Expression {
    fn from_iter<T: IntoIterator<Item = Term>>(terms: T) -> Self {
        Self::new(terms, Vec::new())
    }
}

impl From<Term> for Expression {
    fn from(term: Term) -> Self {
        Self::new(Vec::from([term]), Vec::new())
    }
}

impl Expression {
    pub(crate) fn new(terms: impl IntoIterator<Item = Term>, children: Vec<Formula>) -> Self {
        let empty = Self {
            terms: Vec::new(),
            children,
        };
        empty.merge(terms)
    }

    fn merge(mut self, terms: impl IntoIterator<Item = Term>) -> Self {
        for term in terms {
            let found = self.terms.iter_mut().find_map(|existing| {
                let combined = existing.absorb(&term)?;
                Some((existing, combined))
            });
            match found {
                Some((existing, combined)) => *existing = combined,
                None => self.terms.push(term),
            }
        }
        // Sort the intercept first
        self.terms.sort_by_key(|term| !term.is_intercept());
        self
    }

    /// Sorts terms by their number of factors, e.g. `a + b + a:b + c` as `a + b + c + a:b`.
    /// Terms with the same number stay in order.
    fn sort_by_size(mut self) -> Self {
        self.terms.sort_by_key(|term| term.factors().len());
        self
    }

    fn render(&self) -> String {
        self.terms
            .iter()
            .map(Term::render)
            .chain(self.children.iter().map(|child| {
                // Nested formulas always have a response
                let response = if child.expressions[&Role::Dependent].is_empty() {
                    "0 ~ "
                } else {
                    ""
                };
                format!("[{response}{child}]")
            }))
            .collect::<Vec<_>>()
            .join(" + ")
    }

    /// Whether the only term reads a column, unlike the constants `1` and `log(2)`
    pub(crate) fn is_one_regressor(&self) -> bool {
        matches!(self.terms.as_slice(), [term] if !input_names(&[term]).is_empty())
    }

    fn has_intercept(&self) -> bool {
        self.terms.iter().any(Term::is_intercept)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.children.is_empty()
    }

    fn validate(&self) -> Result<(), ValidationError> {
        for term in &self.terms {
            term.validate()?;
        }

        for child in &self.children {
            child.validate()?;
        }

        Ok(())
    }

    /// Lowers each factor as in [`Factor::lower`]
    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        let terms = self
            .terms
            .iter()
            .map(|term| term.lower(data))
            .collect::<Result<Vec<_>, _>>()?;
        let children = self
            .children
            .iter()
            .map(|child| child.lower(data))
            .collect::<Result<_, _>>()?;

        Ok(Self::new(terms, children))
    }

    pub(crate) fn add(mut self, other: impl Into<Self>) -> Self {
        let other = other.into();
        self.children.extend(other.children);
        self.merge(other.terms)
    }
    pub(crate) fn subtract(mut self, other: impl Into<Self>) -> Self {
        let other = other.into();
        self.terms.retain(|term| !other.terms.contains(term));
        self.children
            .retain(|child| !other.children.contains(child));
        self
    }
    pub(crate) fn interact(&self, other: &Self) -> Self {
        Self::new(
            self.terms
                .iter()
                .flat_map(|left| other.terms.iter().map(move |right| left.interact(right))),
            Vec::new(),
        )
    }
    pub(crate) fn interact_fully(self, other: Self) -> Self {
        let interactions = self.interact(&other);
        self.add(other).add(interactions)
    }
    pub(crate) fn power(self, exponent: u32) -> Self {
        // Formula interactions are idempotent, so cap exponent at number of terms
        let exponent = (exponent as usize).min(self.terms.len());
        (1..exponent).fold(self.clone(), |power, _| power.interact_fully(self.clone()))
    }

    pub(crate) fn nest(self, other: Self) -> Self {
        let factors = self
            .terms
            .iter()
            .flat_map(|term| term.factors().iter().cloned())
            .collect::<Term>();

        let combined = Self::new(
            if self.terms.is_empty() {
                vec![]
            } else {
                vec![factors]
            },
            Vec::new(),
        );
        let interactions = combined.interact(&other);
        self.add(interactions)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Formula {
    pub(crate) expressions: BTreeMap<Role, Expression>,
}

impl Formula {
    /// The formula without a response and fixed effects
    pub(crate) fn from_regressors(regressors: Expression) -> Self {
        let empty = || Expression::from_iter([]);
        Self {
            expressions: BTreeMap::from([
                (Role::Dependent, empty()),
                (Role::Independent, regressors),
                (Role::FixedEffect, empty()),
            ]),
        }
    }

    pub fn terms(&self, role: Role) -> &[Term] {
        self.expressions
            .get(&role)
            .map_or(&[], |expression| &expression.terms)
    }

    pub fn children(&self, role: Role) -> &[Formula] {
        self.expressions
            .get(&role)
            .map_or(&[], |expression| &expression.children)
    }

    pub fn fixed_effects(&self) -> impl Iterator<Item = FixedEffect> {
        self.terms(Role::FixedEffect)
            .iter()
            .filter_map(Term::as_fixed_effect)
    }

    /// The first stages of a model with instruments, `y ~ x + [endogenous ~ instruments]`
    ///
    /// Each endogenous variable is regressed on all exogenous terms: first the regressors
    /// outside of the blocks, then the instruments of every block, and the fixed effects.
    /// Only the intercept of the outer formula counts, not those of the blocks.
    pub fn first_stages(&self) -> Formulas {
        let blocks = self.children(Role::Independent);
        let mut exogenous = Expression::from_iter(self.terms(Role::Independent).iter().cloned());
        let mut fixed_effects = self.expressions[&Role::FixedEffect].clone();
        for block in blocks {
            let instruments = block.expressions[&Role::Independent].clone();
            exogenous = exogenous.add(instruments.subtract(Term::intercept()));
            fixed_effects = fixed_effects.add(block.expressions[&Role::FixedEffect].clone());
        }

        let endogenous = blocks.iter().flat_map(|block| block.terms(Role::Dependent));
        endogenous
            .map(|term| Formula {
                expressions: BTreeMap::from([
                    (Role::Dependent, term.clone().into()),
                    (Role::Independent, exogenous.clone()),
                    (Role::FixedEffect, fixed_effects.clone()),
                ]),
            })
            .collect()
    }

    pub(crate) fn validate(&self) -> Result<(), ValidationError> {
        self.expressions
            .iter()
            .try_for_each(|(_, expression)| expression.validate())
    }

    fn reject_duplicate_terms(&self) -> Result<(), ValidationError> {
        let expressions = self.expressions.iter().collect::<Vec<_>>();
        for (index, &(&first, expression)) in expressions.iter().enumerate() {
            for &(&second, other) in &expressions[index + 1..] {
                if let Some(term) = expression
                    .terms
                    .iter()
                    .find(|term| other.terms.contains(term))
                {
                    return Err(ValidationError::DuplicateTerm {
                        term: term.render(),
                        roles: [first, second],
                    });
                }
            }
        }
        // Each multi-stage child is a separate formula
        self.expressions
            .values()
            .flat_map(|expression| &expression.children)
            .try_for_each(Formula::reject_duplicate_terms)
    }

    fn lower(&self, data: &DataFrame) -> Result<Self, TransformError> {
        let expressions = self
            .expressions
            .iter()
            .map(|(&role, expression)| {
                let lowered = expression.lower(data)?;
                // Lowering can remove factors, such as one of `C(a):a`
                let sorted = match role {
                    Role::Independent => lowered.sort_by_size(),
                    Role::Dependent | Role::FixedEffect => lowered,
                };
                Ok((role, sorted))
            })
            .collect::<Result<_, TransformError>>()?;

        Ok(Self { expressions })
    }

    pub(crate) fn fitted(
        &self,
        factors: &[&FittedFactor],
        selection: &ColumnSelection,
    ) -> FittedFormula {
        let fixed_effects = self.fixed_effects().collect::<Vec<_>>();
        let expressions = self
            .expressions
            .iter()
            .map(|(&role, expression)| {
                let terms = expression
                    .terms
                    .iter()
                    .map(|term| term.fitted(factors))
                    .collect::<Vec<_>>();
                let terms = match role {
                    Role::Independent => selection.select(terms, &fixed_effects),
                    Role::Dependent | Role::FixedEffect => selection.select(terms, &[]),
                };
                let children = expression
                    .children
                    .iter()
                    .map(|child| child.fitted(factors, selection))
                    .collect();
                (role, FittedExpression { terms, children })
            })
            .collect();

        FittedFormula {
            formula: self.clone(),
            expressions,
            selection: *selection,
        }
    }

    /// The columns that the formula reads, including those of its child formulas
    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        input_names(&self.all_terms())
    }

    fn collect_terms<'a>(&'a self, output: &mut Vec<&'a Term>) {
        for expression in self.expressions.values() {
            output.extend(&expression.terms);
        }
        for expression in self.expressions.values() {
            for child in &expression.children {
                child.collect_terms(output);
            }
        }
    }

    pub(crate) fn all_terms(&self) -> Vec<&Term> {
        let mut terms = Vec::new();
        self.collect_terms(&mut terms);
        terms
    }
}

impl std::fmt::Display for Formula {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let dependent = &self.expressions[&Role::Dependent];
        let independent = &self.expressions[&Role::Independent];
        let fixed_effects = self
            .fixed_effects()
            .map(|effect| effect.render())
            .collect::<Vec<_>>();

        // A formula without a response is written as its right-hand side
        if !dependent.is_empty() {
            write!(f, "{} {FORMULA_SEPARATOR} ", dependent.render())?;
        }

        // Don't render the implicit intercept unless the formula would otherwise be empty
        let intercept = Expression::from(Term::intercept());
        if *independent == intercept {
            write!(f, "1")?;
        } else if independent.is_empty() {
            write!(f, "-1")?;
        } else if independent.has_intercept() {
            write!(f, "{}", independent.clone().subtract(intercept).render())?;
        } else {
            write!(f, "{} - 1", independent.render())?;
        }

        if !fixed_effects.is_empty() {
            write!(f, " {PIPE_SEPARATOR} {}", fixed_effects.join(" + "))?;
        }

        Ok(())
    }
}

#[derive(Debug, PartialEq)]
pub struct Formulas {
    formulas: Vec<Formula>,
}

impl Formulas {
    pub(crate) fn new(formulas: Vec<Formula>) -> Self {
        Self { formulas }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Formula> {
        self.formulas.iter()
    }

    pub fn len(&self) -> usize {
        self.formulas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.formulas.is_empty()
    }

    pub fn input_names(&self) -> BTreeSet<PlSmallStr> {
        self.iter().flat_map(Formula::input_names).collect()
    }

    pub fn get_by_str<'a>(&self, source: &'a str) -> ParseResult<'a, Option<&Formula>> {
        let query = parse_one(source, &UserTransforms::from_formulas(self.iter()))?;
        Ok(self.iter().find(|formula| **formula == query))
    }

    pub fn fit(
        &self,
        data: &DataFrame,
        selection: ColumnSelection,
    ) -> Result<BuiltFormulas, ModelError> {
        for formula in &self.formulas {
            formula.validate()?;
        }
        // Lower bare string, categorical and enum columns to `C`
        let lowered = self
            .formulas
            .iter()
            .map(|formula| formula.lower(data))
            .collect::<Result<Vec<_>, _>>()?;
        for formula in &lowered {
            formula.reject_duplicate_terms()?;
        }
        let terms = lowered
            .iter()
            .flat_map(Formula::all_terms)
            .collect::<Vec<_>>();

        // Fit factors once across every formula
        let factors = evaluate_terms(&terms, data, Mode::Fit)?;

        let fitted = factors.fitted();
        let formulas = lowered
            .iter()
            .map(|formula| formula.fitted(&fitted, &selection))
            .collect();
        Ok(BuiltFormulas::build(formulas, factors))
    }
}

pub fn parse_one<'a>(source: &'a str, transforms: &UserTransforms) -> ParseResult<'a, Formula> {
    let mut formulas = crate::parse_many([source], transforms)?;
    if formulas.len() == 1 {
        return Ok(formulas.formulas.pop().expect("exactly one formula"));
    }

    fail::<_, _, ContextError>
        .context(StrContext::Expected(StrContextValue::Description(
            "exactly one formula",
        )))
        .parse(Input {
            input: source,
            state: UserTransforms::default(),
        })
}

impl FromIterator<Formula> for Formulas {
    fn from_iter<T: IntoIterator<Item = Formula>>(formulas: T) -> Self {
        Self::new(formulas.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Formulas {
    type Item = &'a Formula;
    type IntoIter = std::slice::Iter<'a, Formula>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug)]
pub enum ValidationError {
    InvalidArgumentCount {
        call: String,
        expected: ArgumentCount,
        actual: usize,
    },
    InvalidTransformComposition,
    ConstantFactor(String),
    /// A term that occurs in two roles of one formula
    DuplicateTerm {
        term: String,
        roles: [Role; 2],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ComponentKey {
    Scalar(Scalar),
    Tuple(Vec<ComponentKey>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Components<T> {
    /// One column, e.g., `log(x)`
    Single(T),
    /// Multiple columns, e.g., `poly(x, degree=2)[1]` and `poly(x, degree=2)[2]`
    Expanded(Vec<(ComponentKey, T)>),
}

impl<T> Components<T> {
    pub(crate) fn map<U>(self, mut convert: impl FnMut(T) -> U) -> Components<U> {
        match self {
            Self::Single(value) => Components::Single(convert(value)),
            Self::Expanded(values) => {
                let values = values.into_iter();
                Components::Expanded(values.map(|(key, value)| (key, convert(value))).collect())
            }
        }
    }

    pub(crate) fn into_vec(self) -> Vec<(Option<ComponentKey>, T)> {
        match self {
            Self::Single(value) => vec![(None, value)],
            Self::Expanded(values) => {
                let values = values.into_iter();
                values.map(|(key, value)| (Some(key), value)).collect()
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ColumnMetadata {
    pub(crate) name: PlSmallStr,
    contributions: Vec<FactorContribution>,
}

/// One column of a factor
#[derive(Clone, Debug)]
pub(crate) struct Component {
    /// The levels that the column holds. Empty if the factor isn't categorical
    pub(crate) levels: Vec<usize>,
    /// Whether the column is kept, not omitted
    pub(crate) kept: bool,
}

impl Default for Component {
    fn default() -> Self {
        Self {
            levels: Vec::new(),
            kept: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FactorContribution {
    factor: Arc<Factor>,
    key: Option<ComponentKey>,
    component: Component,
}

impl FactorContribution {
    pub fn factor(&self) -> &Arc<Factor> {
        &self.factor
    }

    pub fn key(&self) -> Option<&ComponentKey> {
        self.key.as_ref()
    }

    pub(crate) fn levels(&self) -> &[usize] {
        &self.component.levels
    }

    pub fn render(&self) -> String {
        self.factor.render_with_key(self.key())
    }

    /// Renders a level of `C` with `render_level`, and any other part in full
    fn short_name(&self) -> String {
        match (&self.factor.kind, self.key()) {
            (
                FactorKind::Call {
                    transform: Transform::C(_),
                    arguments,
                },
                Some(ComponentKey::Scalar(level)),
            ) => render_level(&arguments[0].render(), level),
            _ => self.render(),
        }
    }
}

impl ColumnMetadata {
    fn intercept() -> Self {
        Self {
            name: Term::INTERCEPT_COLUMN_NAME.into(),
            contributions: Vec::new(),
        }
    }

    pub(crate) fn contributions(&self) -> &[FactorContribution] {
        &self.contributions
    }

    /// Whether none of the column's levels are omitted
    fn is_kept(&self) -> bool {
        let mut contributions = self.contributions.iter();
        contributions.all(|contribution| contribution.component.kept)
    }
}

#[derive(Debug)]
pub(crate) struct FittedFactor {
    factor: Arc<Factor>,
    metadata: Vec<ColumnMetadata>,
}

impl FittedFactor {
    fn new(factor: Arc<Factor>, arguments: &[&FittedFactor]) -> Result<Self, ModelError> {
        let metadata = factor.column_metadata(arguments)?;
        Ok(Self { factor, metadata })
    }
}

#[derive(Debug)]
pub(crate) struct BuiltFactor {
    fitted: FittedFactor,
    output: FactorData,
    built: Mutex<BTreeMap<usize, Column>>,
}

impl BuiltFactor {
    pub(crate) fn values(&self) -> &[Column] {
        self.output.values()
    }

    /// The columns at `positions`
    pub(crate) fn columns(&self, positions: &BTreeSet<usize>) -> Result<Vec<Column>, ModelError> {
        let values = self.output.values();
        let Some(codes) = self.output.codes() else {
            let columns = positions
                .iter()
                .map(|&position| &values[position])
                .map(|column| numeric_column(column.name(), column));
            return call_result(&self.fitted.factor, columns.collect::<Result<_, _>>());
        };
        let mut built = self.built.lock().expect("building doesn't panic");
        let missing = positions
            .iter()
            .copied()
            .filter(|position| !built.contains_key(position))
            .collect::<BTreeSet<_>>();

        let columns = match values {
            [] => codes.indicators(&missing),
            values => codes.products(values, &missing),
        };
        let columns = call_result(&self.fitted.factor, columns)?.into_columns();
        for (position, column) in missing.into_iter().zip(columns) {
            let name = self.fitted.metadata[position].name.clone();
            built.insert(position, column.with_name(name));
        }
        let columns = positions.iter().map(|position| built[position].clone());
        Ok(columns.collect())
    }

    fn new(fitted: FittedFactor, output: FactorData) -> Self {
        assert_eq!(
            output.width(),
            fitted
                .metadata
                .iter()
                .filter(|column| column.is_kept())
                .count(),
            "a factor has one name for each of its columns",
        );
        let output = match output.codes() {
            Some(_) => output,
            None => output.with_names(fitted.metadata.iter().map(|column| column.name.clone())),
        };
        Self {
            fitted,
            output,
            built: Mutex::default(),
        }
    }
}

/// The factors of one `fit` or `transform`
#[derive(Debug)]
pub(crate) struct BuiltFactors {
    factors: Vec<BuiltFactor>,
    pub(crate) valid: Bitmap,
}

impl BuiltFactors {
    pub(crate) fn get(&self, factor: &Arc<Factor>) -> &BuiltFactor {
        lookup_factor(&self.factors, factor)
    }

    pub(crate) fn fitted(&self) -> Vec<&FittedFactor> {
        self.factors.iter().map(|factor| &factor.fitted).collect()
    }
}

#[derive(Clone, Debug)]
pub struct FittedTerm {
    term: Term,
    columns: Vec<ColumnMetadata>,
    pub(crate) selected: BTreeSet<usize>,
}

impl FittedTerm {
    pub(crate) fn select_columns(mut self, kept: &BTreeSet<PlSmallStr>) -> Self {
        self.selected
            .retain(|&position| kept.contains(&self.columns[position].name));
        self
    }

    /// The columns including those that are omitted or not selected
    pub(crate) fn all_columns(&self) -> &[ColumnMetadata] {
        &self.columns
    }

    pub(crate) fn selected_columns(&self) -> impl Iterator<Item = (&Term, &ColumnMetadata)> {
        let positions = self.selected.iter();
        positions.map(|&position| (&self.term, &self.columns[position]))
    }

    pub fn factors(&self) -> &[Arc<Factor>] {
        self.term.factors()
    }

    pub fn term(&self) -> &Term {
        &self.term
    }

    pub fn columns(&self) -> impl Iterator<Item = FormulaColumn<'_>> {
        self.selected_columns()
            .map(|(term, metadata)| FormulaColumn { term, metadata })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FittedExpression {
    terms: Vec<FittedTerm>,
    children: Vec<FittedFormula>,
}

impl FittedExpression {
    pub(crate) fn columns(&self) -> impl Iterator<Item = FormulaColumn<'_>> {
        self.terms.iter().flat_map(FittedTerm::columns)
    }

    pub(crate) fn terms(&self) -> &[FittedTerm] {
        &self.terms
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.terms.is_empty() && self.children.is_empty()
    }

    pub(crate) fn children(&self) -> &[FittedFormula] {
        &self.children
    }

    pub(crate) fn select_terms(&self, query: &Expression) -> Result<Self, SelectionError> {
        for term in &query.terms {
            if !self.terms.iter().any(|fitted| fitted.term() == term) {
                return Err(SelectionError::MissingTerm(term.render()));
            }
        }

        let terms = self
            .terms
            .iter()
            .filter(|fitted| query.terms.contains(fitted.term()))
            .cloned()
            .collect();

        Ok(Self {
            terms,
            children: Vec::new(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FormulaColumn<'a> {
    term: &'a Term,
    metadata: &'a ColumnMetadata,
}

impl<'a> FormulaColumn<'a> {
    pub fn name(&self) -> &'a str {
        &self.metadata.name
    }

    /// A name for display, such as `g::a:x` for ``C(g)[`a`]:x``. It leaves out the parameters of
    /// `C`, so different columns can share it
    pub fn short_name(&self) -> String {
        if self.metadata.contributions.is_empty() {
            return self.name().to_owned();
        }
        let parts = self.contributions().map(FactorContribution::short_name);
        parts.collect::<Vec<_>>().join(":")
    }

    pub fn term(&self) -> &'a Term {
        self.term
    }

    pub fn contributions(&self) -> impl Iterator<Item = &'a FactorContribution> + 'a {
        self.metadata.contributions.iter()
    }
}

fn evaluate_factors(
    scheduled: &[&Arc<Factor>],
    evaluated: &[BuiltFactor],
    data: &DataFrame,
    mode: Mode,
) -> Result<Vec<BuiltFactor>, ModelError> {
    let mut new = Vec::new();
    for factor in scheduled {
        let (fitted, arguments, output) = match &factor.kind {
            FactorKind::Literal(value) => {
                let column =
                    Column::new_scalar(factor.render().into(), value.clone(), data.height());
                (None, Vec::new(), column.into())
            }
            FactorKind::Variable(variable) => {
                let column = data
                    .column(variable.definition().name())
                    .map_err(TransformError::from)?;
                let (variable, column) = variable.evaluate(column, mode)?;
                (
                    variable.map(FactorKind::Variable),
                    Vec::new(),
                    column.into(),
                )
            }
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| lookup_factor(evaluated.iter().chain(&new), argument))
                    .collect::<Vec<_>>();
                if !transform.accepts_expanding() {
                    for argument in &arguments {
                        if argument.fitted.factor.expands()? {
                            return Err(ValidationError::InvalidTransformComposition.into());
                        }
                    }
                }
                let inputs = arguments
                    .iter()
                    .map(|argument| &argument.output)
                    .collect::<Vec<_>>();
                let (transform, output) = call_result(factor, transform.evaluate(&inputs, mode))?;
                let arguments = arguments
                    .iter()
                    .map(|argument| &argument.fitted)
                    .collect::<Vec<_>>();
                let fitted = transform.map(|transform| FactorKind::Call {
                    transform,
                    arguments: arguments
                        .iter()
                        .map(|argument| Arc::clone(&argument.factor))
                        .collect(),
                });
                (fitted, arguments, output)
            }
        };
        let factor = match fitted {
            Some(kind) => Arc::new(Factor { kind }),
            None => Arc::clone(factor),
        };
        let fitted = FittedFactor::new(factor, &arguments)?;
        new.push(BuiltFactor::new(fitted, output));
    }
    Ok(new)
}

/// Saves the fitted state of each factor in `terms`, in the order `restore_factors` reads them
pub(crate) fn save_factors(terms: &[&Term], output: &mut Vec<u8>) -> Result<(), ModelError> {
    for factor in schedule_factors(terms) {
        match &factor.kind {
            FactorKind::Literal(_) => {}
            FactorKind::Variable(variable) => variable.save(output)?,
            FactorKind::Call { transform, .. } => transform.save(output)?,
        }
    }
    Ok(())
}

/// Restores the fitted state of each factor in `terms`
pub(crate) fn restore_factors(
    terms: &[&Term],
    input: &mut &[u8],
) -> Result<Vec<FittedFactor>, ModelError> {
    let mut restored = Vec::<FittedFactor>::new();
    for factor in schedule_factors(terms) {
        let (kind, arguments) = match &factor.kind {
            FactorKind::Literal(value) => (FactorKind::Literal(value.clone()), Vec::new()),
            FactorKind::Variable(variable) => {
                (FactorKind::Variable(variable.restore(input)?), Vec::new())
            }
            FactorKind::Call {
                transform,
                arguments,
            } => {
                let arguments = arguments
                    .iter()
                    .map(|argument| {
                        let fitted = restored.iter().find(|fitted| fitted.factor == *argument);
                        fitted.expect("arguments are scheduled before their call")
                    })
                    .collect::<Vec<_>>();
                let kind = FactorKind::Call {
                    transform: transform.restore(input)?,
                    arguments: arguments
                        .iter()
                        .map(|argument| Arc::clone(&argument.factor))
                        .collect(),
                };
                (kind, arguments)
            }
        };
        let fitted = FittedFactor::new(Arc::new(Factor { kind }), &arguments)?;
        restored.push(fitted);
    }
    Ok(restored)
}

fn call_result<T>(
    factor: &Factor,
    result: Result<T, impl Into<TransformError>>,
) -> Result<T, ModelError> {
    result.map_err(|error| ModelError::TransformCall {
        call: factor.render(),
        error: error.into(),
    })
}

fn schedule_factors<'a>(terms: &[&'a Term]) -> Vec<&'a Arc<Factor>> {
    let mut scheduled = Vec::<&Arc<Factor>>::new();
    for factor in terms.iter().flat_map(|term| term.all_factors()) {
        if !scheduled.iter().any(|entry| factor.is_same(entry)) {
            scheduled.push(factor);
        }
    }
    // Sort by depth of stateful transform nesting
    scheduled.sort_by_key(|factor| factor.stateful_depth());
    scheduled
}

pub(crate) fn input_names(terms: &[&Term]) -> BTreeSet<PlSmallStr> {
    terms
        .iter()
        .flat_map(|term| term.all_factors())
        .filter_map(|factor| factor.column().map(PlSmallStr::from))
        .collect()
}

pub(crate) fn evaluate_terms(
    terms: &[&Term],
    data: &DataFrame,
    mode: Mode,
) -> Result<BuiltFactors, ModelError> {
    let scheduled = schedule_factors(terms);
    let must_be_finite = scheduled
        .iter()
        .filter_map(|factor| factor.call())
        .filter(|call| !call.transform.reads_arguments_as_labels())
        .flat_map(|call| call.inputs)
        .chain(terms.iter().filter_map(|term| term.source()))
        .collect::<Vec<_>>();

    // Stateful transforms are only fitted on rows that are valid in every factor of a lower depth
    let mut factors = Vec::new();
    let mut valid = Bitmap::new_with_value(true, data.height());
    for same_depth in scheduled.chunk_by(|a, b| a.stateful_depth() == b.stateful_depth()) {
        let new = evaluate_factors(same_depth, &factors, data, mode)?;
        if let Some(rows) = valid_rows(&new, &must_be_finite)? {
            valid = &valid & &rows;
        }
        factors.extend(new);
        if valid.unset_bits() > 0 {
            for factor in same_depth {
                reject_filled_rows(factor, &factors, &must_be_finite)?;
            }
        }
        for factor in &mut factors {
            factor.output.nullify_rows(&valid);
        }
    }
    // Plain columns of labels are already encoded, and other factors need an explicit `C`
    for factor in terms.iter().flat_map(|term| term.factors()) {
        for column in lookup_factor(&factors, factor).values() {
            numeric_column(column.name(), column)?;
        }
    }
    Ok(BuiltFactors { factors, valid })
}

fn reject_filled_rows(
    factor: &Arc<Factor>,
    evaluated: &[BuiltFactor],
    must_be_finite: &[&Arc<Factor>],
) -> Result<(), ModelError> {
    let Some(TransformCall {
        transform: Transform::User(_),
        inputs,
    }) = factor.call()
    else {
        return Ok(());
    };
    // Rows with a missing or infinite argument are left out to avoid learning invalid state
    // Raise if user-defined transform makes invalid values valid to prevent silently ignoring them
    // TODO: This means that currently fillna is rejected and should happen outside of `formulars`
    let arguments = inputs.iter().map(|input| lookup_factor(evaluated, input));
    let Some(arguments) = valid_rows(arguments, must_be_finite)? else {
        return Ok(());
    };
    let output = valid_rows([lookup_factor(evaluated, factor)], must_be_finite)?
        .unwrap_or_else(|| Bitmap::new_with_value(true, arguments.len()));
    if output.intersects_with(&!&arguments) {
        let message = "returned values for rows that are left out because of missing or \
                       infinite values";
        return call_result(factor, Err(TransformError::User(message.into())));
    }
    Ok(())
}

fn valid_rows<'a>(
    factors: impl IntoIterator<Item = &'a BuiltFactor>,
    must_be_finite: &[&Arc<Factor>],
) -> Result<Option<Bitmap>, TransformError> {
    let mut validity = Vec::new();
    let mut floats = Vec::new();
    for BuiltFactor { fitted, output, .. } in factors {
        let columns = match output.codes() {
            Some(codes) => std::slice::from_ref(codes.codes()),
            None => output.values(),
        };
        let infinite = !must_be_finite.contains(&&fitted.factor);
        for column in columns {
            validity.extend(column.rechunk_validity());
            // Only floats can have invalid non-null values (nonfinite)
            if column.dtype().is_float() {
                floats.push((column, infinite));
            }
        }
    }
    validity.extend(float_validity(&floats)?);
    Ok(validity.into_iter().reduce(|left, right| &left & &right))
}

fn float_validity(floats: &[(&Column, bool)]) -> PolarsResult<Vec<Bitmap>> {
    if floats.is_empty() {
        return Ok(Vec::new());
    }
    let (columns, checks): (Vec<_>, Vec<_>) = floats
        .iter()
        .enumerate()
        .map(|(position, (column, infinite))| {
            // Two factors can have columns of the same name
            let name = PlSmallStr::from(position.to_string());
            let column = (*column).clone().with_name(name.clone());
            (column, is_valid_float(name, *infinite))
        })
        .unzip();
    // Polars evaluates the expressions of one selection in parallel
    DataFrame::new_infer_height(columns)?
        .lazy()
        .select(checks)
        .collect()?
        .columns()
        .iter()
        .map(|column| {
            Ok(column
                .bool()?
                .rechunk()
                .downcast_as_array()
                .values()
                .clone())
        })
        .collect()
}

fn is_valid_float(name: PlSmallStr, infinite: bool) -> Expr {
    Expr::Column(name).map(
        move |column| {
            let values = column
                .cast(&DataType::Float64)?
                .as_materialized_series()
                .f64()?
                .rechunk()
                .downcast_as_array()
                .values()
                .clone();
            // TODO: Use Polars' `is_finite` once a release includes https://github.com/pola-rs/polars/pull/31168
            // Branch outside the loop, so that each loop vectorizes
            let valid = if infinite {
                Bitmap::from_trusted_len_iter(values.iter().map(|value| !value.is_nan()))
            } else {
                Bitmap::from_trusted_len_iter(values.iter().map(|value| value.is_finite()))
            };
            Ok(BooleanChunked::from_bitmap(column.name().clone(), valid).into_column())
        },
        |_, field| Ok(Field::new(field.name().clone(), DataType::Boolean)),
    )
}

fn lookup_factor<'a>(
    transformed: impl IntoIterator<Item = &'a BuiltFactor>,
    factor: &Arc<Factor>,
) -> &'a BuiltFactor {
    transformed
        .into_iter()
        .find(|entry| factor.is_same(&entry.fitted.factor))
        .expect("factor must be transformed before its consumer")
}

#[derive(Clone, Debug)]
pub(crate) struct VaryingSlopes {
    pub(crate) intercept: bool,
    pub(crate) first: Arc<Factor>,
    pub(crate) rest: Vec<Arc<Factor>>,
}

impl VaryingSlopes {
    pub(crate) fn loadings(&self) -> impl Iterator<Item = &Arc<Factor>> {
        std::iter::once(&self.first).chain(self.rest.iter())
    }
}

pub(crate) fn encode_fixed_effects(
    expression: Expression,
    slopes: Option<&VaryingSlopes>,
) -> Expression {
    let intercept = slopes.is_none_or(|slopes| slopes.intercept);
    let loadings = collect_unique(
        slopes
            .into_iter()
            .flat_map(VaryingSlopes::loadings)
            .cloned(),
    );

    Expression::new(
        expression
            .terms
            .into_iter()
            .filter(|term| !term.is_intercept())
            .map(|term| Term::fixed_effect(term.factors().to_vec(), loadings.clone(), intercept)),
        expression.children,
    )
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgumentCount {
                call,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{call}: invalid argument count: expected {expected}, received {actual}",
                )
            }
            Self::InvalidTransformComposition => {
                f.write_str("an expanding transform cannot be used as a transform argument")
            }
            Self::ConstantFactor(factor) => {
                write!(f, "{factor} is constant, use the intercept `1` instead")
            }
            Self::DuplicateTerm {
                term,
                roles: [first, second],
            } => write!(
                f,
                "term {term} occurs in both roles {first:?} and {second:?}"
            ),
        }
    }
}

impl std::error::Error for ValidationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BuiltFormula;
    use crate::transform::FIT_CALLS;
    use polars::prelude::{CategoricalPhysical, Categories, FrozenCategories};

    fn formula(source: &str) -> Formula {
        parse_one(source, &UserTransforms::default()).unwrap()
    }

    /// The first model of `source`, which keeps linearly dependent columns
    fn fit(source: &str, data: &DataFrame) -> BuiltFormula {
        let models = crate::parse(source).unwrap();
        let models = models.fit(data, ColumnSelection::All).unwrap();
        models.iter().next().unwrap().clone()
    }

    fn is_rejected(source: &str, data: &DataFrame) -> bool {
        let formulas = crate::parse(source).unwrap();
        formulas.fit(data, ColumnSelection::All).is_err()
    }

    /// The columns on the right-hand side
    fn design(model: &BuiltFormula) -> DataFrame {
        let model = model.select(&[Role::Independent]).unwrap();
        model.design().unwrap()
    }

    /// The names of the columns on the right-hand side
    fn names(model: &BuiltFormula) -> Vec<&str> {
        let columns = model.fitted().columns(Role::Independent).unwrap();
        columns.map(|column| column.name()).collect()
    }

    /// A column on the right-hand side as floats
    fn values(model: &BuiltFormula, name: &str) -> Vec<Option<f64>> {
        let frame = design(model);
        let column = frame
            .column(name)
            .unwrap()
            .cast(&DataType::Float64)
            .unwrap();
        column.f64().unwrap().iter().collect()
    }

    fn variables(factors: &[Arc<Factor>]) -> Vec<&str> {
        factors
            .iter()
            .filter_map(|factor| factor.column())
            .collect()
    }

    #[test]
    fn children_belong_to_their_role() {
        let parent = formula("y ~ x + [x ~ z]");
        assert_eq!(parent.children(Role::Independent), [formula("x ~ z")]);
        assert!(parent.children(Role::Dependent).is_empty());
    }

    #[test]
    fn first_stages_regress_endogenous_variables_on_all_exogenous_terms() {
        for (source, expected) in [
            ("y ~ x", &[][..]),
            ("[a ~ z] ~ x", &[]),
            ("y ~ [a ~ z]", &["a ~ z"]),
            // The outer formula sets the intercept
            ("y ~ x + [a ~ z - 1]", &["a ~ x + z"]),
            ("y ~ x - 1 + [a ~ z]", &["a ~ x + z - 1"]),
            ("y ~ x + [a ~ z] | f", &["a ~ x + z | f"]),
            ("y ~ x + [a ~ z] | f[[w]]", &["a ~ x + z | f[[w]]"]),
            // Regressors come before instruments, and shared terms occur once
            ("y ~ x + [a ~ z + x]", &["a ~ x + z"]),
            ("y ~ x + [a + log(b) ~ z]", &["a ~ x + z", "log(b) ~ x + z"]),
            (
                "y ~ x + [a ~ z] + [b ~ w]",
                &["a ~ x + z + w", "b ~ x + z + w"],
            ),
            // Nothing in a block gets lost
            ("y ~ x + [a ~ z | f] | g", &["a ~ x + z | g + f"]),
            ("y ~ x + [a ~ z | f]", &["a ~ x + z | f"]),
            ("y ~ x + [a ~ z + [b ~ w]]", &["a ~ x + z + [b ~ w]"]),
        ] {
            let stages = formula(source).first_stages();
            let displayed = stages.iter().map(ToString::to_string).collect::<Vec<_>>();
            let expected = expected.iter().map(|source| formula(source).to_string());
            assert_eq!(displayed, expected.collect::<Vec<_>>(), "{source}");
        }
    }

    #[test]
    fn first_stages_code_instruments_given_the_other_terms() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 4.0, 3.0], "a" => [3.0, 1.0, 2.0, 5.0],
            "z" => [1.0, 3.0, 2.0, 2.0], "g" => ["u", "v", "u", "v"],
        )
        .unwrap();
        for (source, expected) in [
            // Without an intercept, all levels are needed
            ("y ~ [a ~ C(g)] - 1", &["C(g)[`u`]", "C(g)[`v`]"][..]),
            // The fixed effects absorb the levels
            ("y ~ [a ~ C(g) + z] | g", &["z"]),
        ] {
            let stages = formula(source).first_stages();
            let models = stages.fit(&data, ColumnSelection::FullRank).unwrap();
            let model = models.iter().next().unwrap();
            let regressors = model.select(&[Role::Independent]).unwrap();
            assert_eq!(names(&regressors), expected, "{source}");
        }
    }

    #[test]
    fn regressors_are_sorted_by_their_number_of_factors() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0], "x" => [4.0, 6.0, 5.0], "z" => [7.0, 9.0, 8.0],
            "w" => [2.0, 1.0, 4.0], "g" => ["a", "b", "a"], "h" => ["c", "c", "d"],
        )
        .unwrap();
        for (source, expected) in [
            ("y ~ x*z + w", "y ~ x + z + w + x:z"),
            ("y ~ x:z + 1 + x", "y ~ x + x:z"),
            ("y ~ x:z + w - 1", "y ~ w + x:z - 1"),
            ("y ~ i(g, x) + z", "y ~ z + C(g):x"),
            ("y ~ x + [w ~ x:z + z]", "y ~ x + [w ~ z + x:z]"),
            // Terms with the same number stay in order, here `C(g)` and `x`
            ("y ~ z + x", "y ~ z + x"),
            ("y ~ C(g):g + x", "y ~ C(g) + x"),
            // Other parts stay in order
            ("x:z + y ~ w", "x:z + y ~ w"),
            ("y ~ x | g:h + g", "y ~ x | g:h + g"),
        ] {
            let model = fit(source, &data);
            assert_eq!(model.fitted().formula().to_string(), expected, "{source}");
        }
    }

    #[test]
    fn fixed_effects_have_a_group_and_loadings() {
        let formula = formula("y ~ x | firm:year[[x]]");
        let effect = formula.fixed_effects().next().unwrap();
        assert_eq!(variables(effect.group()), ["firm", "year"]);
        assert_eq!(variables(effect.loadings()), ["x"]);
    }

    #[test]
    fn formulas_are_found_however_they_are_written() {
        let formulas = crate::parse("y ~ sw(w, x + z) - 1").unwrap();
        let found = formulas.get_by_str(" y~z+x -1 ").unwrap();
        assert_eq!(found, formulas.iter().nth(1));
        assert_eq!(formulas.get_by_str("y ~ w - 1 + [a ~ b]").unwrap(), None);
    }

    #[test]
    fn several_formulas_cannot_be_looked_up_at_once() {
        let formulas = crate::parse("y ~ sw(x, z)").unwrap();
        assert!(formulas.get_by_str("y ~ sw(x, z)").is_err());
    }

    #[test]
    fn displayed_formulas_parse_to_the_same_formula() {
        for source in [
            "y ~ x",
            "y ~ x - 1",
            "0 + log(z)",
            "0 ~ 0 | firm",
            "`outcome value` ~ log(`1`) + log(`a``b`) + log(``) + log(`log(x)`) + log(`x:z`)",
            "y ~ add(x, 2) + add(x, 2.0) + add(x, 1e18) + add(x, 1.00001e18)",
            "y ~ C(`group name`, omit='a') + C(g, keep=['a', 'b']) + C(h, ref=1)",
            "y ~ C(x, omit=\"it's\", bin={\"b's\": [\"a\", 'say \"a\"'], 'c': 'c'})",
            "y ~ poly(x) + poly(x, 2) + poly(x, 2, raw=true)",
            "y ~ sw(x, z) | firm:year + `firm name`[[x]]",
            "y ~ sw0(x) | sw(f, f[z], f[[z]], f[z] + g[[z]])",
            "y ~ sw0(x) - 1 | sw(f, f[z], f[[z]], f[z] + g[[z]])",
            "y ~ sw0([a ~ z - 1], [a ~ 0 | f]) - 1 | sw(g, g[[z]])",
            "y ~ x - 1 + [a ~ z - 1]",
            "y ~ [a ~ 0] - 1",
            "0 ~ x + [0 ~ z]",
            "[a ~ z] ~ x",
            "y ~ x + [a ~ z + [b ~ w - 1] | firm:year] + [`c[d]` ~ v] | region",
        ] {
            for formula in &crate::parse(source).unwrap() {
                let displayed = formula.to_string();
                assert_eq!(
                    &parse_one(&displayed, &UserTransforms::default()).unwrap(),
                    formula,
                    "{displayed}"
                );
            }
        }
    }

    #[test]
    fn different_columns_have_different_names() {
        let data = polars::df!(
            "x" => [1.0, 2.0],
            "z" => [2.0, 3.0],
            "log(x)" => [4.0, 5.0],
            "x:z" => [7.0, 8.0],
            "1" => [10.0, 11.0],
            "g" => ["a", "a`]:C(h)[`b"],
            "h" => ["b", "c"],
            "b" => [true, false],
        )
        .unwrap();
        for (source, expected) in [
            ("1 + `1`", &["1", "`1`"][..]),
            ("log(x) + `log(x)` - 1", &["log(x)", "`log(x)`"]),
            ("x:z + `x:z` - 1", &["`x:z`", "x:z"]),
            (
                "pow(x, 1e18) + pow(x, 1.00001e18) - 1",
                &["pow(x, 1e18)", "pow(x, 1.00001e18)"],
            ),
            (
                "C(g) + C(g):C(h) - 1",
                &[
                    "C(g)[`a`]",
                    "C(g)[`a``]:C(h)[``b`]",
                    "C(g)[`a`]:C(h)[`b`]",
                    "C(g)[`a``]:C(h)[``b`]:C(h)[`c`]",
                ],
            ),
            (
                "C(h, omit='b') + C(h, keep=['c']) + C(h, bin={'c': ['b', 'c']}) - 1",
                &[
                    "C(h, omit='b')[`c`]",
                    "C(h, keep=['c'])[`c`]",
                    "C(h, bin={'c': ['b', 'c']})[`c`]",
                ],
            ),
            ("C(b) - 1", &["C(b)[`False`]", "C(b)[`True`]"]),
            ("C(x) - 1", &["C(x)[`1.0`]", "C(x)[`2.0`]"]),
        ] {
            assert_eq!(names(&fit(&format!("0 ~ {source}"), &data)), expected);
        }
    }

    #[test]
    fn contributions_name_the_parts_of_a_column() {
        let data =
            polars::df!("x" => [1.0, 2.0, 4.0], "g" => ["a", "a", "b"], "h" => ["u", "v", "v"])
                .unwrap();
        let model = fit("0 ~ x + C(g):C(h):poly(x, 2) - 1", &data);
        for column in model.fitted().columns(Role::Independent).unwrap() {
            let parts = column.contributions().map(FactorContribution::render);
            assert_eq!(column.name(), parts.collect::<Vec<_>>().join(":"));
        }
    }

    #[test]
    fn short_names_write_levels_without_parameters() {
        let data = polars::df!(
            "x" => [1.0, 2.0, 4.0, 5.0],
            "g" => ["a", "a", "b:x", "b:x"],
            "h" => [1, 2, 1, 2],
        )
        .unwrap();
        for (source, expected) in [
            (
                "1 + x + poly(x, 1)",
                &["1", "x", "poly(x, degree=1, raw=False)[1]"][..],
            ),
            ("g - 1", &["g::a", "g::`b:x`"]),
            ("i(g, x) - 1", &["g::a:x", "g::`b:x`:x"]),
            ("C(g, omit='b:x'):C(h) - 1", &["g::a:h::1", "g::a:h::2"]),
            ("C(h, bin={'c`d': [1, 2]}) - 1", &["h::`c``d`"]),
            ("C(add(h, 1)) - 1", &["add(1, h)::2.0", "add(1, h)::3.0"]),
            // Not unique
            ("C(h) + C(h, omit=1) - 1", &["h::1", "h::2", "h::2"]),
        ] {
            let model = fit(&format!("0 ~ {source}"), &data);
            let columns = model.fitted().columns(Role::Independent).unwrap();
            let names = columns.map(|column| column.short_name());
            assert_eq!(names.collect::<Vec<_>>(), expected, "{source}");
        }
    }

    #[test]
    fn children_keep_their_order() {
        let data = polars::df!(
            "y" => [1.0], "x" => [2.0], "a" => [3.0], "z" => [4.0],
            "b" => [5.0], "w" => [6.0], "c" => [7.0], "v" => [8.0],
        )
        .unwrap();
        let fitted = fit("y ~ x + [a + [b ~ w - 1] ~ z - 1] + [c ~ v - 1]", &data);
        for model in [&fitted, &fitted.transform(&data).unwrap()] {
            let children = model.children(Role::Independent);
            let children = children.iter().collect::<Vec<_>>();
            assert_eq!(names(children[0]), ["z"]);
            assert_eq!(names(children[1]), ["v"]);
            let grandchildren = children[0].children(Role::Dependent);
            assert_eq!(names(grandchildren.iter().next().unwrap()), ["w"]);
        }
    }

    #[test]
    fn a_selected_role_needs_only_its_own_columns() {
        let data = polars::df!("y" => [1.0], "x" => [2.0], "a" => [3.0], "z" => [4.0]).unwrap();
        let model = fit("y ~ x + [a ~ z - 1] - 1", &data);
        let selected = model.select(&[Role::Independent]).unwrap();
        let transformed = selected.transform(&data.drop("y").unwrap()).unwrap();
        assert_eq!(names(&transformed), ["x"]);
        let children = transformed.children(Role::Independent);
        assert_eq!(names(children.iter().next().unwrap()), ["z"]);
    }

    #[test]
    fn terms_on_both_sides_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 3.0], "g" => ["a", "b"]).unwrap();
        for source in [
            "log(x) ~ log(x)",
            "x:z ~ z:x",
            "g ~ C(g)",
            "x ~ z + [log(x) ~ log(x)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn terms_may_occur_in_a_formula_and_its_children() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 3.0]).unwrap();
        fit("x ~ log(z) + [log(z) ~ x]", &data);
    }

    #[test]
    fn arguments_with_several_columns_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 1.0], "g" => ["a", "b"]).unwrap();
        for source in [
            "0 ~ log(C(g))",
            "0 ~ exp(sub(x, poly(z)))",
            "0 ~ x + [z ~ log(C(g))]",
            "0 ~ x | g[poly(z)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn wrong_numbers_of_arguments_are_rejected() {
        let data = polars::df!("x" => [1.0, 2.0], "z" => [2.0, 1.0]).unwrap();
        for source in [
            "0 ~ C(x, x)",
            "0 ~ add(add(x), z)",
            "0 ~ add(add(x, z))",
            "0 ~ sw(x, log(x, z))",
            "0 ~ x + [z ~ log(x, z)]",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn constants_other_than_the_intercept_are_rejected() {
        let data = polars::df!("y" => [1.0, 2.0], "x" => [3.0, 5.0]).unwrap();
        for source in [
            "y ~ I(2 + 3) + x",
            "y ~ {0*1}",
            "y ~ x:log(2)",
            "y ~ sw(x, I(2^3))",
            "add(1, 2) ~ x",
        ] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn calls_and_loadings_may_contain_constants() {
        let data = polars::df!("x" => [3.0, 5.0], "g" => ["a", "b"]).unwrap();
        fit("0 ~ add(x, 2) | g[[2]]", &data);
    }

    #[test]
    fn errors_name_the_failing_call() {
        let data = polars::df!("x" => ["a", "b"]).unwrap();
        for (source, call) in [
            ("0 ~ exp(log(x))", "log(x)"),
            ("0 ~ exp(log(x, x))", "log(x, x)"),
        ] {
            let formulas = crate::parse(source).unwrap();
            let error = formulas.fit(&data, ColumnSelection::All).unwrap_err();
            assert!(error.to_string().starts_with(call), "{error}");
        }
    }

    #[test]
    fn string_categorical_and_enum_columns_are_encoded() {
        let categories = Categories::random("test".into(), CategoricalPhysical::U32);
        let ordered = FrozenCategories::new(["a", "b"]).unwrap();
        let text = Column::new("g".into(), ["b", "a"]);
        for g in [
            text.clone(),
            text.cast(&DataType::from_categories(categories)).unwrap(),
            text.cast(&DataType::from_frozen_categories(ordered))
                .unwrap(),
        ] {
            let data = polars::df!("x" => [2.0, 3.0])
                .unwrap()
                .hstack(&[g])
                .unwrap();
            let model = fit("0 ~ g:x + [x ~ g]", &data);
            assert_eq!(model.formula(), &formula("0 ~ C(g):x + [x ~ C(g)]"));
        }
    }

    #[test]
    fn boolean_columns_are_zero_or_one() {
        let data = polars::df!(
            "b" => [Some(true), Some(false), None],
            "x" => [2.0, 3.0, 4.0],
            "g" => ["a", "b", "b"],
        )
        .unwrap();
        for (source, name, expected) in [
            ("b ~ x", "b", [1.0, 0.0]),
            ("0 ~ b", "b", [1.0, 0.0]),
            ("0 ~ b + C(b) | b", "b", [1.0, 0.0]),
            ("0 ~ b:x", "b:x", [2.0, 0.0]),
            ("0 ~ i(g, b)", "C(g)[`a`]:b", [1.0, 0.0]),
        ] {
            let model = fit(source, &data);
            let new = model.transform(&data).unwrap();
            for design in [model.design().unwrap(), new.design().unwrap()] {
                let values = design.column(name).unwrap().f64().unwrap().to_vec();
                let expected = [Some(expected[0]), Some(expected[1]), None];
                assert_eq!(values, expected, "{source}");
            }
        }
    }

    #[test]
    fn text_columns_are_categorical_in_every_formula() {
        let data = polars::df!("x" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
        let models = crate::parse("0 ~ sw(x, g) - 1").unwrap();
        let models = models.fit(&data, ColumnSelection::All).unwrap();
        let second = models.iter().nth(1).unwrap();
        assert_eq!(names(second), ["C(g)[`a`]", "C(g)[`b`]"]);
    }

    #[test]
    fn binary_columns_are_rejected() {
        let data = polars::df!("x" => [2.0, 3.0], "b" => [&b"a"[..], &b"b"[..]]).unwrap();
        for source in ["0 ~ b", "0 ~ x:b"] {
            assert!(is_rejected(source, &data), "{source}");
        }
    }

    #[test]
    fn variables_keep_their_dtype() {
        let data = polars::df!("x" => [2_i32, 3]).unwrap();
        let model = fit("0 ~ x - 1", &data);
        let frame = design(&model);
        assert_eq!(frame[0].dtype(), &DataType::Int32);
    }

    #[test]
    fn columns_are_found_by_name() {
        let model = fit(
            "0 ~ sub(x, z) - 1",
            &polars::df!("x" => [1.0], "z" => [2.0]).unwrap(),
        );
        let input = polars::df!("z" => [3.0], "x" => [7.0]).unwrap();
        let transformed = model.transform(&input).unwrap();
        assert_eq!(values(&transformed, "sub(x, z)"), [Some(4.0)]);
    }

    #[test]
    fn transforming_needs_every_column() {
        let model = fit(
            "0 ~ x + z",
            &polars::df!("x" => [1.0], "z" => [2.0]).unwrap(),
        );
        assert!(
            model
                .transform(&polars::df!("x" => [1.0]).unwrap())
                .is_err()
        );
    }

    #[test]
    fn transforming_accepts_numbers_of_any_type() {
        let training = polars::df!("x" => [1, 2, 3, 2], "z" => [1.0, 2.0, 3.0, 4.0]).unwrap();
        let x = Column::new("x".into(), [Some(2.0), Some(1.5), None, Some(1e30)]);
        let z = Column::new("z".into(), [2_i32, 1, 3, 4]);
        let input = DataFrame::new(4, vec![x, z]).unwrap();
        for (source, name, expected) in [
            ("x", "x", [Some(2.0), Some(1.5), None, Some(1e30)]),
            (
                "log(z)",
                "log(z)",
                [2.0_f64, 1.0, 3.0, 4.0].map(|z| Some(z.ln())),
            ),
            ("center(z)", "center(z)", [-0.5, -1.5, 0.5, 1.5].map(Some)),
            ("x:z", "x:z", [Some(4.0), Some(1.5), None, Some(4e30)]),
        ] {
            let model = fit(&format!("0 ~ {source}"), &training);
            let transformed = model.transform(&input).unwrap();
            let column = design(&transformed).column(name).unwrap().clone();
            let column = column.cast(&DataType::Float64).unwrap();
            assert_eq!(column.f64().unwrap().to_vec(), expected, "{source}");
        }
        // Levels are compared by value
        let model = fit("0 ~ C(x) + C(z) | x + x:z", &training);
        let transformed = model.transform(&input).unwrap();
        let codes = |effect: BuiltFixedEffect| effect.codes().u32().unwrap().to_vec();
        let codes = transformed.fixed_effects().map(codes).collect::<Vec<_>>();
        assert_eq!(
            codes,
            [[Some(1), None, None, None], [Some(1), None, None, None]]
        );
        let valid = transformed.is_valid();
        assert_eq!(
            valid.iter().map(Option::unwrap).collect::<Vec<_>>(),
            [true, false, false, false]
        );
    }

    #[test]
    fn levels_of_many_numbers_are_compared_by_value() {
        // More than 8 levels are joined instead of compared one by one
        let training = polars::df!("x" => (0..20).collect::<Vec<i64>>()).unwrap();
        let input = polars::df!("x" => [19.0, 0.5, f64::NAN, -1.0]).unwrap();
        let model = fit("0 ~ C(x, keep=19) - 1", &training)
            .transform(&input)
            .unwrap();
        let column = design(&model).columns()[0].clone();
        assert_eq!(
            column.bool().unwrap().iter().collect::<Vec<_>>(),
            [Some(true), None, None, None]
        );

        let training = polars::df!("x" => [0.1_f32, 0.2]).unwrap();
        let input = polars::df!("x" => [0.2_f64]).unwrap();
        let model = fit("0 ~ 0 | x", &training).transform(&input).unwrap();
        let effect = model.fixed_effects().next().unwrap();
        assert_eq!(effect.codes().u32().unwrap().to_vec(), [Some(1)]);
    }

    #[test]
    fn transforming_compares_text_and_categories_by_their_text() {
        let categories = || {
            DataType::from_categories(Categories::random("test".into(), CategoricalPhysical::U32))
        };
        let levels = |levels: &[&str]| {
            DataType::from_frozen_categories(FrozenCategories::new(levels.to_vec()).unwrap())
        };
        let training = Column::new("g".into(), ["a", "b", "c"]);
        let input = Column::new("g".into(), [Some("b"), Some("new"), Some("a"), None]);
        let [zero, one] = [Some(0.0), Some(1.0)];
        for fitted in [
            DataType::String,
            categories(),
            levels(&["a", "b", "c", "d"]),
        ] {
            let training = training.cast(&fitted).unwrap().into_frame();
            let model = fit("0 ~ C(g, keep=['a', 'b']) - 1 | g", &training);
            for changed in [
                DataType::String,
                categories(),
                levels(&["a", "b", "new"]),
                levels(&["new", "b", "a", "c"]),
            ] {
                let input = input.cast(&changed).unwrap().into_frame();
                let transformed = model.transform(&input).unwrap();
                for (level, expected) in [
                    ("a", [zero, None, one, None]),
                    ("b", [one, None, zero, None]),
                ] {
                    let name = format!("C(g, keep=['a', 'b'])[`{level}`]");
                    assert_eq!(
                        values(&transformed, &name),
                        expected,
                        "{fitted} to {changed}"
                    );
                }
                let codes = transformed.fixed_effects().next().unwrap().codes().clone();
                let codes = codes.u32().unwrap().to_vec();
                assert_eq!(
                    codes,
                    [Some(1), None, Some(0), None],
                    "{fitted} to {changed}"
                );
            }
        }
    }

    #[test]
    fn transforming_rejects_another_dtype() {
        let categories = DataType::from_categories(Categories::global());
        let x = Column::new("x".into(), ["1", "2"]);
        for (source, fitted, changed) in [
            ("x", DataType::Int32, DataType::String),
            ("log(x)", DataType::Float64, DataType::String),
            ("C(x)", DataType::Int32, DataType::String),
            ("C(x)", DataType::String, DataType::Int32),
            ("C(x)", DataType::Int32, categories.clone()),
            ("C(x)", categories, DataType::Int32),
        ] {
            let model = fit(
                &format!("0 ~ {source}"),
                &x.cast(&fitted).unwrap().into_frame(),
            );
            let input = x.cast(&changed).unwrap().into_frame();
            assert!(
                model.transform(&input).is_err(),
                "{source}: {fitted} to {changed}"
            );
        }
    }

    #[test]
    fn interactions_multiply_all_their_factors() {
        let data = polars::df!("x" => [2.0, 3.0], "z" => [5.0, 7.0], "g" => ["a", "b"]).unwrap();
        let model = fit("0 ~ C(g):x:z - 1", &data);
        assert_eq!(values(&model, "C(g)[`b`]:x:z"), [Some(0.0), Some(21.0)]);
    }

    #[test]
    fn unobserved_combinations_are_missing() {
        // The combinations (b, v), (c, u) and (a, u, t) don't occur
        let training = polars::df!(
            "f" => ["a", "a", "b", "c"], "g" => ["u", "v", "u", "v"], "h" => ["s", "t", "s", "t"],
        )
        .unwrap();
        let input = polars::df!(
            "f" => ["b", "a", "b", "c", "a"],
            "g" => ["u", "v", "v", "u", "u"],
            "h" => ["s", "t", "s", "s", "t"],
        )
        .unwrap();
        let [one, zero, missing] = [Some(1.0), Some(0.0), None];
        for (source, name, last) in [
            ("C(f):C(g)", "C(f)[`b`]:C(g)[`u`]", zero),
            // (c, u) isn't mistaken for (a, u) although both levels are omitted
            (
                "C(f, omit=['a', 'c']):C(g)",
                "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]",
                zero,
            ),
            (
                "C(f, omit=['a', 'c']):C(g):C(h)",
                "C(f, omit=['a', 'c'])[`b`]:C(g)[`u`]:C(h)[`s`]",
                missing,
            ),
        ] {
            let model = fit(&format!("0 ~ {source} - 1"), &training);
            let transformed = model.transform(&input).unwrap();
            let expected = [one, zero, missing, missing, last];
            assert_eq!(values(&transformed, name), expected, "{source}");
        }
    }

    #[test]
    fn formulas_have_the_same_columns_fitted_together_and_alone() {
        let data = polars::df!(
            "y" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "x" => [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "g" => ["a", "b", "c", "a", "b", "c"],
        )
        .unwrap();
        // The second formula keeps a column that the first one drops
        for sources in [
            ["y ~ x + C(g):x", "y ~ C(g):x"],
            ["y ~ C(g)", "y ~ C(g) - 1"],
        ] {
            let together = crate::parse_many(sources, &UserTransforms::default()).unwrap();
            let together = together.fit(&data, ColumnSelection::FullRank).unwrap();
            for (model, source) in together.iter().zip(sources) {
                let alone = crate::parse(source).unwrap();
                let alone = alone.fit(&data, ColumnSelection::FullRank).unwrap();
                let alone = alone.iter().next().unwrap().design().unwrap();
                assert_eq!(model.design().unwrap(), alone, "{source}");
            }
        }
    }

    #[test]
    fn shared_calls_are_fitted_once() {
        let data = polars::df!("x" => [1.0, 2.0], "g" => ["a", "b"], "h" => ["u", "v"]).unwrap();
        FIT_CALLS.set(0);
        // `C(g)`, `C(h)`, their interaction, and its interactions with `x` and `log(x)`, `log(x)`
        fit("0 ~ sw(x, log(x)):C(g):C(h)", &data);
        assert_eq!(FIT_CALLS.get(), 6);
    }

    #[test]
    fn columns_are_built_on_request() {
        /// The number of columns built for the formulas that were fitted together with `models`
        fn built(models: &BuiltFormulas) -> usize {
            let factors = &models.iter().next().unwrap().factors.factors;
            let built = factors.iter().map(|factor| factor.built.lock().unwrap());
            built.map(|columns| columns.len()).sum()
        }

        let data = polars::df!(
            "y" => [1.0, 2.0], "x" => [5.0, 6.0], "z" => [1.0, 2.0], "g" => ["a", "b"],
        )
        .unwrap();
        let formulas = crate::parse("y ~ C(g) + C(g):x + sw0(z) + [x ~ C(g)] | z").unwrap();
        let fitted = formulas.fit(&data, ColumnSelection::All).unwrap();
        let transformed = fitted.transform(&data).unwrap();
        for models in [&fitted, &transformed] {
            models.is_valid().unwrap();
            for model in models {
                assert_eq!(model.fixed_effects().count(), 1);
                model.select(&[Role::Dependent]).unwrap().design().unwrap();
            }
            assert_eq!(built(models), 0);
            for model in models {
                model.design().unwrap();
                for child in &model.children(Role::Independent) {
                    child.design().unwrap();
                }
            }
            // Two columns each of `C(g)` and `C(g):x`
            assert_eq!(built(models), 4);
        }
    }

    #[test]
    fn threads_share_built_columns() {
        let height = 100_000;
        let data = polars::df!(
            "x" => vec![1.0; height],
            "g" => (0..height as u32).map(|row| row % 20).collect::<Vec<_>>(),
        )
        .unwrap();
        let model = fit("0 ~ C(g) + C(g):x - 1", &data);
        let barrier = std::sync::Barrier::new(4);
        let designs = std::thread::scope(|scope| {
            let threads = [(); 4].map(|_| {
                scope.spawn(|| {
                    barrier.wait();
                    model.design().unwrap()
                })
            });
            threads.map(|thread| thread.join().unwrap())
        });
        for design in &designs[1..] {
            for (left, right) in designs[0].columns().iter().zip(design.columns()) {
                let [left, right] = [left, right].map(Column::as_materialized_series);
                assert!(Arc::ptr_eq(&left.0, &right.0), "{}", left.name());
            }
        }
    }

    #[test]
    fn models_share_the_columns_of_equal_terms() {
        let data = polars::df!("x" => [5.0, 6.0], "z" => [1.0, 2.0], "g" => ["a", "b"]).unwrap();
        let models = crate::parse("0 ~ C(g):x + sw0(z)").unwrap();
        let models = models.fit(&data, ColumnSelection::All).unwrap();
        for models in [&models, &models.transform(&data).unwrap()] {
            let [first, second] = [0, 1].map(|index| {
                let model = models.iter().nth(index).unwrap();
                let frame = design(model);
                let column = frame.column("C(g)[`a`]:x").unwrap();
                column.as_materialized_series().clone()
            });
            assert!(Arc::ptr_eq(&first.0, &second.0));
        }
    }

    #[test]
    fn a_role_without_terms_is_missing() {
        let data = polars::df!("y" => [1.0], "x" => [2.0]).unwrap();
        assert!(
            fit("y ~ x - x - 1", &data)
                .fitted()
                .columns(Role::Independent)
                .is_err()
        );
    }

    #[test]
    fn the_intercept_is_one_in_every_row() {
        let model = fit("0 ~ 1", &polars::df!("x" => [2.0, 3.0]).unwrap());
        for height in [0, 3] {
            let input = polars::df!("x" => vec![1.0; height]).unwrap();
            let transformed = model.transform(&input).unwrap();
            assert_eq!(values(&transformed, "1"), vec![Some(1.0); height]);
        }
    }

    #[test]
    fn equal_terms_are_written_the_same_way() {
        for (source, expected) in [
            ("z:x", "x:z"),
            ("A:C(g)", "C(g):A"),
            ("C(h):x:C(g)", "C(g):C(h):x"),
            ("add(w, add(z, x))", "add(w, x, z)"),
        ] {
            let formula = formula(&format!("{source} - 1"));
            assert_eq!(formula.to_string(), format!("{expected} - 1"));
        }
    }
}
