use formulars::{ColumnSelection, ModelError, SelectionError, TransformError};
use polars::prelude::{Column, DataFrame, IntoColumn, IntoSeries, PlSmallStr, Scalar};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyKeyError, PySyntaxError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString, PyTuple};
use pyo3_polars::{PyDataFrame, PySeries};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[pymodule]
mod _formulars {
    #[pymodule_export]
    use super::{
        BuiltFixedEffect, BuiltFormula, BuiltFormulas, Factor, FactorContribution,
        FittedFixedEffect, FittedFormula, FittedFormulas, FittedTerm, FixedEffect, Formula,
        FormulaColumn, Formulas, Role, Term, TransformCall, TransformState, parse_term,
    };

    /// Converts `data` to a Rust `DataFrame` and back to Python without evaluating any formula.
    ///
    /// The boundary tests in `python/tests/test_boundary.py` call this function.
    #[cfg(feature = "testing")]
    #[pyo3::pyfunction(name = "_roundtrip")]
    fn roundtrip(data: pyo3_polars::PyDataFrame) -> pyo3_polars::PyDataFrame {
        data
    }
}

#[derive(Debug, FromPyObject, IntoPyObject)]
#[pyo3(transparent)]
struct PythonTransform {
    object: Py<PyAny>,
}

impl PythonTransform {
    fn is_stateful(&self, py: Python<'_>) -> PyResult<bool> {
        let class = py.import("formulars")?.getattr("StatefulTransform")?;
        self.object.bind(py).is_instance(&class)
    }
}

impl formulars::StatelessTransform for PythonTransform {
    fn transform(
        &self,
        call: &formulars::UserCall,
    ) -> Result<formulars::Components<Column>, formulars::UserError> {
        Python::attach(|py| {
            let (arguments, keywords) = python_arguments(py, call)?;
            let output = self.object.bind(py).call(arguments, Some(&keywords))?;
            Ok(python_output(output)?)
        })
    }
}

impl formulars::StatefulTransform for PythonTransform {
    fn fit(
        &self,
        call: &formulars::UserCall,
    ) -> Result<formulars::TransformState, formulars::UserError> {
        Python::attach(|py| {
            let (arguments, keywords) = python_arguments(py, call)?;
            let transform = self.object.bind(py);
            let state = transform.call_method("fit", arguments, Some(&keywords))?;
            match state.cast::<TransformState>() {
                Ok(state) => Ok(state.get().inner.clone()),
                Err(_) => Ok(type_error("a TransformState", &state)?),
            }
        })
    }

    fn transform(
        &self,
        state: &formulars::TransformState,
        columns: &[Column],
    ) -> Result<formulars::Components<Column>, formulars::UserError> {
        Python::attach(|py| {
            let inner = state.clone();
            let mut arguments = vec![TransformState { inner }.into_bound_py_any(py)?];
            for column in columns {
                arguments.push(python_series(py, column)?);
            }
            let arguments = PyTuple::new(py, arguments)?;
            let output = self.object.bind(py).call_method1("transform", arguments)?;
            Ok(python_output(output)?)
        })
    }
}

fn python_series<'py>(py: Python<'py>, column: &Column) -> PyResult<Bound<'py, PyAny>> {
    PySeries(column.as_materialized_series().clone()).into_bound_py_any(py)
}

fn python_arguments<'py>(
    py: Python<'py>,
    call: &formulars::UserCall,
) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
    let arguments = call.arguments.iter().map(|argument| match argument {
        formulars::UserArgument::Input(column) => Ok(python_series(py, column)?.unbind()),
        formulars::UserArgument::Literal(value) => scalar_to_python(py, value),
    });
    let arguments = PyTuple::new(py, arguments.collect::<PyResult<Vec<_>>>()?)?;
    Ok((arguments, parameters_to_python(py, &call.keywords)?))
}

fn python_output(output: Bound<'_, PyAny>) -> PyResult<formulars::Components<Column>> {
    if let Ok(PySeries(series)) = output.extract() {
        return Ok(formulars::Components::Single(series.into_column()));
    }
    if let Ok(PyDataFrame(frame)) = output.extract() {
        let columns = frame.into_columns().into_iter().map(|column| {
            let name = Scalar::from(column.name().clone());
            (formulars::ComponentKey::Scalar(name), column)
        });
        return Ok(formulars::Components::Expanded(columns.collect()));
    }
    type_error("a Series or DataFrame", &output)
}

struct PythonStateValue(formulars::StateValue);

impl<'py> FromPyObject<'_, 'py> for PythonStateValue {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(PyDataFrame(frame)) = value.extract() {
            return Ok(Self(formulars::StateValue::DataFrame(frame)));
        }
        let polars = value.py().import("polars")?;
        let PySeries(series) = polars.call_method1("Series", ([value],))?.extract()?;
        // Polars stores an unknown object as the bytes of its memory address
        if series.dtype().is_binary() {
            return type_error("a number, text, date, Series or DataFrame", &value);
        }
        Ok(Self(formulars::StateValue::Scalar(series.first())))
    }
}

impl<'py> IntoPyObject<'py> for PythonStateValue {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.0 {
            formulars::StateValue::Scalar(value) => {
                scalar_to_python(py, &value)?.into_bound_py_any(py)
            }
            formulars::StateValue::DataFrame(frame) => PyDataFrame(frame).into_bound_py_any(py),
        }
    }
}

type PythonTransforms = BTreeMap<String, PythonTransform>;

fn user_transform(
    py: Python<'_>,
    name: &str,
    transform: PythonTransform,
) -> PyResult<formulars::UserTransform> {
    if transform.is_stateful(py)? {
        Ok(formulars::UserTransform::Stateful(Arc::new(transform)))
    } else if transform.object.bind(py).is_callable() {
        Ok(formulars::UserTransform::Stateless(Arc::new(transform)))
    } else {
        let expected = format!("a function or a StatefulTransform as `{name}`");
        type_error(&expected, transform.object.bind(py))
    }
}

fn user_transforms(
    py: Python<'_>,
    transforms: PythonTransforms,
) -> PyResult<formulars::UserTransforms> {
    let transforms = transforms
        .into_iter()
        .map(|(name, transform)| {
            let transform = user_transform(py, &name, transform)?;
            Ok((name, transform))
        })
        .collect::<PyResult<Vec<_>>>()?;
    formulars::UserTransforms::new(transforms).map_err(value_error)
}

fn python_transforms<'a>(
    py: Python<'_>,
    formulas: impl IntoIterator<Item = &'a formulars::Formula>,
) -> PythonTransforms {
    formulars::UserTransforms::from_formulas(formulas)
        .transforms()
        .iter()
        .filter_map(|(name, transform)| {
            let transform: &dyn Any = match transform {
                formulars::UserTransform::Stateless(transform) => transform.as_ref(),
                formulars::UserTransform::Stateful(transform) => transform.as_ref(),
            };
            let object = transform
                .downcast_ref::<PythonTransform>()?
                .object
                .clone_ref(py);
            Some((name.to_owned(), PythonTransform { object }))
        })
        .collect()
}

/// Skip columns of a Python `DataFrame` that are not needed
fn read_columns(data: &Bound<'_, PyAny>, names: &BTreeSet<PlSmallStr>) -> PyResult<DataFrame> {
    // `data[[]]` would return every column without its rows
    if names.is_empty() {
        return Ok(DataFrame::empty_with_height(data.len()?));
    }
    let names = names.iter().map(PlSmallStr::as_str).collect::<Vec<_>>();
    let PyDataFrame(selected) = data.get_item(names).map_err(value_error)?.extract()?;
    Ok(selected)
}

fn names(names: BTreeSet<PlSmallStr>) -> BTreeSet<String> {
    names.into_iter().map(PlSmallStr::into_string).collect()
}

#[pyfunction]
fn parse_term(term: &str) -> PyResult<Formula> {
    formulars::parse_term(term)
        .map(|inner| Formula { inner })
        .map_err(syntax_error)
}

#[pyclass(frozen, module = "formulars")]
struct Formula {
    inner: formulars::Formula,
}

impl Formula {
    fn fixed_effect_terms(&self) -> impl Iterator<Item = FixedEffect> {
        self.inner
            .fixed_effects()
            .map(|inner| FixedEffect { inner })
    }
}

#[pymethods]
impl Formula {
    #[new]
    #[pyo3(signature = (formula, transforms = None))]
    fn new(py: Python<'_>, formula: &str, transforms: Option<PythonTransforms>) -> PyResult<Self> {
        let transforms = user_transforms(py, transforms.unwrap_or_default())?;
        formulars::parse_one(formula, &transforms)
            .map(|inner| Self { inner })
            .map_err(syntax_error)
    }

    /// The arguments of `new` for loading a pickle, see
    /// <https://docs.python.org/3/library/pickle.html#object.__getnewargs__>
    fn __getnewargs__(&self, py: Python<'_>) -> (String, PythonTransforms) {
        (self.inner.to_string(), python_transforms(py, [&self.inner]))
    }

    #[pyo3(signature = (data, *, full_rank = true))]
    fn fit(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        full_rank: bool,
    ) -> PyResult<BuiltFormula> {
        let inner = std::iter::once(self.inner.clone()).collect();
        let models = Formulas { inner }.fit(py, data, full_rank)?;
        models.__getitem__(FormulaKey::Index(0))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(py, "Formula", [self.inner.to_string()], false)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    #[getter]
    fn input_names(&self) -> BTreeSet<String> {
        names(self.inner.input_names())
    }

    fn terms<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.terms(role.into()).iter().map(Term::from))
    }

    fn children(&self, role: Role) -> Formulas {
        Formulas {
            inner: self.inner.children(role.into()).iter().cloned().collect(),
        }
    }

    fn first_stages(&self) -> Formulas {
        Formulas {
            inner: self.inner.first_stages(),
        }
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.fixed_effect_terms().collect::<Vec<_>>())
    }

    fn fixed_effect(&self, name: &str) -> PyResult<FixedEffect> {
        self.fixed_effect_terms()
            .find(|effect| effect.inner.render() == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
}

#[pyclass(frozen, module = "formulars")]
struct Formulas {
    inner: formulars::Formulas,
}

#[pymethods]
impl Formulas {
    #[new]
    #[pyo3(signature = (formulas, transforms = None))]
    fn new(
        py: Python<'_>,
        formulas: Vec<String>,
        transforms: Option<PythonTransforms>,
    ) -> PyResult<Self> {
        let transforms = user_transforms(py, transforms.unwrap_or_default())?;
        formulars::parse_many(formulas.iter().map(String::as_str), &transforms)
            .map(|inner| Self { inner })
            .map_err(syntax_error)
    }

    fn __getnewargs__(&self, py: Python<'_>) -> (Vec<String>, PythonTransforms) {
        let sources = self.inner.iter().map(ToString::to_string).collect();
        (sources, python_transforms(py, self.inner.iter()))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "Formulas",
            self.inner.iter().map(ToString::to_string),
            true,
        )
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: FormulaKey) -> PyResult<Formula> {
        let inner = match &key {
            FormulaKey::Index(index) => position(*index, self.inner.len())
                .and_then(|index| self.inner.iter().nth(index))
                .ok_or_else(|| PyIndexError::new_err("formula index out of range"))?,
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(source)
                .map_err(syntax_error)?
                .ok_or_else(|| PyKeyError::new_err(source.clone()))?,
        };
        let inner = inner.clone();
        Ok(Formula { inner })
    }

    #[getter]
    fn input_names(&self) -> BTreeSet<String> {
        names(self.inner.input_names())
    }

    #[pyo3(signature = (data, *, full_rank = true))]
    fn fit(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        full_rank: bool,
    ) -> PyResult<BuiltFormulas> {
        let data = read_columns(data, &self.inner.input_names())?;
        let selection = if full_rank {
            ColumnSelection::FullRank
        } else {
            ColumnSelection::All
        };
        py.detach(|| self.inner.fit(&data, selection))
            .map(|inner| BuiltFormulas { inner })
            .map_err(model_error)
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedFormulas {
    inner: formulars::FittedFormulas,
}

#[pymethods]
impl FittedFormulas {
    #[new]
    fn new(py: Python<'_>, saved: &[u8], transforms: PythonTransforms) -> PyResult<Self> {
        formulars::FittedFormulas::restore_with(saved, &user_transforms(py, transforms)?)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    fn __getnewargs__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyBytes>, PythonTransforms)> {
        let saved = self
            .inner
            .save()
            .map_err(|error| PyTypeError::new_err(error.to_string()))?;
        let formulas = self.inner.iter().map(formulars::FittedFormula::formula);
        Ok((PyBytes::new(py, &saved), python_transforms(py, formulas)))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "FittedFormulas",
            self.inner.iter().map(|model| model.formula().to_string()),
            true,
        )
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: FormulaKey) -> PyResult<FittedFormula> {
        let inner = match &key {
            FormulaKey::Index(index) => position(*index, self.inner.len())
                .and_then(|index| self.inner.iter().nth(index))
                .ok_or_else(|| PyIndexError::new_err("model index out of range"))?,
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(source)
                .map_err(syntax_error)?
                .ok_or_else(|| PyKeyError::new_err(source.clone()))?,
        };
        let inner = inner.clone();
        Ok(FittedFormula { inner })
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<BuiltFormulas> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| BuiltFormulas { inner })
            .map_err(model_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedFormula {
    inner: formulars::FittedFormula,
}

#[pymethods]
impl FittedFormula {
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, (FittedFormulas, usize))> {
        let inner = self.inner.clone().into();
        let getitem = py.import("operator")?.getattr("getitem")?;
        Ok((getitem, (FittedFormulas { inner }, 0)))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "FittedFormula",
            [self.inner.formula().to_string()],
            false,
        )
    }

    #[getter]
    fn formula(&self) -> String {
        self.inner.formula().to_string()
    }

    #[getter]
    fn input_names(&self) -> BTreeSet<String> {
        names(self.inner.input_names())
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<BuiltFormula> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| BuiltFormula { inner })
            .map_err(model_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn select_terms(&self, source: &str, role: Role) -> PyResult<Self> {
        self.inner
            .select_terms(source, role.into())
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn children(&self, role: Role) -> FittedFormulas {
        FittedFormulas {
            inner: self.inner.children(role.into()),
        }
    }

    fn columns<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        let columns = self.inner.columns(role.into()).map_err(selection_error)?;

        PyTuple::new(py, columns.map(FormulaColumn::from).collect::<Vec<_>>())
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let effects = self.inner.fixed_effects();
        let effects = effects.map(|inner| FittedFixedEffect { inner });
        PyTuple::new(py, effects.collect::<Vec<_>>())
    }

    fn terms<'py>(&self, py: Python<'py>, role: Role) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner.terms(role.into()).iter().map(FittedTerm::from),
        )
    }
}

#[pyclass(frozen, module = "formulars")]
struct BuiltFormulas {
    inner: formulars::BuiltFormulas,
}

#[pymethods]
impl BuiltFormulas {
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "cannot pickle BuiltFormulas; pickle `fitted` instead",
        ))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "BuiltFormulas",
            self.inner.iter().map(|model| model.formula().to_string()),
            true,
        )
    }

    #[getter]
    fn fitted(&self) -> FittedFormulas {
        FittedFormulas {
            inner: self.inner.fitted(),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __getitem__(&self, key: FormulaKey) -> PyResult<BuiltFormula> {
        let inner = match &key {
            FormulaKey::Index(index) => position(*index, self.inner.len())
                .and_then(|index| self.inner.iter().nth(index))
                .ok_or_else(|| PyIndexError::new_err("model index out of range"))?,
            FormulaKey::Formula(source) => self
                .inner
                .get_by_str(source)
                .map_err(syntax_error)?
                .ok_or_else(|| PyKeyError::new_err(source.clone()))?,
        };
        let inner = inner.clone();
        Ok(BuiltFormula { inner })
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| Self { inner })
            .map_err(model_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn is_valid(&self) -> PyResult<PySeries> {
        self.inner
            .is_valid()
            .map(|valid| PySeries(valid.into_series()))
            .map_err(value_error)
    }
}

#[pyclass(frozen, module = "formulars")]
struct BuiltFormula {
    inner: formulars::BuiltFormula,
}

#[pymethods]
impl BuiltFormula {
    fn __reduce__(&self) -> PyResult<()> {
        Err(PyTypeError::new_err(
            "cannot pickle BuiltFormula; pickle `fitted` instead",
        ))
    }

    fn __copy__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "BuiltFormula",
            [self.inner.formula().to_string()],
            false,
        )
    }

    #[getter]
    fn fitted(&self) -> FittedFormula {
        FittedFormula {
            inner: self.inner.fitted().clone(),
        }
    }

    #[getter]
    fn formula(&self) -> String {
        self.inner.formula().to_string()
    }

    fn design(&self, py: Python<'_>) -> PyResult<PyDataFrame> {
        py.detach(|| self.inner.design())
            .map(PyDataFrame)
            .map_err(value_error)
    }

    fn is_valid(&self) -> PySeries {
        PySeries(self.inner.is_valid().into_series())
    }

    fn transform(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let data = read_columns(data, &self.inner.input_names())?;
        py.detach(|| self.inner.transform(&data))
            .map(|inner| Self { inner })
            .map_err(model_error)
    }

    fn select(&self, roles: RoleSelection) -> PyResult<Self> {
        let roles = roles.into_roles();

        self.inner
            .select(&roles)
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn select_terms(&self, source: &str, role: Role) -> PyResult<Self> {
        self.inner
            .select_terms(source, role.into())
            .map(|inner| Self { inner })
            .map_err(selection_error)
    }

    fn children(&self, role: Role) -> BuiltFormulas {
        BuiltFormulas {
            inner: self.inner.children(role.into()),
        }
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.iter_fixed_effects().collect::<Vec<_>>())
    }

    fn fixed_effect(&self, name: &str) -> PyResult<BuiltFixedEffect> {
        self.iter_fixed_effects()
            .find(|effect| effect.inner.render() == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
}

impl BuiltFormula {
    fn iter_fixed_effects(&self) -> impl Iterator<Item = BuiltFixedEffect> {
        self.inner
            .fixed_effects()
            .map(|inner| BuiltFixedEffect { inner })
    }
}

#[pyclass(frozen, eq, from_py_object, module = "formulars")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Dependent,
    Independent,
    FixedEffect,
}

#[pymethods]
impl Role {
    fn __reduce__(&self) -> &'static str {
        match self {
            Self::Dependent => "Role.Dependent",
            Self::Independent => "Role.Independent",
            Self::FixedEffect => "Role.FixedEffect",
        }
    }
}

impl From<Role> for formulars::Role {
    fn from(role: Role) -> Self {
        match role {
            Role::Dependent => Self::Dependent,
            Role::Independent => Self::Independent,
            Role::FixedEffect => Self::FixedEffect,
        }
    }
}

#[derive(FromPyObject)]
enum RoleSelection {
    Single(Role),
    Multiple(Vec<Role>),
}

impl RoleSelection {
    fn into_roles(self) -> Vec<formulars::Role> {
        match self {
            Self::Single(role) => vec![role.into()],
            Self::Multiple(roles) => roles.into_iter().map(Into::into).collect(),
        }
    }
}

#[derive(FromPyObject)]
enum FormulaKey {
    Index(isize),
    Formula(String),
}

fn position(index: isize, length: usize) -> Option<usize> {
    if index < 0 {
        length.checked_add_signed(index)
    } else {
        Some(index as usize)
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct TransformCall {
    factor: Arc<formulars::Factor>,
}

impl TransformCall {
    fn call(&self) -> formulars::TransformCall<'_> {
        self.factor
            .call()
            .expect("a transform call wraps a factor that calls a transform")
    }
}

#[pymethods]
impl TransformCall {
    fn __repr__(&self) -> String {
        self.factor.render()
    }

    #[getter]
    fn name(&self) -> &str {
        self.call().name()
    }

    #[getter]
    fn inputs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.call().inputs().map(Factor::from).collect::<Vec<_>>(),
        )
    }

    #[getter]
    fn parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        parameters_to_python(py, &self.call().parameters())
    }

    #[getter]
    fn state(&self) -> Option<TransformState> {
        self.call().state().map(|inner| TransformState { inner })
    }
}

#[pyclass(frozen, eq, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug, PartialEq)]
struct TransformState {
    inner: formulars::TransformState,
}

#[pymethods]
impl TransformState {
    #[new]
    #[pyo3(signature = (**values))]
    fn new(values: Option<BTreeMap<String, PythonStateValue>>) -> Self {
        let values = values
            .unwrap_or_default()
            .into_iter()
            .map(|(name, PythonStateValue(value))| (name, value));
        Self {
            inner: formulars::TransformState::new(values),
        }
    }

    /// Allows `**state`
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let names = self.inner.iter().map(|(name, _)| name).collect::<Vec<_>>();
        PyTuple::new(py, names)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(
            py,
            "TransformState",
            self.inner.iter().map(|(name, _)| name.to_owned()),
            false,
        )
    }

    fn __getitem__(&self, name: &str) -> PyResult<PythonStateValue> {
        let value = self
            .inner
            .get(name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;

        Ok(PythonStateValue(value.clone()))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        self.keys(py)?.try_iter()
    }

    fn __len__(&self) -> usize {
        self.inner.iter().count()
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct Factor {
    inner: Arc<formulars::Factor>,
}

impl From<&Arc<formulars::Factor>> for Factor {
    fn from(factor: &Arc<formulars::Factor>) -> Self {
        Self {
            inner: Arc::clone(factor),
        }
    }
}

#[pymethods]
impl Factor {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn column(&self) -> Option<&str> {
        self.inner.column()
    }

    #[getter]
    fn literal(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .literal()
            .map(|value| scalar_to_python(py, value))
            .transpose()
    }

    #[getter]
    fn call(&self) -> Option<TransformCall> {
        self.inner.call().map(|_| TransformCall {
            factor: Arc::clone(&self.inner),
        })
    }
}

#[pyclass(frozen, module = "formulars")]
struct Term {
    inner: formulars::Term,
}

impl From<&formulars::Term> for Term {
    fn from(term: &formulars::Term) -> Self {
        Self {
            inner: term.clone(),
        }
    }
}

#[pymethods]
impl Term {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.factors())
    }

    #[getter]
    fn input_names(&self) -> BTreeSet<String> {
        let names = self.inner.input_names().into_iter();
        names.map(PlSmallStr::into_string).collect()
    }

    #[getter]
    fn fixed_effect(&self) -> Option<FixedEffect> {
        let inner = self.inner.as_fixed_effect()?;
        Some(FixedEffect { inner })
    }
}

#[pyclass(frozen, module = "formulars")]
struct FittedTerm {
    inner: formulars::FittedTerm,
}

impl From<&formulars::FittedTerm> for FittedTerm {
    fn from(term: &formulars::FittedTerm) -> Self {
        Self {
            inner: term.clone(),
        }
    }
}

#[pymethods]
impl FittedTerm {
    fn __repr__(&self) -> String {
        self.inner.term().render()
    }

    #[getter]
    fn factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.factors())
    }

    #[getter]
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(
            py,
            self.inner
                .columns()
                .map(FormulaColumn::from)
                .collect::<Vec<_>>(),
        )
    }
}

#[pyclass(frozen, module = "formulars")]
struct FormulaColumn {
    name: String,
    short_name: String,
    contributions: Vec<FactorContribution>,
}

impl From<formulars::FormulaColumn<'_>> for FormulaColumn {
    fn from(column: formulars::FormulaColumn<'_>) -> Self {
        Self {
            name: column.name().to_owned(),
            short_name: column.short_name(),
            contributions: column
                .contributions()
                .map(|contribution| FactorContribution {
                    inner: contribution.clone(),
                })
                .collect(),
        }
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FixedEffect {
    inner: formulars::FixedEffect,
}

#[pymethods]
impl FixedEffect {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn group<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.group())
    }

    #[getter]
    fn loadings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        factors_to_python(py, self.inner.loadings())
    }

    #[getter]
    fn intercept(&self) -> bool {
        self.inner.intercept()
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FittedFixedEffect {
    inner: formulars::FittedFixedEffect,
}

#[pymethods]
impl FittedFixedEffect {
    fn __repr__(&self) -> String {
        self.inner.effect().render()
    }

    #[getter]
    fn effect(&self) -> FixedEffect {
        FixedEffect {
            inner: self.inner.effect().clone(),
        }
    }

    #[getter]
    fn levels(&self) -> PyDataFrame {
        PyDataFrame(self.inner.levels().clone())
    }

    fn level_names(&self) -> Vec<String> {
        self.inner.level_names()
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct BuiltFixedEffect {
    inner: formulars::BuiltFixedEffect,
}

#[pymethods]
impl BuiltFixedEffect {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn effect(&self) -> FixedEffect {
        FixedEffect {
            inner: self.inner.effect().clone(),
        }
    }

    #[getter]
    fn codes(&self) -> PySeries {
        PySeries(self.inner.codes().as_materialized_series().clone())
    }

    #[getter]
    fn loadings(&self) -> PyDataFrame {
        PyDataFrame(self.inner.loadings().clone())
    }

    #[getter]
    fn intercept(&self) -> bool {
        self.inner.intercept()
    }

    #[getter]
    fn levels(&self) -> PyDataFrame {
        PyDataFrame(self.inner.levels().clone())
    }
}

#[pymethods]
impl FormulaColumn {
    fn __repr__(&self) -> &str {
        &self.name
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// A name for display, such as `g::a:x`. Different columns can share it.
    #[getter]
    fn short_name(&self) -> &str {
        &self.short_name
    }

    #[getter]
    fn contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.contributions.iter().cloned())
    }

    /// The level of each categorical variable that the column belongs to
    #[getter]
    fn levels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let levels = PyDict::new(py);
        for contribution in &self.contributions {
            let Some(call) = contribution.inner.factor().call() else {
                continue;
            };
            if call.name() == "C"
                && let Some(variable) = call.inputs().next()
            {
                levels.set_item(variable.render(), contribution.key(py)?)?;
            }
        }
        Ok(levels)
    }
}

#[pyclass(frozen, skip_from_py_object, module = "formulars")]
#[derive(Clone, Debug)]
struct FactorContribution {
    inner: formulars::FactorContribution,
}

#[pymethods]
impl FactorContribution {
    fn __repr__(&self) -> String {
        self.inner.render()
    }

    #[getter]
    fn factor(&self) -> Factor {
        Factor::from(self.inner.factor())
    }

    #[getter]
    fn key(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.key() {
            Some(key) => component_key_to_python(py, key),
            None => Ok(py.None()),
        }
    }
}

fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Exceptions of user-defined transforms name the call
fn model_error(error: ModelError) -> PyErr {
    if let ModelError::TransformCall {
        call,
        error: TransformError::User(exception),
    } = &error
        && let Some(exception) = exception.downcast_ref::<PyErr>()
    {
        return Python::attach(|py| {
            let note = format!("raised in the call `{call}` of a formula");
            // If the note can't be added, raise the exception without it
            let _ = exception.add_note(py, note);
            exception.clone_ref(py)
        });
    }
    value_error(error)
}

fn type_error<T>(expected: &str, received: &Bound<'_, PyAny>) -> PyResult<T> {
    let received = received.get_type().name()?;
    let message = format!("expected {expected}, received {received}");
    Err(PyTypeError::new_err(message))
}

/// Fills `lineno` and `offset`. The message already shows the line, so `text` stays empty
fn syntax_error(error: formulars::SyntaxError) -> PyErr {
    let (line, column) = formulars::error_position(&error);
    let location = (None::<&str>, line, column, None::<&str>);
    PySyntaxError::new_err((error.to_string(), location))
}

fn selection_error(error: SelectionError) -> PyErr {
    match &error {
        SelectionError::EmptySelection => value_error(error),
        SelectionError::InvalidQuery(_) => PySyntaxError::new_err(error.to_string()),
        SelectionError::MissingRole(_) | SelectionError::MissingTerm(_) => {
            PyKeyError::new_err(error.to_string())
        }
    }
}

/// `class('a', 'b')`, quoting each item as a Python string and capping long sequences as polars does.
/// With `multiline`, each item is on its own line.
fn repr(
    py: Python<'_>,
    class: &str,
    items: impl IntoIterator<Item = String>,
    multiline: bool,
) -> PyResult<String> {
    const MAX_ITEMS: usize = 10;
    let mut items = items
        .into_iter()
        .map(|item| Ok(PyString::new(py, &item).repr()?.to_string()))
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() > MAX_ITEMS {
        items.splice(MAX_ITEMS / 2..items.len() - MAX_ITEMS / 2, ["…".to_owned()]);
    }
    if multiline && !items.is_empty() {
        return Ok(format!("{class}(\n  {}\n)", items.join(",\n  ")));
    }

    Ok(format!("{class}({})", items.join(", ")))
}

fn factors_to_python<'py>(
    py: Python<'py>,
    factors: &[Arc<formulars::Factor>],
) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, factors.iter().map(Factor::from))
}

fn parameter_to_python(py: Python<'_>, value: &formulars::ParameterValue) -> PyResult<Py<PyAny>> {
    match value {
        formulars::ParameterValue::Scalar(value) => scalar_to_python(py, value),
        formulars::ParameterValue::List(values) => {
            let values = values
                .iter()
                .map(|value| scalar_to_python(py, value))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        formulars::ParameterValue::Map(entries) => {
            let entries = entries.iter().map(|(name, value)| (name, value));
            Ok(parameters_to_python(py, entries)?.into_any().unbind())
        }
    }
}

fn parameters_to_python<'py, 'a>(
    py: Python<'py>,
    parameters: impl IntoIterator<Item = (impl AsRef<str>, &'a formulars::ParameterValue)>,
) -> PyResult<Bound<'py, PyDict>> {
    let map = PyDict::new(py);
    for (name, value) in parameters {
        map.set_item(name.as_ref(), parameter_to_python(py, value)?)?;
    }
    Ok(map)
}

fn scalar_to_python(py: Python<'_>, value: &Scalar) -> PyResult<Py<PyAny>> {
    PySeries(value.clone().into_series("".into()))
        .into_pyobject(py)?
        .call_method0("item")
        .map(Bound::unbind)
}

fn component_key_to_python(py: Python<'_>, key: &formulars::ComponentKey) -> PyResult<Py<PyAny>> {
    match key {
        formulars::ComponentKey::Scalar(value) => scalar_to_python(py, value),
        formulars::ComponentKey::Tuple(keys) => {
            let items = keys
                .iter()
                .map(|key| component_key_to_python(py, key))
                .collect::<PyResult<Vec<_>>>()?;

            Ok(PyTuple::new(py, items)?.into_any().unbind())
        }
    }
}
