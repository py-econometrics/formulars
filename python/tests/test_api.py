import copy
import pickle
import subprocess
import sys

import polars
import pytest
from polars.testing import assert_frame_equal, assert_series_equal

import formulars
from formulars import Role


@pytest.fixture
def data() -> polars.DataFrame:
    return polars.DataFrame(
        {
            "y": [1.0, 2.0, 3.0],
            "x": [4.0, 5.0, 6.0],
            "z": [7.0, 8.0, 9.0],
            "firm": ["a", "b", "a"],
        }
    )


def names(factors: tuple[formulars.Factor, ...]) -> list[str | None]:
    return [factor.column for factor in factors]


@pytest.mark.parametrize(
    ("formulas", "expected"),
    [
        ("y ~ x", ["y ~ x"]),
        (["y ~ x", "y ~ z"], ["y ~ x", "y ~ z"]),
        (("y ~ x", "y ~ z"), ["y ~ x", "y ~ z"]),
        ([], []),
    ],
)
def test_parse_accepts_a_string_or_a_sequence(formulas, expected):
    assert [str(formula) for formula in formulars.parse(formulas)] == expected


@pytest.mark.parametrize("formulas", [42, b"y ~ x", ["y ~ x", 42]])
def test_parse_rejects_other_types(formulas):
    with pytest.raises(TypeError):
        formulars.parse(formulas)


def test_a_term_is_the_only_column_of_its_formula(data):
    formula = formulars.parse_term("I(x + z)")
    expected = data.select((polars.col("x") + polars.col("z")).alias("add(x, z)"))
    model = formulars.parse(str(formula)).fit(data)[0]
    assert_frame_equal(model.design(), expected)
    with pytest.raises(SyntaxError):
        formulars.parse_term("x + z")


@pytest.mark.parametrize("formulas", ["y ~", ["y ~"]])
def test_syntax_errors_raise_syntax_error(formulas):
    with pytest.raises(SyntaxError):
        formulars.parse(formulas)


@pytest.mark.parametrize(
    ("formula", "line", "column"),
    [("y ~ (`größe` + )", 1, 16), ("y ~ x\n+ z z", 2, 5)],
)
def test_syntax_errors_have_a_position(formula, line, column):
    with pytest.raises(SyntaxError) as error:
        formulars.parse(["y ~ x", formula])
    assert (error.value.lineno, error.value.offset) == (line, column)


def test_fit_and_transform_errors_raise_value_error(data):
    formulas = formulars.parse("y ~ x")
    models = formulas.fit(data)
    for call in (formulas.fit, models.transform, models[0].transform):
        with pytest.raises(ValueError):
            call(data.drop("x"))


def test_formulas_support_lookup_by_position_and_source(data):
    formulas = formulars.parse(["y ~ x", "y ~ z"])
    models = formulas.fit(data)
    assert len(formulas) == len(models) == 2
    for key in (1, -1, " y~z "):
        assert str(formulas[key]) == models[key].formula == "y ~ z"
    for key in (0, -2):
        assert str(formulas[key]) == models[key].formula == "y ~ x"


@pytest.mark.parametrize(
    ("key", "exception"),
    [
        (1, IndexError),
        (-2, IndexError),
        ("y ~ missing", KeyError),
        ("y ~", SyntaxError),
    ],
)
def test_invalid_keys_raise(data, key, exception):
    formulas = formulars.parse("y ~ x")
    for collection in (formulas, formulas.fit(data)):
        with pytest.raises(exception):
            collection[key]


def test_unfitted_terms_belong_to_a_role():
    formula = formulars.parse("y ~ x:z - 1")[0]
    assert [names(term.factors) for term in formula.terms(Role.Dependent)] == [["y"]]
    assert [names(term.factors) for term in formula.terms(Role.Independent)] == [
        ["x", "z"]
    ]


def test_terms_name_the_columns_that_they_read():
    formula = formulars.parse("y ~ log(x):C(`a b`) + I(z*z) - 1 | firm[w]")[0]
    names = [term.input_names for term in formula.terms(Role.Independent)]
    assert names == [{"x", "a b"}, {"z"}]
    (term,) = formula.terms(Role.FixedEffect)
    assert term.input_names == {"firm", "w"}


def test_children_belong_to_a_role(data):
    formulas = formulars.parse("[z ~ x] ~ x")
    model = formulas.fit(data)[0]
    for parent in (formulas[0], model, model.fitted):
        assert len(parent.children(Role.Dependent)) == 1
        assert len(parent.children(Role.Independent)) == 0


def test_first_stages_are_formulas(data):
    formula = formulars.parse("y ~ 1 + [x ~ z] | firm")[0]
    stages = formula.first_stages()
    expected = formulars.parse("x ~ z | firm")
    assert [str(stage) for stage in stages] == [str(expected[0])]
    model = stages.fit(data)[0]
    assert model.select(Role.Independent).design().columns == ["z"]


def test_input_names_are_the_columns_that_a_formula_reads(data):
    formulas = formulars.parse(["log(y) ~ `x`:z | firm[x]", "y ~ 1 + [x ~ C(z)]"])
    assert formulas.input_names == {"y", "x", "z", "firm"}
    assert formulas[0].input_names == {"y", "x", "z", "firm"}
    assert formulas[1].input_names == {"y", "x", "z"}
    fitted = formulas.fit(data)[0].fitted
    assert fitted.input_names == {"y", "x", "z", "firm"}
    assert fitted.select(Role.Independent).input_names == {"x", "z"}


def test_unfitted_fixed_effects_expose_group_loadings_and_intercept():
    formula = formulars.parse("y ~ x | firm:year[[z]]")[0]
    (effect,) = formula.fixed_effects
    (term,) = formula.terms(Role.FixedEffect)
    assert term.fixed_effect is not None
    for value in (effect, term.fixed_effect):
        assert names(value.group) == ["firm", "year"]
        assert names(value.loadings) == ["z"]
        assert value.intercept is False


def test_built_fixed_effects_expose_codes_loadings_and_levels(data):
    model = formulars.parse("y ~ 1 | firm[[x]]").fit(data)[0]
    (effect,) = model.fixed_effects
    assert effect.codes.to_list() == [0, 1, 0]
    assert effect.intercept is False
    assert [loading.to_list() for loading in effect.loadings] == [[4.0, 5.0, 6.0]]
    assert effect.levels["firm"].to_list() == ["a", "b"]
    assert names(effect.effect.group) == ["firm"]


def test_fitted_fixed_effects_expose_their_levels(data):
    model = formulars.parse("y ~ x | firm + firm:z[x]").fit(data)[0]
    for fitted in (model.fitted, pickle.loads(pickle.dumps(model.fitted))):
        effects = fitted.fixed_effects
        assert [str(entry.effect) for entry in effects] == ["firm", "firm:z[x]"]
        for effect, built in zip(effects, model.fixed_effects):
            assert_frame_equal(effect.levels, built.levels)
    assert model.fitted.select(Role.Independent).fixed_effects == ()


def test_fixed_effects_support_lookup_by_source(data):
    formulas = formulars.parse("y ~ 1 | firm + firm:z[[x]]")
    formula = formulas[0]
    model = formulas.fit(data)[0]
    assert names(formula.fixed_effect("firm:z[[x]]").group) == ["firm", "z"]
    assert names(model.fixed_effect("firm:z[[x]]").effect.group) == ["firm", "z"]
    for target in (formula, model):
        with pytest.raises(KeyError):
            target.fixed_effect("z")


def test_fixed_effects_keep_their_order(data):
    formulas = formulars.parse("y ~ 1 | z + firm")
    groups = [names(effect.group) for effect in formulas[0].fixed_effects]
    assert groups == [["z"], ["firm"]]
    effects = formulas.fit(data)[0].fixed_effects
    assert [names(effect.effect.group) for effect in effects] == groups


def test_regressors_are_sorted_by_their_number_of_factors(data):
    model = formulars.parse("y ~ x:z + z + x - 1").fit(data)[0]
    assert model.formula == "y ~ z + x + x:z - 1"
    for built in (model, model.transform(data)):
        assert built.design().columns == ["y", "z", "x", "x:z"]


def test_formula_that_reads_no_column_keeps_the_number_of_rows(data):
    (model,) = formulars.parse("0 ~ 1").fit(data)

    assert model.design().height == 3


def test_frame_of_a_transformed_collection_has_the_new_rows(data):
    models = formulars.parse("y ~ x - 1").fit(data)
    transformed = models.transform(data.tail(1))
    assert_frame_equal(transformed[0].design(), data.tail(1).select("y", "x"))


def test_is_valid_returns_a_named_mask():
    data = polars.DataFrame({"y": [1.0, None], "x": [3.0, 4.0]})
    models = formulars.parse("y ~ x").fit(data)
    expected = polars.Series("is_valid", [True, False])
    assert_series_equal(models[0].is_valid(), expected)
    assert_series_equal(models.is_valid(), expected)


def test_is_valid_of_no_formulas_raises_value_error(data):
    with pytest.raises(ValueError):
        formulars.parse([]).fit(data).is_valid()


def test_fit_drops_dependent_columns_unless_disabled(data):
    formulas = formulars.parse("y ~ C(firm)")
    assert formulas.fit(data)[0].design().columns == ["y", "1", "C(firm)[`b`]"]
    assert formulas.fit(data, full_rank=False)[0].design().width == 4


@pytest.mark.parametrize(
    ("roles", "expected"),
    [
        (Role.Independent, ["x"]),
        ([Role.Independent], ["x"]),
        ((Role.Independent, Role.Dependent), ["y", "x"]),
    ],
)
def test_select_accepts_a_role_or_a_sequence(data, roles, expected):
    models = formulars.parse("y ~ x - 1").fit(data)
    assert models[0].select(roles).design().columns == expected
    assert models.select(roles)[0].design().columns == expected


def test_invalid_role_selections_raise(data):
    models = formulars.parse("y ~ x").fit(data)
    for target in (models, models[0], models.fitted, models[0].fitted):
        with pytest.raises(KeyError):
            target.select(Role.FixedEffect)
        with pytest.raises(ValueError):
            target.select([])


def test_select_terms_accepts_role_by_name(data):
    model = formulars.parse("y ~ x + z").fit(data)[0]
    assert model.select_terms("z", role=Role.Independent).design().columns == ["z"]


@pytest.mark.parametrize(
    ("arguments", "exception"),
    [
        (("firm", Role.FixedEffect), KeyError),
        (("missing", Role.Independent), KeyError),
        (("x +", Role.Independent), SyntaxError),
        (("x", "Independent"), TypeError),
        (("x",), TypeError),
    ],
)
def test_invalid_term_selections_raise(data, arguments, exception):
    model = formulars.parse("y ~ x + z").fit(data)[0]
    with pytest.raises(exception):
        model.select_terms(*arguments)


def test_state_maps_names_to_frames(data):
    model = formulars.parse("y ~ 1 | firm").fit(data)[0]
    call = model.fitted.terms(Role.FixedEffect)[0].factors[0].call
    assert call is not None
    encoder = call.inputs[0].call
    assert encoder is not None
    state = encoder.state
    assert state is not None
    assert len(state) == 1
    assert set(state) == {"levels"}
    levels = state["levels"]
    assert isinstance(levels, polars.DataFrame)
    assert_frame_equal(levels, polars.DataFrame({"firm": ["a", "b"]}))
    with pytest.raises(KeyError):
        state["missing"]


def test_state_of_a_function_is_empty(data):
    model = formulars.parse("y ~ log(x) - 1").fit(data)[0]
    call = model.fitted.terms(Role.Independent)[0].factors[0].call
    assert call is not None
    assert call.state is not None
    assert len(call.state) == 0


def test_changing_a_returned_object_leaves_the_model_unchanged(data):
    model = formulars.parse("y ~ C(firm, omit='a') | z").fit(data)[0]
    effect = model.fixed_effects[0]
    column = model.fitted.columns(Role.Independent)[0]
    call = column.contributions[0].factor.call
    assert call is not None

    model.design().drop_in_place("y")
    effect.levels.drop_in_place("z")
    model.design()[column.name][0] = True
    call.parameters.clear()

    assert "y" in model.design().columns
    assert effect.levels.columns == ["z"]
    assert model.design()[column.name].to_list() == [False, True, False]
    assert call.parameters == {"omit": "a"}


def test_fitted_formulas_transform_without_the_built_ones(data):
    source = "y ~ scale(x) + C(firm)"
    models = formulars.parse(source).fit(data)
    expected = models[0].design()
    fitted = models.fitted
    assert len(fitted) == 1
    for transformed in (
        fitted.transform(data)[0],
        fitted[0].transform(data),
        fitted[source].transform(data),
        models[0].fitted.transform(data),
    ):
        assert_frame_equal(transformed.design(), expected)


def test_a_selected_fitted_formula_needs_only_its_inputs(data):
    models = formulars.parse("y ~ x - 1 | firm").fit(data)
    for fitted in (
        models.select(Role.Independent)[0].fitted,
        models.fitted.select(Role.Independent)[0],
        models[0].fitted.select(Role.Independent),
        models[0].fitted.select_terms("x", role=Role.Independent),
    ):
        assert [column.name for column in fitted.columns(Role.Independent)] == ["x"]
        assert fitted.terms(Role.Dependent) == ()
        assert fitted.transform(data.select("x")).design().columns == ["x"]


def test_fitted_formulas_can_be_copied(data):
    models = formulars.parse("y ~ x | firm").fit(data)
    for value in (models, models[0], models.fitted, models[0].fitted):
        assert copy.copy(value) is value
        assert copy.deepcopy(value) is value


def test_unfitted_formulas_can_be_pickled():
    formulas = formulars.parse(["y ~ x", "y ~ z + [x ~ z]"])
    loaded = pickle.loads(pickle.dumps(formulas))
    assert [str(formula) for formula in loaded] == [str(entry) for entry in formulas]
    for formula in formulas:
        assert str(pickle.loads(pickle.dumps(formula))) == str(formula)


@pytest.mark.parametrize("role", [Role.Dependent, Role.Independent, Role.FixedEffect])
def test_roles_can_be_pickled(role):
    assert pickle.loads(pickle.dumps(role)) is role


def test_fitted_formulas_can_be_pickled(data):
    models = formulars.parse(["y ~ x", "y ~ scale(x) + firm"]).fit(data)
    expected = models[1].design()
    loaded = pickle.loads(pickle.dumps(models.fitted))
    assert_frame_equal(loaded[1].transform(data).design(), expected)
    fitted = pickle.loads(pickle.dumps(models[1].fitted))
    assert_frame_equal(fitted.transform(data).design(), expected)


def test_pickled_formulas_can_be_selected_after_loading(data):
    fitted = formulars.parse("y ~ scale(x) - 1").fit(data)[0].fitted
    loaded = pickle.loads(pickle.dumps(fitted))
    (column,) = loaded.columns(Role.Independent)
    predictors = loaded.select(Role.Independent).transform(data.select("x"))
    assert predictors.design().columns == [column.name]


def test_pickling_built_formulas_points_to_the_fitted_ones(data):
    models = formulars.parse("y ~ x").fit(data)
    for value in (models, models[0]):
        with pytest.raises(TypeError, match="fitted"):
            pickle.dumps(value)


def test_pickling_a_selection_raises_type_error(data):
    fitted = formulars.parse("y ~ x | firm").fit(data).fitted
    for value in (fitted.select(Role.Independent), fitted[0].select(Role.Independent)):
        with pytest.raises(TypeError):
            pickle.dumps(value)


@pytest.mark.parametrize("fitted", [polars.String, polars.Enum(["a", "b", "c"])])
@pytest.mark.parametrize(
    "changed", [polars.String, polars.Categorical, polars.Enum(["new", "b", "a"])]
)
def test_text_and_categories_are_compared_by_their_text(fitted, changed):
    data = polars.DataFrame({"g": polars.Series(["a", "b", "c"], dtype=fitted)})
    model = formulars.parse("0 ~ C(g, keep='b') - 1 | g").fit(data)[0]
    new = polars.DataFrame({"g": polars.Series(["b", "new", "a"], dtype=changed)})
    transformed = model.transform(new)
    assert transformed.design().to_series().to_list() == [True, None, False]
    assert transformed.fixed_effects[0].codes.to_list() == [1, None, 0]


def test_categorical_codes_are_the_same_in_another_process():
    firm = polars.Series(["c", "a", "b"], dtype=polars.Categorical)
    data = polars.DataFrame({"y": [1.0, 2.0, 3.0], "firm": firm})
    model = formulars.parse("y ~ 1 | firm").fit(data)[0]
    # The other process has seen the categories in a different order
    script = """
import pickle, sys, polars
firm = polars.Series("firm", ["b", "a", "c"], dtype=polars.Categorical)
model = pickle.load(sys.stdin.buffer)
data = polars.DataFrame({"y": [1.0, 2.0, 3.0], "firm": firm})
print(model.transform(data).fixed_effects[0].codes.to_list())
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=pickle.dumps(model.fitted),
        capture_output=True,
        check=True,
    )
    assert result.stdout.decode().strip() == "[1, 0, 2]"
