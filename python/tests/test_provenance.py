import datetime

import polars
import pytest
from polars.testing import assert_series_equal

import formulars
from formulars import Role


@pytest.fixture
def data():
    return polars.DataFrame(
        {"y": [1.0, 2.0, 3.0], "g": ["a", "b", "c"], "x": [2.0, 3.0, 4.0]}
    )


def first_call(source: str) -> formulars.TransformCall:
    (term,) = formulars.parse(f"y ~ {source} - 1")[0].terms(Role.Independent)
    call = term.factors[0].call
    assert call is not None
    return call


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("log(x)", {}),
        ("poly(x, 2, raw=true)", {"degree": 2, "raw": True}),
        ("C(g, omit='a')", {"omit": "a"}),
        ("C(g, omit=['a', 'b'])", {"omit": ["a", "b"]}),
        ("C(g, bin={'ab': ['a', 'b']})", {"bin": {"ab": ["a", "b"]}}),
    ],
)
def test_parameters_convert_to_python_values(source, expected):
    parameters = first_call(source).parameters
    assert parameters == expected
    assert [type(value) for value in parameters.values()] == [
        type(value) for value in expected.values()
    ]


@pytest.mark.parametrize(("literal", "expected"), [("2", 2), ("2.0", 2.0)])
def test_inputs_are_columns_calls_or_literals(literal, expected):
    column, call, constant = first_call(f"sub(x, log(z), {literal})").inputs
    assert (column.column, column.call, column.literal) == ("x", None, None)
    assert (call.column, call.literal) == (None, None)
    assert call.call is not None
    assert call.call.name == "log"
    assert (constant.column, constant.call) == (None, None)
    assert type(constant.literal) is type(expected)
    assert constant.literal == expected


@pytest.mark.parametrize(
    ("values", "dtype", "key_type"),
    [
        ([False, True], polars.Boolean, bool),
        ([1, 2], polars.Int32, int),
        ([1.5, 2.5], polars.Float32, float),
        (["a", "b"], polars.String, str),
        (["a", "b"], polars.Categorical, str),
        (["a", "b"], polars.Enum(["a", "b"]), str),
        ([b"a", b"b"], polars.Binary, bytes),
        ([[1], [2]], polars.List(polars.Int64), polars.Series),
    ],
)
def test_level_keys_convert_to_python_values(values, dtype, key_type):
    data = polars.DataFrame({"y": [1.0, 2.0], "g": polars.Series(values, dtype=dtype)})
    model = formulars.parse("y ~ C(g) - 1").fit(data)[0]
    columns = model.fitted.columns(Role.Independent)
    for column, expected in zip(columns, values, strict=True):
        key = column.contributions[0].key
        assert type(key) is key_type
        if isinstance(key, polars.Series):
            assert_series_equal(key, polars.Series("", expected))
        else:
            assert key == expected


def test_loading_keys_are_tuples(data):
    model = formulars.parse("y ~ 1 | g[x]").fit(data)[0]
    columns = model.fitted.columns(Role.FixedEffect)
    keys = [column.contributions[0].key for column in columns]
    assert keys == ["group", ("loading", 1)]


def test_columns_expose_their_name_and_contributions(data):
    model = formulars.parse("y ~ C(g):x - 1").fit(data)[0]
    (term,) = model.fitted.terms(role=Role.Independent)
    for columns in (term.columns, model.fitted.columns(role=Role.Independent)):
        assert len(columns) == 3
        column = columns[0]
        assert column.name == "C(g)[`a`]:x"
        assert column.short_name == "g::a:x"
        assert model.design()[column.name].to_list() == [2.0, 0.0, 0.0]
        contributions = column.contributions
        assert [entry.factor.column for entry in contributions] == [None, "x"]
        assert [entry.key for entry in contributions] == ["a", None]


def test_columns_have_the_names_and_order_of_the_design(data):
    model = formulars.parse("y ~ x + C(g) | g[x]").fit(data)[0]
    for role in (Role.Dependent, Role.Independent, Role.FixedEffect):
        names = [column.name for column in model.fitted.columns(role)]
        assert names == model.select(role).design().columns


def test_columns_of_an_absent_role_raise_key_error(data):
    model = formulars.parse("y ~ x").fit(data)[0]
    with pytest.raises(KeyError):
        model.fitted.columns(Role.FixedEffect)


@pytest.mark.xfail(
    strict=True,
    reason="Polars DataFrame export loses zero-column height: formula#96",
)
def test_frame_without_columns_keeps_its_height(data):
    model = formulars.parse("y ~ x").fit(data)[0]
    assert model.select_terms("x - x", Role.Independent).design().height == 3


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x + log(x) + poly(x, 1)", [{}, {}, {}]),
        ("C(g)", [{"g": "a"}, {"g": "b"}, {"g": "c"}]),
        ("g:x", [{"g": "a"}, {"g": "b"}, {"g": "c"}]),
        ("i(x, ref=2) + x", [{"x": 3.0}, {"x": 4.0}, {}]),
        ("C(g, keep='a'):C(x, keep=2)", [{"g": "a", "x": 2.0}]),
        ("C(g, bin={'low': ['a', 'b']})", [{"g": "low"}, {"g": "c"}]),
    ],
)
def test_columns_expose_their_levels(data, source, expected):
    model = formulars.parse(f"0 + {source}").fit(data, full_rank=False)[0]
    columns = model.fitted.columns(Role.Independent)
    assert [column.levels for column in columns] == expected


@pytest.mark.parametrize(
    ("effect", "regressors"),
    [
        ("g", "C(g)"),
        ("`a b`", "C(`a b`)"),
        ("small", "C(small)"),
        ("large:g", "C(large):C(g)"),
        ("flag:day:g", "C(flag):C(day):C(g)"),
        ("g[large]", "C(g)"),
    ],
)
def test_fixed_effects_name_their_levels_as_regressors(effect, regressors):
    data = polars.DataFrame(
        {
            "g": ["x`y", "b", "b"],
            "a b": [1, 2, 3],
            "small": polars.Series([0.1, 0.2, 0.1], dtype=polars.Float32),
            "large": [2e20, 1.0, 2.0],
            "flag": [True, False, True],
            "day": [datetime.date(2020, 1, day) for day in (1, 2, 2)],
        }
    )
    formula = f"0 ~ 0 + {regressors} | {effect}"
    model = formulars.parse(formula).fit(data, full_rank=False)[0]
    (fixed_effect,) = model.fitted.fixed_effects
    names = fixed_effect.level_names()
    assert len(names) == fixed_effect.levels.height
    # A row has the value 1 in the regressor that its level names
    design = model.select(Role.Independent).design()
    regressors = {
        column.short_name: design[column.name]
        for column in model.fitted.columns(Role.Independent)
    }
    codes = model.fixed_effects[0].codes
    assert [regressors[names[code]][row] for row, code in enumerate(codes)] == [1, 1, 1]
