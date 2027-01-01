import datetime
import pickle

import polars
import pytest
from polars.testing import assert_frame_equal

import formulars
from formulars import StatefulTransform, TransformState


@pytest.fixture
def data() -> polars.DataFrame:
    return polars.DataFrame({"y": [1.0, 2.0, 4.0], "x": [1.0, 5.0, 3.0]})


# Only functions of a module can be pickled
def powers(x):
    return polars.DataFrame({"first": x, "second": x**2})


def test_functions_receive_series_and_python_values(data):
    received = []

    def record(*arguments, **keywords):
        received.append((arguments, keywords))
        return arguments[1]

    source = "y ~ f(2, x, -1.5, text='a', flag=true, items=[1, 2], levels={'a': 1})"
    formulars.parse(source, transforms={"f": record}).fit(data)
    ((first, x, last), keywords) = received[0]
    assert (first, last) == (2, -1.5)
    assert isinstance(x, polars.Series)
    assert x.to_list() == [1.0, 5.0, 3.0]
    assert keywords == {
        "text": "a",
        "flag": True,
        "items": [1, 2],
        "levels": {"a": 1},
    }


def test_functions_cannot_change_the_data(data):
    def overwrite(x):
        x[0] = 100.0
        return x

    original = data.clone()
    formulas = formulars.parse("y ~ f(x) + x", transforms={"f": overwrite})
    design = formulas.fit(data)[0].design()
    assert design["f(x)"].to_list() == [100.0, 5.0, 3.0]
    assert design["x"].to_list() == [1.0, 5.0, 3.0]
    assert_frame_equal(data, original)


@pytest.mark.parametrize(
    ("transforms", "exception", "message"),
    [
        (
            {"f": 2},
            TypeError,
            "expected a function or a StatefulTransform as `f`, received int",
        ),
        ({"log": abs}, ValueError, "`log` is built in"),
    ],
)
def test_invalid_functions_are_rejected_by_parse(transforms, exception, message):
    with pytest.raises(exception, match=message):
        formulars.parse("y ~ x", transforms=transforms)


def test_exceptions_name_the_call(data):
    def fail(x):
        raise RuntimeError("the reason")

    formulas = formulars.parse("y ~ log(f(x))", transforms={"f": fail})
    with pytest.raises(RuntimeError, match="the reason") as error:
        formulas.fit(data)
    assert error.value.__notes__ == ["raised in the call `f(x)` of a formula"]


def test_functions_must_return_polars_data(data):
    formulas = formulars.parse("y ~ f(x)", transforms={"f": lambda x: x.mean()})
    message = "expected a Series or DataFrame, received float"
    with pytest.raises(TypeError, match=message):
        formulas.fit(data)


def test_formulas_with_functions_can_be_pickled(data):
    formulas = formulars.parse("y ~ powers(x)", transforms={"powers": powers})
    models = formulas.fit(data)
    refitted = pickle.loads(pickle.dumps(formulas)).fit(data)[0]
    single = pickle.loads(pickle.dumps(formulas[0])).fit(data)
    # Twice, since a loaded formula must still know its functions
    loaded = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(models.fitted))))
    for restored in (refitted, single, loaded.transform(data)[0]):
        assert_frame_equal(restored.design(), models[0].design())


def test_states_are_reused_on_new_data(data):
    def fit(x, *, p):
        return TransformState(lower_bound=x.quantile(p), upper_bound=x.quantile(1 - p))

    def transform(state, x):
        return x.clip(**state)

    winsorize = StatefulTransform(fit=fit, transform=transform)
    formulas = formulars.parse("y ~ f(x, p=0) - 1", transforms={"f": winsorize})
    new = polars.DataFrame({"y": [0.0, 0.0], "x": [-100.0, 100.0]})
    design = formulas.fit(data).transform(new)[0].design()
    assert design.rows() == [(0.0, 1.0), (0.0, 5.0)]


def test_states_hold_values_and_frames():
    values = {
        "missing": None,
        "flag": True,
        "count": 3,
        "text": "a",
        "date": datetime.date(2020, 1, 2),
        "time": datetime.datetime(2020, 1, 2, 3),
    }
    table = polars.DataFrame({"key": ["a"], "value": [1.0]})
    state = TransformState(**values, table=table, knots=table["value"])
    assert state == TransformState(**state)
    received = dict(state)
    assert_frame_equal(received.pop("table"), table)
    assert received.pop("knots").to_list() == [1.0]
    assert received == values


def test_states_cannot_hold_other_objects():
    with pytest.raises(TypeError, match="Series or DataFrame, received object"):
        TransformState(value=object())  # ty: ignore[invalid-argument-type]


def test_fit_must_return_a_state(data):
    def return_dict(x):
        return {}

    transform = StatefulTransform(fit=return_dict, transform=lambda state, x: x)
    formulas = formulars.parse("y ~ f(x)", transforms={"f": transform})
    with pytest.raises(TypeError, match="expected a TransformState, received dict"):
        formulas.fit(data)


def test_methods_are_rejected():
    class Center:
        def fit(self, x):
            self.mean = x.mean()
            return TransformState()

        def transform(self, state, x):
            return x - self.mean

    center = Center()
    with pytest.raises(TypeError, match="must be functions, received a method"):
        StatefulTransform(fit=center.fit, transform=center.transform)


@pytest.mark.parametrize(
    "transform", [lambda state, z, x: x, lambda state, x, z, p=1: x]
)
def test_transform_must_take_the_columns_of_fit(transform):
    with pytest.raises(TypeError, match=r"the columns of `fit` \(x, z\), received"):
        StatefulTransform(fit=lambda x, z, p=1: TransformState(), transform=transform)
