import datetime
import functools
import pickle

import polars
import pytest
from polars.testing import assert_frame_equal

import formulars
from formulars import Role, StatefulTransform, TransformState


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


def learn_bounds(x, p=0.5):
    upper = x.quantile(p, interpolation="nearest")
    return TransformState(lower_bound=x.min(), upper_bound=upper)


def clip(state, x, **_):
    return x.clip(**state)


# Only functions of a module can be pickled
def return_state(values, x):
    return TransformState(**values)


def ignore_state(state, x):
    return x


def learn(values):
    """Learns `values` whatever the data is"""
    return StatefulTransform(
        fit=functools.partial(return_state, values), transform=ignore_state
    )


def fit(source, transform, data):
    formulas = formulars.parse(source, transforms={"f": transform})
    return formulas.fit(data)


def state(formula):
    (term,) = formula.terms(Role.Independent)
    return dict(term.factors[0].call.state)


def test_states_are_learned_once_and_reused(data):
    formulas = formulars.parse(
        "y ~ winsorize(negate(x), p=0.5) - 1",
        transforms={
            "negate": lambda x: -x,
            "winsorize": StatefulTransform(fit=learn_bounds, transform=clip),
        },
    )
    models = formulas.fit(data)
    assert state(models.fitted[0]) == {"lower_bound": -5.0, "upper_bound": -3.0}
    new = polars.DataFrame({"y": [0.0, 0.0], "x": [-100.0, 4.0]})
    assert models.transform(new)[0].design().rows() == [(0.0, -3.0), (0.0, -4.0)]


def test_states_are_values_or_frames(data):
    values = {
        "missing": None,
        "flag": True,
        "count": 3,
        "text": "a",
        "date": datetime.date(2020, 1, 2),
        "time": datetime.datetime(2020, 1, 2, 3),
    }
    table = polars.DataFrame({"key": ["a"], "value": [1.0]})
    learned = {**values, "table": table, "knots": table["value"]}
    fitted = fit("y ~ f(x) - 1", learn(learned), data).fitted
    # Twice, since a loaded formula must still know its transforms
    loaded = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(fitted))))
    for formula in (fitted[0], loaded[0]):
        received = state(formula)
        assert_frame_equal(received.pop("table"), table)
        assert received.pop("knots").to_list() == [1.0]
        assert received == values


def test_other_states_are_rejected(data):
    def return_dict(x):
        return {}

    transform = StatefulTransform(fit=return_dict, transform=ignore_state)
    with pytest.raises(TypeError, match="expected a TransformState, received dict"):
        fit("y ~ f(x)", transform, data)
    with pytest.raises(TypeError, match="Series or DataFrame, received object"):
        TransformState(value=object())  # ty: ignore[invalid-argument-type]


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
