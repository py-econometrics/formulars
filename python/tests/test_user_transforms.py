import datetime
import pickle

import polars
import pytest
from polars.testing import assert_frame_equal

import formulars
from formulars import Role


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
            "expected a function or a stateful transform, received int",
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


class Winsorize:
    def fit(self, x, p=0.5):
        return {"lower": x.min(), "upper": x.quantile(p, interpolation="nearest")}

    def transform(self, state, x, p=0.5):
        return x.clip(state["lower"], state["upper"])


# Only transforms of a module can be pickled
class Returns:
    """Learns `state` whatever the data is"""

    def __init__(self, state):
        self.state = state

    def fit(self, x):
        return self.state

    def transform(self, state, x):
        return x


def fit(source, transform, data):
    formulas = formulars.parse(source, transforms={"f": transform})
    return formulas.fit(data)


def state(formula):
    (term,) = formula.terms(Role.Independent)
    learned = term.factors[0].call.state
    return {name: learned[name] for name in learned}


def test_states_are_learned_once_and_reused(data):
    formulas = formulars.parse(
        "y ~ winsorize(negate(x), p=0.5) - 1",
        transforms={"negate": lambda x: -x, "winsorize": Winsorize()},
    )
    models = formulas.fit(data)
    assert state(models.fitted[0]) == {"lower": -5.0, "upper": -3.0}
    new = polars.DataFrame({"y": [0.0, 0.0], "x": [-100.0, 4.0]})
    assert models.transform(new)[0].design().rows() == [(0.0, -3.0), (0.0, -4.0)]


def test_states_are_plain_values(data):
    values = {
        "missing": None,
        "flag": True,
        "count": 3,
        "text": "a",
        "date": datetime.date(2020, 1, 2),
        "time": datetime.datetime(2020, 1, 2, 3),
    }
    table = polars.DataFrame({"key": ["a"], "value": [1.0]})
    fitted = fit("y ~ f(x) - 1", Returns({**values, "table": table}), data).fitted
    # Twice, since a loaded formula must still know its transforms
    loaded = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(fitted))))
    for formula in (fitted[0], loaded[0]):
        learned = state(formula)
        assert_frame_equal(learned.pop("table"), table)
        assert learned == values


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ((1, 2), "must return the state as a dictionary, received tuple"),
        ({"a": [1, 2]}, "state `a` must be a number, text, date or DataFrame"),
    ],
)
def test_other_states_are_rejected(data, state, message):
    with pytest.raises(TypeError, match=message):
        fit("y ~ f(x)", Returns(state), data)


class Remembers:
    """Wrongly keeps what it learned on `self` instead of returning it"""

    def fit(self, x):
        self.mean = x.mean()
        return {}

    def transform(self, state, x):
        return x - self.mean


def test_nothing_is_kept_on_the_object(data):
    transform = Remembers()
    with pytest.raises(AttributeError, match="no attribute 'mean'"):
        fit("y ~ f(x)", transform, data)
    assert not hasattr(transform, "mean")


class Shift:
    def __init__(self, by):
        self.by = by

    def fit(self, x):
        return {}

    def transform(self, state, x):
        return x + self.by


def test_changing_an_object_does_not_change_formulas(data):
    transform = Shift(1.0)
    models = fit("y ~ f(x) - 1", transform, data)
    transform.by = 100.0
    design = models.transform(data)[0].design()
    assert design["f(x)"].to_list() == [2.0, 6.0, 4.0]


class OnlyFit:
    def fit(self, x):
        return {}

    def __call__(self, x):
        return x


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        (Winsorize, "received the class Winsorize"),
        (OnlyFit(), "OnlyFit needs the methods"),
    ],
)
def test_incomplete_transforms_are_rejected_by_parse(transform, message):
    with pytest.raises(TypeError, match=message):
        formulars.parse("y ~ f(x)", transforms={"f": transform})


class DifferentArguments:
    def fit(self, x, p):
        raise RuntimeError("`fit` was called although `transform` cannot be")

    def transform(self, state, x):
        return x


@pytest.mark.parametrize(
    ("source", "transform", "message"),
    [
        (
            "y ~ f(x, q=1)",
            Winsorize(),
            "`fit` doesn't accept the arguments of the call",
        ),
        (
            "y ~ f(x, p=1)",
            DifferentArguments(),
            "`transform` doesn't accept the arguments of the call",
        ),
    ],
)
def test_both_methods_must_accept_the_arguments(data, source, transform, message):
    with pytest.raises(TypeError, match=message):
        fit(source, transform, data)
