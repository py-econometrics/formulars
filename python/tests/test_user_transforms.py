import pickle

import polars
import pytest
from polars.testing import assert_frame_equal

import formulars


@pytest.fixture
def data() -> polars.DataFrame:
    return polars.DataFrame(
        {"y": [1.0, 2.0, 4.0], "x": [1.0, 5.0, 3.0], "z": [2.0, 1.0, 1.0]}
    )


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


def test_functions_from_numpy_can_be_used(data):
    numpy = pytest.importorskip("numpy")
    formulas = formulars.parse(
        "y ~ log1p(x) + double(x) + powers(x) - 1",
        transforms={
            "log1p": numpy.log1p,
            "double": lambda x: x.to_numpy() * 2,
            "powers": lambda x: numpy.column_stack([x, x**2]),
        },
    )
    design = formulas.fit(data)[0].design()
    numpy.testing.assert_allclose(design["log1p(x)"], numpy.log1p(data["x"]))
    assert design["double(x)"].to_list() == [2.0, 10.0, 6.0]
    assert design["powers(x)[`0`]"].to_list() == [1.0, 5.0, 3.0]
    assert design["powers(x)[`1`]"].to_list() == [1.0, 25.0, 9.0]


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
        ({"f": 2}, TypeError, "expected a function, received int"),
        ({"log": abs}, ValueError, "`log` is built in"),
    ],
)
def test_invalid_functions_are_rejected_by_parse(transforms, exception, message):
    with pytest.raises(exception, match=message):
        formulars.parse("y ~ x", transforms=transforms)


def test_exceptions_are_kept_as_the_cause(data):
    def fail(x):
        raise RuntimeError("the reason")

    formulas = formulars.parse("y ~ f(x)", transforms={"f": fail})
    with pytest.raises(ValueError, match=r"f\(x\): RuntimeError: the reason") as error:
        formulas.fit(data)
    assert isinstance(error.value.__cause__, RuntimeError)


def test_functions_can_be_interrupted(data):
    def interrupt(x):
        raise KeyboardInterrupt

    formulas = formulars.parse("y ~ f(x)", transforms={"f": interrupt})
    with pytest.raises(KeyboardInterrupt):
        formulas.fit(data)


def test_functions_must_not_return_a_scalar(data):
    formulas = formulars.parse("y ~ f(x)", transforms={"f": lambda x: x.mean()})
    with pytest.raises(ValueError, match=r"does not match DataFrame height \(3\)"):
        formulas.fit(data)


def test_formulas_with_functions_can_be_pickled(data):
    formulas = formulars.parse("y ~ powers(x)", transforms={"powers": powers})
    models = formulas.fit(data)
    refitted = pickle.loads(pickle.dumps(formulas)).fit(data)
    # Twice, since a loaded formula must still know its functions
    loaded = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(models.fitted))))
    for restored in (refitted, loaded.transform(data)):
        assert_frame_equal(restored[0].design(), models[0].design())
