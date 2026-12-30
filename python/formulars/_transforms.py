"""Calls stateful transforms for the Rust extension."""

import copy
import inspect
from collections.abc import Mapping
from datetime import date, datetime
from typing import Any, Protocol, TypeAlias, runtime_checkable

import polars

from ._formulars import TransformState

Scalar: TypeAlias = bool | int | float | str | date | datetime | None


@runtime_checkable
class StatefulTransform(Protocol):
    """A transform that learns a state from the data it is fitted with"""

    def fit(
        self, *args: Any, **kwargs: Any
    ) -> Mapping[str, Scalar | polars.DataFrame]: ...
    def transform(
        self, state: TransformState, /, *args: Any, **kwargs: Any
    ) -> polars.Series | polars.DataFrame: ...


def validate(transform):
    if isinstance(transform, type):
        raise TypeError(f"expected an object, received the class {transform.__name__}")
    if not isinstance(transform, StatefulTransform):
        raise TypeError(
            f"{type(transform).__name__} needs the methods `fit` and `transform`"
        )
    # A copy, so that changing the object later doesn't change a formula
    return copy.deepcopy(transform)


def fit(transform, arguments, keywords):
    method = _method(transform, "fit", arguments, keywords)
    # Reject the arguments before `fit` runs, which can be slow
    _method(transform, "transform", (None, *arguments), keywords)
    state = method(*arguments, **keywords)
    if not isinstance(state, Mapping):
        raise TypeError(
            f"`fit` must return the state as a dictionary, received {type(state).__name__}"
        )
    return {name: _plain(name, value) for name, value in state.items()}


def transform(transform, state, arguments, keywords):
    arguments = (state, *arguments)
    return _method(transform, "transform", arguments, keywords)(*arguments, **keywords)


def _method(transform, name, arguments, keywords):
    # A fresh copy, so that nothing stored on `self` is carried from one call to another
    method = getattr(copy.deepcopy(transform), name)
    try:
        inspect.signature(method).bind(*arguments, **keywords)
    except TypeError as error:
        raise TypeError(
            f"`{name}` doesn't accept the arguments of the call: {error}"
        ) from None
    return method


def _plain(name, value):
    frame = (
        value
        if isinstance(value, polars.DataFrame)
        else polars.DataFrame({"": [value]})
    )
    for dtype in frame.dtypes:
        if not (
            dtype.is_numeric()
            or dtype.is_temporal()
            or dtype in (polars.Boolean, polars.String, polars.Null)
        ):
            raise TypeError(
                f"state `{name}` must be a number, text, date or DataFrame of these, "
                f"received {type(value).__name__}"
            )
    return value if isinstance(value, polars.DataFrame) else frame.to_series()
