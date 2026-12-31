from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import ismethod
from typing import Concatenate, TypeAlias

import polars

from ._formulars import (
    BuiltFixedEffect,
    BuiltFormula,
    BuiltFormulas,
    Factor,
    FactorContribution,
    FittedFormula,
    FittedFormulas,
    FittedTerm,
    FixedEffect,
    Formula,
    FormulaColumn,
    Formulas,
    Role,
    Term,
    TransformCall,
    TransformState,
)

__all__ = [
    "BuiltFixedEffect",
    "BuiltFormula",
    "BuiltFormulas",
    "Factor",
    "FactorContribution",
    "FittedFormula",
    "FittedFormulas",
    "FittedTerm",
    "FixedEffect",
    "Formula",
    "FormulaColumn",
    "Formulas",
    "Role",
    "StatefulTransform",
    "StatelessTransform",
    "Term",
    "TransformCall",
    "TransformOutput",
    "TransformState",
    "UserTransform",
    "parse",
]


TransformOutput: TypeAlias = polars.Series | polars.DataFrame
StatelessTransform: TypeAlias = Callable[..., TransformOutput]


@dataclass(frozen=True, slots=True, kw_only=True)
class StatefulTransform:
    fit: Callable[..., TransformState]
    transform: Callable[Concatenate[TransformState, ...], TransformOutput]

    def __post_init__(self) -> None:
        # A method could keep values on its object instead of in the state
        if ismethod(self.fit) or ismethod(self.transform):
            raise TypeError(
                "`fit` and `transform` must be functions, received a method"
            )


UserTransform: TypeAlias = StatelessTransform | StatefulTransform


def parse(
    formulas: str | Sequence[str],
    transforms: dict[str, UserTransform] | None = None,
) -> Formulas:
    if isinstance(formulas, str):
        formulas = [formulas]
    return Formulas(formulas, transforms)
