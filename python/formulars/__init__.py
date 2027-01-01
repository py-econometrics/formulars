import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Concatenate, TypeAlias

import polars

from ._formulars import (
    BuiltFixedEffect,
    BuiltFormula,
    BuiltFormulas,
    Factor,
    FactorContribution,
    FittedFixedEffect,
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
    parse_term,
)

__all__ = [
    "BuiltFixedEffect",
    "BuiltFormula",
    "BuiltFormulas",
    "Factor",
    "FactorContribution",
    "FittedFixedEffect",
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
    "parse_term",
]


TransformOutput: TypeAlias = polars.Series | polars.DataFrame
StatelessTransform: TypeAlias = Callable[..., TransformOutput]


@dataclass(frozen=True, slots=True, kw_only=True)
class StatefulTransform:
    fit: Callable[..., TransformState]
    transform: Callable[Concatenate[TransformState, ...], TransformOutput]

    def __post_init__(self) -> None:
        # Disallow methods because they could change hidden state in `self`
        # TODO: Is this too restrictive?
        if inspect.ismethod(self.fit) or inspect.ismethod(self.transform):
            raise TypeError(
                "`fit` and `transform` must be functions, received a method"
            )
        # Columns are all function arguments that are not keyword-only args or kwargs
        columns = [
            parameter
            for parameter in inspect.signature(self.fit).parameters.values()
            if parameter.default is parameter.empty
            and parameter.kind not in (parameter.KEYWORD_ONLY, parameter.VAR_KEYWORD)
        ]
        transform = inspect.signature(self.transform)
        if [*transform.parameters.values()][1:] != columns:
            raise TypeError(
                "`transform` must take the state and then the columns of `fit` "
                f"({', '.join(map(str, columns))}), received {transform}. Other "
                "parameters of `fit` must be keyword-only or have a default value"
            )

    def __repr__(self) -> str:
        functions = (self.fit, self.transform)
        fit, transform = (getattr(f, "__name__", repr(f)) for f in functions)
        return f"{type(self).__name__}({fit=!s}, {transform=!s})"


UserTransform: TypeAlias = StatelessTransform | StatefulTransform


def parse(
    formulas: str | Sequence[str],
    transforms: dict[str, UserTransform] | None = None,
) -> Formulas:
    if isinstance(formulas, str):
        formulas = [formulas]
    return Formulas(formulas, transforms)
