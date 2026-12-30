from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias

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
from ._transforms import StatefulTransform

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
    "Term",
    "TransformCall",
    "TransformState",
    "UserTransform",
    "parse",
]

UserTransform: TypeAlias = (
    Callable[..., polars.Series | polars.DataFrame] | StatefulTransform
)


def parse(
    formulas: str | Sequence[str],
    transforms: Mapping[str, UserTransform] | None = None,
) -> Formulas:
    if isinstance(formulas, str):
        formulas = [formulas]
    return Formulas(formulas, transforms)
