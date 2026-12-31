from collections.abc import Callable, Mapping, Sequence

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
    "Term",
    "TransformCall",
    "TransformState",
    "parse",
]


def parse(
    formulas: str | Sequence[str],
    *,
    transforms: Mapping[str, Callable[..., polars.Series | polars.DataFrame]]
    | None = None,
) -> Formulas:
    """Parse formulas, which can call `transforms` by name.

    A function should only depend on its arguments. If it reads a global variable that
    changes later, predictions change too. Pass the value in the formula instead:
    `f(x, scale=2)`. Rows with equal arguments must get equal values.
    """
    if isinstance(formulas, str):
        formulas = [formulas]
    return Formulas(formulas, dict(transforms or {}))
