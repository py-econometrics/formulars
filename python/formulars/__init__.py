from collections.abc import Callable, Mapping, Sequence

from . import _formulars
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
from ._transforms import Output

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
    transforms: Mapping[str, Callable[..., Output]] | None = None,
) -> Formulas:
    """Parse formulas, which can call `transforms` by name.

    A function should only depend on its arguments. If it reads a global variable that
    changes later, predictions change too. Pass the value in the formula instead:
    `f(x, scale=2)`. Rows with equal arguments must get equal values.
    """
    if isinstance(formulas, str):
        formulas = [formulas]

    if isinstance(formulas, (bytes, bytearray)):
        raise TypeError("expected a formula string or an iterable of strings")

    return _formulars.parse_many(formulas, dict(transforms or {}))
