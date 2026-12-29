from collections.abc import Sequence

from . import _formulars
from ._duckdb import duckdb_design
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
    "duckdb_design",
    "parse",
]


def parse(formulas: str | Sequence[str]) -> Formulas:
    if isinstance(formulas, str):
        return _formulars.parse(formulas)

    if isinstance(formulas, (bytes, bytearray)):
        raise TypeError("expected a formula string or an iterable of strings")

    return _formulars.parse_many(formulas)
