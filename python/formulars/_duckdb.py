"""Experimental bridge from fitted formulars terms to XtX's DuckDB layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._formulars import Formulas, Role, parse

if TYPE_CHECKING:
    from duckdb import DuckDBPyRelation
    from XtX import RemoteDesign


def _column(factor):
    if factor.column is not None:
        return factor.column
    call = factor.call
    if (
        call is not None
        and call.name == "C"
        and len(call.inputs) == 1
        and call.inputs[0].column is not None
        and call.parameters.keys() <= {"omit"}
    ):
        return call.inputs[0].column
    raise NotImplementedError("Use column names or C(column) in a DuckDB design.")


def duckdb_design(
    formula: str | Formulas, relation: DuckDBPyRelation, *, full_rank: bool = True
) -> RemoteDesign:
    """Return an XtX remote predictor design for one DuckDB relation.

    The optional numeric response contributes to complete-case filtering.
    Retrieve it with design.column(name). Keep the source unchanged and
    its connection open while the design is in use.
    """
    from XtX._remote import RemoteDesign
    from XtX._remote_compress import attach

    formulas, con, variables, source, where = _inputs(formula, relation)
    log = []

    levels = {}

    def load():
        return _layout(formulas, full_rank, con, variables, source, where, log, levels)

    pending = any(v.kind == "factor" for v in variables.values())
    design = RemoteDesign(con, source, con.types(), load, where, None, log, pending)
    predictors = dict.fromkeys(
        _column(factor)
        for term in formulas[0].terms(Role.Independent)
        for factor in term.factors
    )
    design._cell_layout = ([variables[name] for name in predictors], levels.update)
    attach(design, None)
    return design


def _inputs(formula, relation):
    from XtX._remote import _classify, _colkind, _quote, _Var
    from XtX._remote_source import RelationConnection, is_relation

    if not is_relation(relation):
        raise TypeError("Expected a DuckDB relation, e.g. con.table('obs').")
    formulas = parse(formula) if isinstance(formula, str) else formula
    if not isinstance(formulas, Formulas) or len(formulas) != 1:
        raise ValueError("Supply one formula.")
    spec = formulas[0]
    roles = (Role.Dependent, Role.Independent)
    if spec.fixed_effects or any(len(spec.children(r)) for r in roles):
        raise NotImplementedError("Fixed effects and nested formulas are unsupported.")
    if not spec.terms(Role.Independent):
        raise ValueError("Supply predictors or an intercept.")
    lhs = spec.terms(Role.Dependent)
    if lhs and (
        len(lhs) != 1 or len(lhs[0].factors) != 1 or not lhs[0].factors[0].column
    ):
        raise NotImplementedError("Use one numeric response column.")

    con = RelationConnection(relation)
    types = con.types()
    if len(types) != len(relation.columns):
        raise ValueError("DuckDB source column names must be unique.")
    variables = {}
    for role in roles:
        for term in spec.terms(role):
            categories = 0
            for factor in term.factors:
                name = _column(factor)
                if name not in types:
                    raise ValueError(f"Unknown DuckDB column {name!r}.")
                kind = _colkind(types[name])
                categorical = factor.call is not None or kind in ("text", "bool")
                if categorical:
                    if role == Role.Dependent or kind not in ("text", "int", "bool"):
                        raise NotImplementedError(
                            "Use text, boolean or integer predictors as factors."
                        )
                    categories += 1
                    if categories > 1:
                        raise NotImplementedError(
                            "Only one categorical variable per term is supported."
                        )
                    var = _Var(
                        "factor", name, col=name, coltype=2 if kind == "text" else 0
                    )
                else:
                    var = _classify(name, types, None, lookup=True)
                if name in variables and variables[name].kind != var.kind:
                    raise NotImplementedError(
                        "Use each column as either numeric or categorical."
                    )
                variables[name] = var

    source = f"SELECT * FROM {con.NAME}"
    # DuckDB treats NaN as equal to itself. Inequality also excludes
    # NULL in WHERE and keeps both infinities. Leave native column types
    # intact so the Parquet scan can apply the predicate directly.
    filtered = []
    for name in variables:
        col = "s." + _quote(None, [name])[0]
        kind = types[name].split("(")[0]
        if kind in ("FLOAT", "REAL", "DOUBLE"):
            filtered.append(f"{col} <> 'NaN'::{kind}")
        else:
            filtered.append(f"{col} IS NOT NULL")
    where = " AND ".join(filtered) or "TRUE"
    return formulas, con, variables, source, where


def _layout(formulas, full_rank, con, variables, source, where, log, levels):
    import numpy as np
    import polars as pl
    from XtX import _explain
    from XtX._remote import _quote
    from XtX._structure import Builder

    # Only the marginal levels matter for the supported terms. No Cartesian
    # product, observation batches or per-row factor codes cross the boundary.
    count = None
    columns = {}
    for name, var in variables.items():
        if var.kind == "numeric":
            columns[name] = [1.0]
            continue
        if name in levels:
            columns[name] = var.levels = sorted(levels[name].unique().tolist())
            var.texts = [
                str(x).lower() if isinstance(x, bool) else str(x) for x in var.levels
            ]
            continue
        if _explain.previewing.get():
            raise _explain.Pending()
        col = "s." + _quote(None, [name])[0]
        sql = (
            f"SELECT {col}, CAST({col} AS VARCHAR), count(*) FROM ({source}) s "
            f"WHERE {where} GROUP BY 1, 2 ORDER BY 1"
        )
        log.append(sql)
        rows = con.execute(sql).fetchall()
        if not rows:
            raise ValueError("No complete rows from which to learn factor levels.")
        if count is None:
            count = sum(r[2] for r in rows)
        columns[name] = var.levels = [r[0] for r in rows]
        var.texts = [r[1] for r in rows]

    n = max(map(len, columns.values()), default=1)
    data = {k: v + [v[0]] * (n - len(v)) for k, v in columns.items()}
    frame = pl.DataFrame(data or {"_": [1]})
    fitted = formulas.fit(frame, full_rank=full_rank)[0].fitted
    # The prototype determines names, omitted levels and column order.
    # SQL reads the real columns. The layout needs no local observations.
    builder = Builder(0)
    order = []
    ids = {}
    for term in fitted.terms(Role.Independent):
        labels = [c.name for c in term.columns]
        if not labels:
            continue
        parts = []
        for i, contribution in enumerate(term.columns[0].contributions):
            name = _column(contribution.factor)
            var = variables[name]
            if var.kind == "numeric":
                part = builder.numeric(name, [np.empty(0)], expr=name)
            else:
                keys = tuple(c.contributions[i].key for c in term.columns)
                selected = {key: j for j, key in enumerate(keys)}
                cmap = np.array(
                    [selected.get(k, -1) for k in var.levels], dtype=np.int32
                )
                part = builder.factor(
                    name,
                    np.empty(0, dtype=np.int32),
                    labels,
                    expr=name,
                    variant=keys,
                    levels=var.levels,
                    cmap=cmap,
                )
            if part.var not in ids:
                order.append(var)
                ids[part.var] = len(order)
            parts.append(part)
        builder.add(labels, parts)
    return builder.finish(index=None), order, ids, count
