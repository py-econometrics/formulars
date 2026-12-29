# formulars

This library is an implementation of Wilkinson formulas in Rust with a Python API.
It transforms input data according to formula strings representing regression models.
It is designed as the formula-backend for [`PyFixest`](https://github.com/py-econometrics/pyfixest) but intended to be generic.

## Installation

```bash
pip install formulars
```

## Quickstart

```python
import polars

import formulars

data = polars.DataFrame(
    {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "x": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "category": ["a", "b", "a", "c", "a", "b"],
    }
)

# Parse formula string and fit it on the input data
model, = formulars.parse("y ~ x + C(category, omit='a')").fit(data)

# The "design matrix" represented by the formula string
model.design()
# Select a part of a design matrix by its role
model.select(formulars.Role.Independent).design()
# Select the data associated with a formula term 
model.select_terms("C(category, omit='a')", role=formulars.Role.Independent).design()
```

## Overview

The library is inspired by the Python tradition of Wilkinson formulas and users of [`patsy`](https://github.com/pydata/patsy) and [`formulaic`](https://github.com/matthewwardrop/formulaic) should find the formula syntax familiar.

> [!NOTE]
> While the formula syntax is relatively standard, `formulars` does not aim to be faithful to any existing API.

### Key features

- Stateful transforms for consistent design matrix construction across fitting and prediction, for example `poly`, `center`, or categorical encodings `C`
- Structural full-rankness guarantees, for example `y ~ 1 + C(category)`
- `formulaic`'s multistage syntax, for example `y ~ x1 + [x2 ~ z]`
- Several features inspired by the formidable R library [`fixest`](https://github.com/lrberge/fixest)
    - [Fixed effect encoding](https://lrberge.github.io/fixest/articles/fixest_walkthrough.html), for example `y ~ x | category`
    - [Multiple estimation](https://lrberge.github.io/fixest/articles/multiple_estimations.html), for example `y ~ sw(x, category)`
    - [Categorical interactions](https://lrberge.github.io/fixest/reference/i.html), for example `y ~ i(category, x, ref='a')`

### Optional XtX backend

With [XtX](https://github.com/vincentarelbundock/XtX) installed, use
`backend="xtx"` to compute products directly from factor codes and numeric
columns. The default `design()` still returns a Polars DataFrame.

```python
predictors = model.select(formulars.Role.Independent)
X = predictors.design(backend="xtx")
gram = X.crossprod()
X_new = predictors.transform(data.head(2)).design(backend="xtx")
```

The returned `XtX.Design` contains the selected columns in formulars order
on rows where `model.is_valid()` is true. Its `index` gives their zero-based
positions. Apply the same mask to outcomes and weights. Select predictors
before conversion to exclude responses and fixed-effect codes. Use formulars
for transformations on new data, since the design has no Formulaic model spec.

The adapter requires a build of XtX exposing `XtX.from_blocks`. XtX is imported only when requested.

### Experimental DuckDB adapter

With DuckDB and the development version of XtX installed, use a DuckDB
relation directly. The numeric response in the formula participates in
complete-case filtering. The returned design contains only the predictors.

```python
import duckdb
import formulars
import numpy as np
import XtX

with duckdb.connect(config={"memory_limit": "64MB", "threads": 1}) as con:
    obs = con.sql("""
        WITH d AS (
            SELECT i % 2 AS g, (i // 2 % 100)::DOUBLE AS x
            FROM range(1000000) t(i)
        )
        SELECT *, 2 + 3*x + 5*g + 4*x*g AS y FROM d
    """)
    X = formulars.duckdb_design("y ~ x * C(g)", obs)
    y = X.column("y")
    with XtX.design_fuse() as out:
        out.output(A=X.crossprod(), b=X.T @ y)
    print(np.linalg.solve(out["A"], out["b"]))  # [2. 3. 5. 4.]
```

The first use of the layout fetches distinct levels and counts for each
factor on complete rows. Formulars fits a small prototype to determine
column names, order and omitted levels. XtX computes the products in SQL.
Memory in Python depends on factor cardinality and the size of the result.
Keep the relation unchanged and its connection open during evaluation.

This prototype uses internal XtX interfaces. It supports one formula,
numeric columns, text and boolean factors, `C()` on integer or text
columns, and interactions with at most one factor per term. Precompute
other transformations in a DuckDB view. Fixed effects and nested formulas
are unsupported. There is no automatic fallback to fetching batches.

#### Compressing repeated predictors

For repeated predictor tuples, ask XtX to compress the whole block. DuckDB
returns one row per tuple. Formulars learns factor levels from those keys.
Keep the connection open through the end of the block.

```python
import duckdb
import formulars
import numpy as np
from scipy.linalg import cho_solve
import XtX

with duckdb.connect(config={"memory_limit": "256MB", "threads": 4}) as con:
    trips = con.read_parquet("nyc-taxi/**/*.parquet", hive_partitioning=True)
    X = formulars.duckdb_design(
        "tip_amount ~ fare_amount + passenger_count + C(month) + vendor_name",
        trips,
    )
    y = X.column("tip_amount")
    with XtX.design_fuse(compress=True) as out:
        A = X.crossprod()
        b = X.T @ y
        L = np.linalg.cholesky(A)
        beta = np.linalg.solve(L.T, np.linalg.solve(L, b))
        e = y - X @ beta
        out.output(L=L, beta=beta, meat=X.crossprod(weights=e**2))
    N = X.n

bread = cho_solve((out["L"], True), np.eye(X.p))
se = np.sqrt(np.diag(bread @ out["meat"] @ bread.T) * N / (N - X.p))
```

This full-rank OLS example reuses the Cholesky factor for the coefficients
and HC1 standard errors. The compressed design
must fit in memory. Raw moments can lose precision for large offsets or
nearly perfect fits. Omit compression in those cases.
