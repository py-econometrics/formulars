"""DuckDB execution of products with formulars' own term encoding."""

import pytest

import formulars as f

duckdb = pytest.importorskip("duckdb")
np = pytest.importorskip("numpy")
xtx = pytest.importorskip("XtX")


@pytest.fixture
def obs():
    with duckdb.connect() as con:
        yield con.sql("""
            SELECT i::DOUBLE x, i % 3 g, i % 2 = 0 b,
                   CASE WHEN i % 2 = 0 THEN 'red' ELSE 'blue' END h,
                   3 * i + i % 7 y
            FROM range(1, 42) t(i)
        """)


@pytest.mark.parametrize("full_rank", [True, False])
@pytest.mark.parametrize(
    "formula",
    [
        "1",
        "x",
        "0 + h",
        "x*b",
        "x*h",
        "x*C(g)",
        "C(g, omit=1)*x",
        "x:g",
        "y ~ x * C(g) + h",
    ],
)
def test_remote_products(obs, formula, full_rank):
    import polars as pl

    parsed = f.parse(formula)
    design = f.duckdb_design(parsed, obs, full_rank=full_rank)
    assert isinstance(design, xtx.RemoteDesign)
    assert not design._log
    frame = pl.DataFrame(obs.fetchall(), schema=obs.columns, orient="row")
    model = parsed.fit(frame, full_rank=full_rank)[0].select(f.Role.Independent)
    local = model.design()
    assert design.columns == local.columns
    x = local.to_numpy().astype(float)
    y = design.column("y")
    start = len(design._log)
    with xtx.design_fuse() as out:
        out.output(A=design.crossprod(), b=design.T @ y)
    assert len(design._log) == start + 1
    np.testing.assert_allclose(out["A"], x.T @ x)
    np.testing.assert_allclose(out["b"], x.T @ frame["y"].to_numpy())


def test_complete_rows(obs):
    rel = obs.query(
        "d",
        """
        SELECT CASE WHEN g=2 THEN NULL ELSE y END y,
               CASE WHEN x=1 THEN NULL ELSE x END x, g FROM d
    """,
    )
    design = f.duckdb_design("y ~ x * C(g)", rel)
    assert design.shape == (26, 4)
    assert design.crossprod()[0, 0] == 26
    assert all("`2`" not in name for name in design.columns)


def test_large_relation():
    with duckdb.connect(config={"memory_limit": "64MB", "threads": 1}) as con:
        obs = con.sql("""
            WITH d AS (
                SELECT i % 2 g, (i // 2 % 100)::DOUBLE x FROM range(1000000) t(i)
            )
            SELECT *, 2 + 3*x + 5*g + 4*x*g AS y FROM d
        """)
        design = f.duckdb_design("y ~ x * C(g)", obs)
        y = design.column("y")
        with xtx.design_fuse() as out:
            out.output(A=design.crossprod(), b=design.T @ y)
        np.testing.assert_allclose(np.linalg.solve(out["A"], out["b"]), [2, 3, 5, 4])
        assert len(design._log) == 2


@pytest.mark.parametrize("formula", ["center(x)", "C(g)*h", "y ~ x | g", "C(x)"])
def test_unsupported(obs, formula):
    with pytest.raises(NotImplementedError):
        f.duckdb_design(formula, obs)


@pytest.mark.parametrize(
    "formula",
    ["y ~ 1", "y ~ b", "y ~ g", "y ~ C(g) + h", "y ~ g*h", "y ~ 0 + C(g, omit=1)"],
)
def test_compressed_products(obs, formula, monkeypatch):
    import polars as pl
    from XtX._remote_source import RelationConnection

    queries = []
    execute = RelationConnection.execute

    def record(self, sql):
        queries.append(sql)
        return execute(self, sql)

    monkeypatch.setattr(RelationConnection, "execute", record)
    design = f.duckdb_design(f.parse(formula), obs)
    response = design.column("y")
    with xtx.design_fuse(compress=True) as out:
        A = design.crossprod()
        b = design.T @ response
        L = np.linalg.cholesky(A)
        beta = np.linalg.solve(L.T, np.linalg.solve(L, b))
        e = response - design @ beta
        out.output(
            A=A, b=b, yy=(response**2).sum(), meat=design.crossprod(weights=e**2)
        )
    assert len(queries) == 1 and "GROUP BY" in queries[0]
    frame = pl.DataFrame(obs.fetchall(), schema=obs.columns, orient="row")
    expected = f.parse(formula).fit(frame)[0].select(f.Role.Independent).design()
    assert design.columns == expected.columns
    x = expected.to_numpy().astype(float)
    y = frame["y"].to_numpy()
    np.testing.assert_allclose(out["A"], x.T @ x)
    np.testing.assert_allclose(out["b"], x.T @ y)
    np.testing.assert_allclose(out["yy"], y @ y)
    beta = np.linalg.solve(out["A"], out["b"])
    np.testing.assert_allclose(out["meat"], x.T @ ((y - x @ beta)[:, None] ** 2 * x))


@pytest.mark.parametrize("dtype", ["FLOAT", "DOUBLE"])
def test_filter_nan_and_null(obs, dtype):
    rel = obs.query(
        "d",
        f"""
        SELECT x::{dtype} AS x, y::{dtype} AS y FROM (VALUES
            (1, 2), (1, 3), (2, 7), (NULL, 4), (3, NULL),
            ('NaN'::DOUBLE, 5), (4, 'NaN'::DOUBLE)
        ) t(x,y)
        """,
    )
    D = f.duckdb_design("y ~ x", rel)
    with xtx.design_fuse(compress=True) as out:
        out.output(A=D.crossprod(), b=D.T @ D.column("y"))
    np.testing.assert_allclose(out["A"], [[3, 4], [4, 6]])
    np.testing.assert_allclose(out["b"], [12, 19])
    assert D.n == 3
    inf = obs.query("d", f"SELECT unnest(['Inf'::{dtype}, '-Inf'::{dtype}]) AS x")
    assert f.duckdb_design("x", inf).n == 2
