"""Compare formulars and formulaic on deterministic Polars data."""

import argparse
from collections.abc import Callable
from statistics import median
from time import perf_counter

import numpy as np
import polars as pl
from formulaic import Formula

import formulars

# The fixed-effect cases use formulars syntax.
FORMULAS = (
    "y ~ a*b",
    "y ~ g1",
    "y ~ g1*g2",
    "y ~ a*g1 + g2*g3",
    "y ~ a*b*g1*g2*g3",
)


def sample_data(rows: int) -> pl.DataFrame:
    row = pl.col("row")
    exception = row % 40

    def numeric(value: pl.Expr) -> pl.Expr:
        return (
            pl.when(exception == 9)
            .then(None)
            .when(exception == 19)
            .then(float("nan"))
            .when(exception == 29)
            .then(float("inf"))
            .when(exception == 39)
            .then(float("-inf"))
            .otherwise(value.cast(pl.Float64))
        )

    return pl.DataFrame({"row": pl.int_range(rows, eager=True)}).select(
        numeric(row).alias("y"),
        numeric(1 + row % 100).alias("a"),
        numeric(1 + row % 73).alias("b"),
        pl.when(row % 10 == 9)
        .then(None)
        .when(row % 2 == 0)
        .then(pl.lit("first"))
        .otherwise(pl.lit("second"))
        .alias("g1"),
        pl.lit(pl.Series(["low", "middle", "high"])).gather(row % 3).alias("g2"),
        pl.lit(pl.Series(["one", "two", "three", "four", "five", "six"]))
        .gather((row // 6) % 6)
        .alias("g3"),
        pl.format("firm_{}", row % 10_000).alias("firm"),
        (2000 + (row // 10_000) % 20).cast(pl.Int32).alias("year"),
    )


def median_ms(materialize: Callable[[], object], samples: int) -> float:
    timings = []
    for _ in range(samples):
        start = perf_counter()
        matrix = materialize()
        timings.append((perf_counter() - start) * 1_000)
        del matrix
    return median(timings)


def materialize_formulaic(parsed: Formula, data: pl.DataFrame):
    # Keep exceptional rows in the workload.
    return parsed.get_model_matrix(data, output="narwhals", na_action="ignore")


def benchmark(source: str, data: pl.DataFrame, samples: int) -> None:
    parsed = formulars.parse(source)
    parsed_formulaic = Formula.from_spec(source)

    def materialize_formula():
        return parsed.fit(data)[0].select(formulars.Role.Independent).design()

    def materialize_with_formulaic():
        return materialize_formulaic(parsed_formulaic, data).rhs

    # Warm each implementation and release its output before constructing the next matrix.
    shape = materialize_formula().shape
    formulaic_shape = materialize_with_formulaic().shape
    if shape[0] != data.height or formulaic_shape[0] != data.height:
        raise ValueError(
            f"{source!r} with {data.height} input rows produced "
            f"formulars shape {shape} and formulaic shape {formulaic_shape}"
        )

    formula_ms = median_ms(materialize_formula, samples)
    formulaic_ms = median_ms(materialize_with_formulaic, samples)
    print(
        f"{source:<35} {formula_ms:>15.3f} {formulaic_ms:>15.3f} {formulaic_ms / formula_ms:>9.2f}x",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3_000_000)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if args.rows < 4:
        parser.error("--rows must be at least 4 for the degree-3 polynomial")
    if args.samples < 1:
        parser.error("--samples must be positive")

    polars_data = sample_data(args.rows)
    print(
        f"{args.rows:,} rows, {args.samples} samples per case, "
        f"{pl.thread_pool_size()} Polars thread(s)"
    )
    print(
        f"{'Formula':<35} {'formulars (ms)':>15} {'formulaic (ms)':>15} {'Ratio':>10}"
    )
    with np.errstate(invalid="ignore"):
        for source in FORMULAS:
            benchmark(source, polars_data, args.samples)


if __name__ == "__main__":
    main()
