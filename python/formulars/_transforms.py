"""Connects user-defined transforms to the Rust extension."""

from typing import TYPE_CHECKING, TypeAlias

import polars as pl

if TYPE_CHECKING:
    import numpy as np

Output: TypeAlias = "pl.Series | pl.DataFrame | np.ndarray"


def to_polars(output):
    if isinstance(output, (pl.Series, pl.DataFrame)):
        return output
    if getattr(output, "ndim", 1) == 2:
        names = [str(position) for position in range(output.shape[1])]
        return pl.DataFrame(output, schema=names, orient="row")
    return pl.DataFrame({"": output}).to_series()
