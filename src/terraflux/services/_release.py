# SPDX-License-Identifier: GPL-3.0-or-later
"""The carbon lost by land change released over the years, pool by pool (a bookkeeping model)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
import xarray as xr

from .._save import Saveable
from ._emissions import _label

__all__ = ["CarbonRelease", "carbon_release"]

# Verra's VMD0055 v1.1: the years over which each pool's stock change is released (None: at the change)
_VMD0055 = {"above_ground": None, "litter": None, "below_ground": 10, "dead_wood": 10, "soil": 20,
            "wood_products": 20}


@dataclass
class CarbonRelease(Saveable):
    """The emissions of land change over the years (:func:`carbon_release`).

    Attributes
    ----------
    years : pandas.DataFrame
        A row per year: ``year``, ``committed`` (lost by the changes of the
        year), ``released`` (what reaches the atmosphere in it), ``removals``,
        ``net`` (released minus removals) and ``stored`` (committed and not
        released yet), in tonnes of CO2 (or of carbon, with ``co2=False``).
    pools : pandas.DataFrame
        A row per year and pool: ``year``, ``pool``, ``committed``,
        ``released``, ``removals``, ``stored``.
    committed : xarray.DataArray
        Every cell's committed emission over the series, tonnes per hectare;
        NaN where a map has no class.
    units : str
        ``"t CO2"`` or ``"t C"``.
    """

    years: pd.DataFrame
    pools: pd.DataFrame
    committed: xr.DataArray
    units: str = "t CO2"

    def __repr__(self) -> str:
        y = self.years
        return (f"CarbonRelease({int(y['year'].iloc[0])}-{int(y['year'].iloc[-1])}, committed "
                f"{y['committed'].sum():.6g}, released {y['released'].sum():.6g} {self.units})")


def _stocks(stock) -> pd.DataFrame:
    """The stocks as a table, a row per class and a column per pool (in alphabetical order)."""
    if isinstance(stock, pd.DataFrame):
        df = stock.copy()
        key = next((c for c in df.columns if str(c).strip().lower() in ("class", "lucode", "code")), None)
        if key is not None:
            df = df.set_index(key)
    elif isinstance(stock, dict) and stock and all(isinstance(v, dict) for v in stock.values()):
        df = pd.DataFrame.from_dict(stock, orient="index")
    else:
        raise TypeError("stock is {class: {pool: tC/ha}} or a DataFrame, a row per class and a column per pool")
    df.columns = [str(c) for c in df.columns]
    df.index = [float(k) for k in df.index]
    df = df[sorted(df.columns)].astype(np.float64)
    if not len(df.columns):
        raise ValueError("stock: a pool at least")
    for c, row in df.iterrows():
        for pool, v in row.items():
            if np.isnan(v):
                raise ValueError(f"stock: the class {_label(c)} has no stock of the pool {pool!r} (0 if it holds none)")
            if v < 0 or np.isinf(v):
                raise ValueError(f"stock: the class {_label(c)} has a stock of {v} in the pool {pool!r}")
    return df


def _parts(pool: str, schedule) -> list[tuple[float, float | None, float | None]]:
    """A pool's schedule as parts (share, years, rate)."""
    if schedule == "immediate":
        return [(1.0, None, None)]
    parts = [schedule] if isinstance(schedule, dict) else schedule
    if not isinstance(parts, (list, tuple)) or not all(
            isinstance(p, dict) and set(p) <= {"share", "years", "rate"} for p in parts):
        raise ValueError(f"release: {pool}: give 'immediate', {{years}}, {{rate}} or a list of parts")
    out = []
    for p in parts:
        share, years, rate = float(p.get("share", 1.0)), p.get("years"), p.get("rate")
        if years is not None and rate is not None:
            raise ValueError(f"release: {pool}: give years or a rate, not both")
        if years is not None and not (years >= 1 and float(years).is_integer()):
            raise ValueError(f"release: {pool}: years must be a whole number, 1 or more")
        if rate is not None and not (0 <= rate < np.inf):
            raise ValueError(f"release: {pool}: the rate must be 0 (never released) or more, a year")
        if not 0 <= share <= 1:
            raise ValueError(f"release: {pool}: a share must be between 0 and 1")
        out.append((share, years, rate))
    total = sum(p[0] for p in out)
    if abs(total - 1) > 1e-9:
        raise ValueError(f"release: {pool}: the shares sum to {total:g}, not 1")
    return out


def _curve(parts, n: int) -> np.ndarray:
    """The share of a loss released 0, 1... n - 1 years after the change."""
    age = np.arange(n, dtype=np.float64)
    out = np.zeros(n)
    for share, years, rate in parts:
        if years is not None:
            out += share * np.where(age < years, 1.0 / years, 0.0)
        elif rate is not None:
            out += share * np.exp(-rate * age) * -np.expm1(-rate)
        else:
            out += share * (age == 0)
    return out


def carbon_release(maps, stock, release, *, until: int | None = None, timing: str = "even", co2: bool = True,
                   times=None, cell_area: float | None = None, nodata=None) -> CarbonRelease:
    """The emissions of land change over the years, by carbon pool (a bookkeeping model).

    What a pool loses where a class gives way to another is *committed* in the
    year of the change, and *released* by the pool's own schedule: at once
    (what is burned), in equal parts over some years, or by a constant rate of
    decay (roots, dead wood, wood products, soil). The year of a change is the
    first of its release. What a pool gains is a removal in the year of the
    change; for the growth of a secondary forest with its age, see
    :func:`emissions`, which in turn emits every loss at once.

    Parameters
    ----------
    maps
        The land use maps: a 3-D ``xarray.DataArray`` with a band per date (as
        ``tf.load_raster`` reads a multi-band file) or a list of 2-D maps on one
        grid.
    stock
        The stock of each class in each pool, tC/ha: ``{class: {pool: stock}}``,
        or a DataFrame with a ``class`` (or ``lucode``) column and a column per
        pool. Every class has every pool (0 where it holds none).
    release
        How each pool's loss is released, ``{pool: schedule}``: ``"immediate"``;
        ``{"years": n}``, equal parts over ``n`` years; ``{"rate": r}``, a decay
        of ``r`` a year (``exp(-r t)`` left after ``t`` years; 0: never
        released); or a list of these with a ``share`` each, that sum to 1
        (the part of the felled wood that is burned, left to rot, sawn...). Or
        ``"vmd0055"``, the schedule of Verra's VMD0055 v1.1 (avoided unplanned
        deforestation): the pools ``above_ground`` and ``litter`` at the
        change, ``below_ground`` and ``dead_wood`` 1/10 a year, ``soil`` and
        ``wood_products`` 1/20 a year.
    until
        The last year of the tables (default: the last map's), to follow what
        the changes left behind.
    timing
        The year of the changes between two maps: ``"even"`` (default), the
        same area every year of the period, or ``"end"``, all in the later
        map's year (as :func:`emissions`).
    co2
        Tonnes of CO2 (carbon times 44/12; default), else of carbon.
    times
        The years of the maps, whole numbers (default: the band names when they
        are numbers, else 0, 1, 2...).
    cell_area
        A cell's area in m² (default: the product of the resolutions).
    nodata
        Value marking missing cells (default: the rasters' no-data value).

    Returns
    -------
    CarbonRelease

    Notes
    -----
    VMD0055 sums the changes "from time t - 10 up to t", eleven terms if both
    ends are taken; here a release over 10 years has 10 parts, and the whole
    loss is released, no more.

    References
    ----------
    Houghton, R. A., Hobbie, J. E., Melillo, J. M., Moore, B., Peterson, B. J.,
    Shaver, G. R., & Woodwell, G. M. (1983). Changes in the carbon content of
    terrestrial biota and soils between 1860 and 1980: a net release of CO2 to
    the atmosphere. Ecological Monographs, 53(3), 235-262.

    Verra (2024). VMD0055 Estimation of emission reductions from avoiding
    unplanned deforestation, v1.1.

    Examples
    --------
    >>> import numpy as np
    >>> import terraflux as tf
    >>> y2000, y2001 = np.array([[1, 1]]), np.array([[2, 1]])       # 1 forest, 2 pasture
    >>> stock = {1: {"wood": 100, "roots": 20}, 2: {"wood": 10, "roots": 0}}
    >>> r = tf.services.carbon_release([y2000, y2001], stock, {"wood": "immediate", "roots": {"years": 4}},
    ...                                times=[2000, 2001], until=2005, co2=False, cell_area=10000)
    >>> r.years
       year  committed  released  removals   net  stored
    0  2001      110.0      95.0       0.0  95.0    15.0
    1  2002        0.0       5.0       0.0   5.0    10.0
    2  2003        0.0       5.0       0.0   5.0     5.0
    3  2004        0.0       5.0       0.0   5.0     0.0
    4  2005        0.0       0.0       0.0   0.0     0.0
    """
    from ..simulate._maps import cell_area_of, read_series

    if timing not in ("even", "end"):
        raise ValueError(f"timing must be 'even' or 'end', not {timing!r}")
    table = _stocks(stock)
    pools = list(table.columns)
    if isinstance(release, str) and release == "vmd0055":
        for p in pools:
            if p not in _VMD0055:
                raise ValueError(f"release: VMD0055 has the pools {', '.join(_VMD0055)}, not {p!r}")
        parts = [[(1.0, _VMD0055[p], None)] for p in pools]
    elif isinstance(release, dict):
        for p in release:
            if p not in pools:
                raise ValueError(f"release: no class has a stock of the pool {p!r}")
        for p in pools:
            if p not in release:
                raise ValueError(f"release: the pool {p!r} has no schedule")
        parts = [_parts(p, release[p]) for p in pools]
    else:
        raise ValueError("release: a schedule per pool, or 'vmd0055'")

    ms, ts = read_series(maps, times, nodata)
    if not all(float(t).is_integer() for t in ts) or any(b <= a for a, b in pairwise(ts)):
        raise ValueError("the dates of the maps must be whole years, each later than the one before")
    yrs = [int(t) for t in ts]
    first, last = yrs[0] + 1, yrs[-1]
    until = last if until is None else int(until)
    if until < last:
        raise ValueError(f"until: a year from {last}, the last map's, on")
    ny = until - first + 1
    factor = 44.0 / 12.0 if co2 else 1.0
    ha = cell_area_of(ms[0], cell_area) / 10000.0
    vals = [m.as_float() for m in ms]
    lost, gained = np.zeros((len(pools), ny)), np.zeros((len(pools), ny))
    total = np.where(np.isnan(vals[0]), np.nan, 0.0)
    for t in range(1, len(vals)):
        a, b = vals[t - 1], vals[t]
        ok = ~(np.isnan(a) | np.isnan(b))
        total[~ok] = np.nan
        changed = ok & (a != b)
        pairs, where, cells = np.unique(np.stack([a[changed], b[changed]]), axis=1, return_inverse=True,
                                        return_counts=True)
        for c in np.unique(pairs):
            if c not in table.index:
                raise ValueError(f"the class {_label(c)} has no stocks")
        if not pairs.size:
            continue
        diff = (table.loc[pairs[0]].to_numpy() - table.loc[pairs[1]].to_numpy()) * factor    # pairs x pools
        span = slice(yrs[t - 1] + 1 - first, yrs[t] + 1 - first) if timing == "even" else slice(yrs[t] - first,
                                                                                               yrs[t] + 1 - first)
        n = span.stop - span.start
        lost[:, span] += (cells @ np.maximum(diff, 0) * ha / n)[:, None]
        gained[:, span] += (cells @ np.maximum(-diff, 0) * ha / n)[:, None]
        total[changed] += np.maximum(diff, 0).sum(axis=1)[np.asarray(where).ravel()]

    released = np.array([np.convolve(lost[p], _curve(parts[p], ny))[:ny] for p in range(len(pools))])
    stored = np.cumsum(lost - released, axis=1)
    stored[np.abs(stored) < 1e-12 * lost.sum(axis=1, keepdims=True)] = 0.0    # rounding left by the last release
    year = np.arange(first, until + 1)
    years = pd.DataFrame({"year": year, "committed": lost.sum(axis=0), "released": released.sum(axis=0),
                          "removals": gained.sum(axis=0), "net": released.sum(axis=0) - gained.sum(axis=0),
                          "stored": stored.sum(axis=0)})
    by_pool = pd.DataFrame({"year": np.repeat(year, len(pools)), "pool": pools * ny, "committed": lost.T.ravel(),
                            "released": released.T.ravel(), "removals": gained.T.ravel(),
                            "stored": stored.T.ravel()})
    tpl = ms[0].template
    if tpl is not None:
        out = tpl.copy(data=total).rename("committed")
        out.attrs = {}
        try:
            out = out.rio.write_nodata(np.nan)
        except Exception:  # noqa: BLE001, S110  (no rioxarray georeference)
            pass
    else:
        out = xr.DataArray(total, dims=("y", "x"), name="committed")
    return CarbonRelease(years, by_pool, out, "t CO2" if co2 else "t C")
