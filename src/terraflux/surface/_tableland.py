# SPDX-License-Identifier: GPL-3.0-or-later
"""The edges of tablelands as permanent protection areas (APP das bordas de tabuleiros e chapadas, Lei 12.651/2012,
art. 4, VIII), with CONAMA 303/2002's definitions of a tableland and of its escarpment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from .._save import Saveable
from .._threads import threaded
from ._grid import read_surface
from ._hilltop import _metres

__all__ = ["Tableland", "tableland"]


@dataclass
class Tableland(Saveable):
    """The tablelands of a DEM and the strips along their edges (:func:`tableland`).

    Attributes
    ----------
    app : xarray.DataArray
        1 in the strip along the edges (the APP), 0 elsewhere on the DEM, NaN
        where it has no value.
    tableland : xarray.DataArray
        The tableland (``table`` row, 1..) of each cell of a flat area large
        enough that ends in an escarpment, 0 elsewhere.
    table : pandas.DataFrame
        A row per tableland: ``tableland``, ``area_ha``, ``mean_slope``
        (percent), ``elevation`` (mean) and ``edge_cells`` (its cells at the
        top of an escarpment).
    """

    app: xr.DataArray
    tableland: xr.DataArray
    table: pd.DataFrame


@threaded
def tableland(dem, *, width: float = 100.0, flat: float = 10.0, min_area: float = 10.0, scarp: float = 45.0,
              gap: float | None = None, extent=None, crs=None, band=None, nodata=None) -> Tableland:
    """The edges of tablelands and chapadas, up to the break line of the relief (Lei 12.651/2012, art. 4, VIII).

    The law protects a strip of 100 m or more, in horizontal projection, from
    the break line of the relief, and does not say what a tableland is; the
    definitions are CONAMA 303/2002's. A tableland is flat land (slope below
    10 %) of more than 10 ha that ends abruptly in an escarpment, a ramp of
    45° or more; the strip runs from the top of the escarpment towards its
    reverse, at the tableland's level: neither the ramp nor its foot.

    A coarse DEM smooths the escarpments: on cells of 30 m a cliff of 20 m has
    a slope of about 34° or less. Lower ``scarp`` then, and check the result
    against images or a survey (the break line is found to within the
    ``gap``, a cell or two): this is a map to start from, not a legal
    boundary.

    Parameters
    ----------
    dem
        The elevation, metres.
    width
        The strip's width, metres (the law's least: 100).
    flat
        The slope under which a cell is flat, percent.
    min_area
        The least area of a tableland, hectares.
    scarp
        The least slope of an escarpment, degrees.
    gap
        The widest passage between the flat land and the escarpment, metres,
        where the DEM rounds the break (default: 2 cells).
    extent, crs, band, nodata
        As :func:`terrain`.

    Returns
    -------
    Tableland

    Examples
    --------
    >>> import numpy as np, terraflux as tf
    >>> z = np.full((20, 40), 700.0); z[:, 20:] = 600.0             # a tableland, a cliff and a plain, cells of 25 m
    >>> r = tf.surface.tableland(z, extent=(0, 1000, 0, 500))
    >>> r.app.values[10].nonzero()[0].tolist()                       # 100 m from the top of the cliff
    [16, 17, 18, 19]
    >>> r.table[["tableland", "area_ha", "edge_cells"]].to_numpy().tolist()
    [[1.0, 20.25, 18.0]]
    """
    from scipy import ndimage

    from ._terrain import terrain

    if not width > 0 or not flat > 0 or min_area < 0 or not 0 < scarp < 90:
        raise ValueError("width and flat are above 0, min_area 0 or more, scarp between 0 and 90 degrees")
    s = read_surface(dem, extent=extent, crs=crs, band=band, nodata=nodata)
    z = np.asarray(s.values, dtype=np.float64)
    deg = np.asarray(terrain(dem, "slope", extent=extent, crs=crs, band=band, nodata=nodata), dtype=np.float64)
    dx, dy = _metres(s)
    ha = dx * dy / 10_000.0
    reach = 2.0 * max(dx, dy) if gap is None else float(gap)
    valid = ~np.isnan(z)
    with np.errstate(invalid="ignore"):
        steep = valid & (deg >= scarp)
        level = valid & (np.tan(np.radians(deg)) * 100.0 < flat)
    eight = np.ones((3, 3), bool)
    label, n = ndimage.label(level, structure=eight)
    area = np.bincount(label.ravel(), minlength=n + 1) * ha
    area[0] = 0.0
    high = (area > min_area)[label]
    # the top of the escarpments: steep cells within the gap of flat land and below it (by more than a flat slope
    # explains), and that land's cells; a steep cell not below it is still the tableland, its slope the cliff's beside it
    ny, nx = z.shape
    top, edge, beside = (np.zeros(z.shape, bool) for _ in range(3))
    for i in range(-int(reach / dy), int(reach / dy) + 1):
        for j in range(-int(reach / dx), int(reach / dx) + 1):
            far = math.hypot(i * dy, j * dx)
            if far == 0 or far > reach * (1 + 1e-9) or abs(i) >= ny or abs(j) >= nx:
                continue
            a = (slice(max(0, -i), ny - max(0, i)), slice(max(0, -j), nx - max(0, j)))    # the steep cells
            b = (slice(max(0, i), ny - max(0, -i)), slice(max(0, j), nx - max(0, -j)))    # those at (i, j) of them
            by = steep[a] & high[b]
            met = by & (z[b] - z[a] > far * flat / 100.0)
            beside[a] |= by
            top[a] |= met
            edge[b] |= met
    app = np.zeros(z.shape, bool)
    if top.any():
        # the strip: near the escarpment's top, at the tableland's level (no lower than a flat slope from the nearest
        # cell of its edge explains: not the ramp nor its foot) and joined to that edge
        d = ndimage.distance_transform_edt(~top, sampling=(dy, dx))
        away, (ri, ci) = ndimage.distance_transform_edt(~edge, sampling=(dy, dx), return_indices=True)
        near = valid & (~steep | (beside & ~top)) & (d - min(dx, dy) / 2.0 <= width * (1 + 1e-9))
        with np.errstate(invalid="ignore"):
            near &= z[ri, ci] - z <= away * flat / 100.0 + 1e-9
        strip, _ = ndimage.label(near, structure=eight)
        kept = np.unique(strip[edge & near])
        app = np.isin(strip, kept[kept > 0])
    ids = np.unique(label[edge])
    new = np.zeros(n + 1, dtype=np.int64)
    new[ids] = np.arange(1, len(ids) + 1)
    land = new[label]
    k = len(ids) + 1
    cells = np.bincount(land.ravel(), minlength=k)[1:].astype(np.float64)
    on = land > 0
    percent = np.bincount(land[on], weights=np.tan(np.radians(deg[on])) * 100.0, minlength=k)[1:]
    height = np.bincount(land[on], weights=z[on], minlength=k)[1:]
    table = pd.DataFrame({"tableland": np.arange(1, k), "area_ha": cells * ha, "mean_slope": percent / cells,
                          "elevation": height / cells,
                          "edge_cells": np.bincount(land[edge], minlength=k)[1:].astype(np.int64)})
    return Tableland(s.raster(np.where(valid, app, np.nan).astype(np.float64), "app"),
                     s.raster(np.where(valid, land, np.nan).astype(np.float64), "tableland"), table)
