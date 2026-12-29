# SPDX-License-Identifier: GPL-3.0-or-later
"""tf.services.carbon_release: the emissions of land change over the years, against sums done by hand."""

import numpy as np
import pandas as pd
import pytest

import terraflux as tf

A = np.array([[1.0, 1.0], [2.0, 3.0]])
B = np.array([[1.0, 2.0], [3.0, 3.0]])
C = np.array([[1.0, 2.0], [1.0, 3.0]])
STOCK = {1: {"above_ground": 100, "below_ground": 20, "soil": 50},
         2: {"above_ground": 10, "below_ground": 0, "soil": 40},
         3: {"above_ground": 40, "below_ground": 8, "soil": 50}}


def run(release="vmd0055", **kw):
    kw = {"times": [2000, 2010, 2020], "co2": False, "cell_area": 10000, **kw}
    return tf.services.carbon_release([A, B, C], STOCK, release, **kw)


def test_vmd0055_by_hand():
    r = run(until=2040)
    y = r.years.set_index("year")
    assert list(y.index) == list(range(2001, 2041))
    # 2000-2010: a forest cleared (90, 20 and 10 tC) and a pasture regrown (30, 8, 10); then it turns to forest
    assert np.allclose(y["committed"], [12.0] * 10 + [0.0] * 30)
    assert np.allclose(y["removals"], [4.8] * 10 + [7.2] * 10 + [0.0] * 20)
    p = r.pools.pivot(index="year", columns="pool", values="released")
    assert np.allclose(p["above_ground"], [9.0] * 10 + [0.0] * 30)
    k = np.arange(40)
    assert np.allclose(p["below_ground"], 0.2 * np.clip(np.minimum(k + 1, 19 - k), 0, None))
    assert np.allclose(p["soil"], 0.05 * np.clip(np.minimum(np.minimum(k + 1, 10), 29 - k), 0, None))
    assert np.isclose(y["released"].sum(), 120) and y["stored"].iloc[-1] == 0
    assert np.allclose(y["stored"], (y["committed"] - y["released"]).cumsum(), atol=1e-9)
    assert np.allclose(y["net"], y["released"] - y["removals"])
    assert r.committed.values.tolist() == [[0.0, 120.0], [0.0, 0.0]]


def test_end_timing_is_the_stock_difference():
    now = {p: "immediate" for p in STOCK[1]}
    r, e = run(now, timing="end"), tf.services.emissions(
        [A, B, C], {c: sum(v.values()) for c, v in STOCK.items()}, times=[2000, 2010, 2020], co2=False,
        cell_area=10000)
    y = r.years.set_index("year")
    assert np.allclose(y.loc[[2010, 2020], "net"], e.periods["net"])
    assert y["committed"].sum() == y.loc[2010, "committed"] == 120


def test_decay_shares_and_what_never_leaves():
    rel = {"above_ground": [{"share": 0.5}, {"share": 0.3, "rate": 0.5}, {"share": 0.2, "rate": 0}],
           "below_ground": {"rate": 0.7}, "soil": "immediate"}
    p = run(rel, timing="end", until=2100).pools.set_index(["pool", "year"])
    ag = p.loc["above_ground"]
    assert np.isclose(ag.loc[2010, "released"], 90 * (0.5 + 0.3 * (1 - np.exp(-0.5))))
    assert np.isclose(ag.loc[2013, "released"], 90 * 0.3 * (np.exp(-1.5) - np.exp(-2.0)))
    assert np.isclose(ag.loc[2100, "stored"], 90 * 0.2)
    assert np.isclose(p.loc["below_ground"].loc[2012, "stored"], 20 * np.exp(-0.7 * 3))


def test_co2_tables_and_missing_cells():
    df = pd.DataFrame.from_dict(STOCK, orient="index").rename_axis("lucode").reset_index()
    a = A.copy()
    a[0, 1] = np.nan
    r = tf.services.carbon_release([a, B, C], df, "vmd0055", times=[2000, 2010, 2020], cell_area=10000)
    assert r.units == "t CO2" and r.years["committed"].sum() == 0
    assert np.isnan(r.committed.values[0, 1])
    full = tf.services.carbon_release([A, B, C], df, "vmd0055", times=[2000, 2010, 2020], cell_area=10000)
    assert np.isclose(full.years["committed"].sum(), 120 * 44 / 12)
    assert "committed" in repr(full)


@pytest.mark.parametrize("release, msg", [
    ({"above_ground": "immediate", "below_ground": {"years": 10}}, "'soil' has no schedule"),
    ({**{p: "immediate" for p in STOCK[1]}, "wood": "immediate"}, "no class has a stock"),
    ({**{p: "immediate" for p in STOCK[1]}, "soil": {"years": 2.5}}, "whole number"),
    ({**{p: "immediate" for p in STOCK[1]}, "soil": {"years": 2, "rate": 0.1}}, "not both"),
    ({**{p: "immediate" for p in STOCK[1]}, "soil": {"rate": -1}}, "the rate must"),
    ({**{p: "immediate" for p in STOCK[1]}, "soil": [{"share": 0.5}, {"share": 0.4}]}, "sum to 0.9"),
    ({**{p: "immediate" for p in STOCK[1]}, "soil": "slowly"}, "give 'immediate'"),
    ("ipcc", "a schedule per pool"),
])
def test_schedules_refused(release, msg):
    with pytest.raises(ValueError, match=msg):
        run(release)


def test_stocks_and_years_refused():
    with pytest.raises(ValueError, match="has no stock of the pool 'soil'"):
        tf.services.carbon_release([A, B], {**STOCK, 2: {"above_ground": 1, "below_ground": 0}}, "vmd0055")
    with pytest.raises(ValueError, match="VMD0055 has the pools"):
        tf.services.carbon_release([A, B], {c: {"wood": 1} for c in (1, 2, 3)}, "vmd0055")
    with pytest.raises(ValueError, match="class 3 has no stocks"):
        tf.services.carbon_release([A, B], {c: STOCK[c] for c in (1, 2)}, "vmd0055")
    with pytest.raises(ValueError, match="whole years"):
        run(times=[2000, 2010.5, 2020])
    with pytest.raises(ValueError, match="until"):
        run(until=2015)
    with pytest.raises(ValueError, match="timing"):
        run(timing="middle")
