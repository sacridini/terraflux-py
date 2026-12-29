# SPDX-License-Identifier: GPL-3.0-or-later
"""tf.forest_code against the law's numbers worked by hand (Terraflux's tests): the exact distances (against brute
force), the margins of rivers by width and of lakes by area, springs, the consolidated areas' narrower margins by
fiscal modules, and the Reserva Legal's balance with art. 15's APP and art. 67's small properties."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import terraflux as tf
from terraflux.forest_code import _nearest


def grid(values, cell=10.0):
    ny, nx = np.shape(values)
    return xr.DataArray(np.asarray(values, dtype=float), dims=("y", "x"),
                        coords={"y": (ny - 0.5 - np.arange(ny)) * cell, "x": (np.arange(nx) + 0.5) * cell})


def test_distances_are_exact():
    g = np.random.default_rng(7)
    f = g.random((23, 31)) < 1 / 17
    rr, cc = np.nonzero(f)
    for dx, dy in [(10.0, 10.0), (30.0, 12.5)]:
        d, near = _nearest(f, dx, dy)
        for i in range(f.size):
            r, c = divmod(i, f.shape[1])
            best = np.min(np.hypot((cc - c) * dx, (rr - r) * dy))
            assert abs(d.flat[i] - best) < 1e-9
            j = near.flat[i]
            assert abs(np.hypot((j % f.shape[1] - c) * dx, (j // f.shape[1] - r) * dy) - best) < 1e-9


def test_the_laws_widths():
    fc = tf.forest_code
    assert [fc.river_margin(w) for w in (5, 10, 49, 50, 51, 200, 600, 601)] == [30, 50, 50, 50, 100, 100, 200, 500]
    assert [fc.consolidated_river(m, 20) for m in (0.5, 1, 1.5, 3, 4, 9)] == [5, 5, 8, 15, 15, 20]
    assert [fc.consolidated_lake(m) for m in (1, 2, 4, 4.5)] == [5, 8, 15, 30]


def test_margins_of_rivers_lakes_and_springs():
    import geopandas as gpd

    nx, ny = 80, 40
    rivers = np.zeros((ny, nx))
    rivers[:, 0] = 1
    # a river 12 m wide in the top half, 5 m in the bottom
    width = np.where(np.arange(ny)[:, None] < 20, 12.0, 5.0) * np.ones((1, nx))
    a = tf.forest_code.app(rivers=grid(rivers), river_width=grid(width)).app.values
    # from the channel's edge (5 m from its centre): 50 m where it is 12 m wide, 30 m where 5 m
    assert np.sum(a[5] == 1) == 5 and np.sum(a[30] == 1) == 3
    assert a[0, 0] == 0, "the channel is not its margin"
    assert tf.forest_code.app(rivers=grid(rivers), river_width=12).app.values[30].tolist().count(1.0) == 5
    # consolidated, in a property of 2 fiscal modules (80 x 40 cells of 0.01 ha = 32 ha, modules of 16 ha): 8 m
    ones = grid(np.ones((ny, nx)))
    a = tf.forest_code.app(rivers=grid(rivers), properties=ones, consolidated=ones, fiscal_module=16).app.values
    assert np.sum(a[0] == 1) == 1
    with pytest.raises(ValueError, match="fiscal_module"):
        tf.forest_code.app(rivers=grid(rivers), consolidated=ones)
    # a lake of 9 cells (0.09 ha): 50 m; a spring: 50 m around it
    lake = np.zeros((ny, nx))
    lake[10:13, 40:43] = 1
    springs = gpd.GeoDataFrame(geometry=gpd.points_from_xy([705.0], [205.0]))
    out = tf.forest_code.app(lakes=grid(lake), springs=springs)
    a = out.app.values
    assert a[11, 47] == 2 and a[11, 48] == 0  # 50 m from the lake's last column 42: 45 m from its edge
    assert a[19, 70] == 3 and a[19, 75] == 3 and a[19, 76] == 0
    assert out.table.loc[1, "kind"] == 2 and out.table.loc[1, "name"] == "lake"
    assert out.table.loc[2, "cells"] == np.sum(a == 3)
    # urban: 30 m; a large lake (over 20 ha): 100 m
    urban = tf.forest_code.app(lakes=grid(lake), urban=ones).app.values
    assert urban[11, 45] == 2 and urban[11, 46] == 0
    big = np.zeros((60, 60))
    big[:50, :50] = 1  # 2500 cells of 0.01 ha: 25 ha
    b = tf.forest_code.app(lakes=grid(big)).app.values
    assert b[10, 59] == 2 and b[55, 10] == 2  # within 100 m of the edge


def test_the_other_kinds_and_their_order():
    s = grid([[50.0, 10.0], [10.0, 10.0]])
    e = grid([[100.0, 1900.0], [100.0, 100.0]])
    h = grid([[0.0, 0.0], [1.0, 0.0]])
    lc = grid([[5.0, 5.0], [5.0, np.nan]])
    a = tf.forest_code.app(slope=s, elevation=e, hilltops=h, landcover=lc, protected_classes=[5]).app.values
    assert a.tolist() == [[5.0, 7.0], [6.0, 0.0]]
    assert tf.forest_code.app(landcover=lc, protected_classes=[5]).app.values[1, 1] != 8


def test_the_reserva_legal_balance():
    # two properties of 100 cells of 1 ha (cells of 100 m): 1 with 30 ha of vegetation (10 of them in APP), 2 with 10
    nx, ny = 20, 10
    c = np.arange(nx)[None, :] * np.ones((ny, 1))
    r = np.arange(ny)[:, None] * np.ones((1, nx))
    props = grid(np.where(c < 10, 1.0, 2.0), 100)
    veg = grid((((c < 10) & (r < 3)) | ((c >= 10) & (r < 1))).astype(float), 100)
    app = grid((r == 0).astype(float), 100)
    t = tf.forest_code.reserve(props, veg, app=app, share=20).table
    assert tuple(t.loc[0, ["area_ha", "native_ha", "app_native_ha"]]) == (100, 30, 10)
    assert tuple(t.loc[0, ["required_ha", "surplus_ha", "deficit_ha"]]) == (20, 10, 0)
    assert tuple(t.loc[1, ["counted_ha", "deficit_ha"]]) == (10, 10)
    # without counting the APP (art. 15 not used): property 1 counts 20, property 2 none
    t2 = tf.forest_code.reserve(props, veg, app=app, share=20, count_app=False).table
    assert (t2.loc[0, "counted_ha"], t2.loc[1, "deficit_ha"]) == (20, 20)
    # art. 67: modules of 30 ha (property 2 has 3.3), the vegetation of 2008 the same as now: no deficit
    r3 = tf.forest_code.reserve(props, veg, app=app, vegetation_2008=veg, share=20, fiscal_module=30)
    assert (r3.table.loc[1, "required_ha"], r3.table.loc[1, "deficit_ha"]) == (10, 0)
    assert (r3.balance.values[0, 0], r3.balance.values[0, 15]) == (10, 0)
    # a map of the share: 80 % in property 1
    sm = grid(np.where(c < 10, 80.0, 20.0), 100)
    t4 = tf.forest_code.reserve(props, veg, share=sm).table
    assert (t4.loc[0, "share"], t4.loc[0, "deficit_ha"]) == (80, 50)


# -- the tablelands' edges ------------------------------------------------------------------------------------------------

def test_the_strip_of_a_tableland():
    """A mesa of 500 x 750 m, cells of 25 m: 100 m inside its brink all around, nothing on the cliff or its foot."""
    z = np.full((40, 60), 500.0)
    z[10:30, 15:45] = 620.0
    r = tf.surface.tableland(z, extent=(0, 1500, 0, 1000))
    want = np.zeros(z.shape)
    want[10:30, 15:45] = 1
    want[14:26, 19:41] = 0
    assert np.array_equal(r.app.values, want)
    assert len(r.table) == 1 and r.table["elevation"][0] == 620
    # a wider strip, a mesa too small and an escarpment too steep to be one
    wide = tf.surface.tableland(z, extent=(0, 1500, 0, 1000), width=200)
    assert wide.app.values[10:30, 15:45].sum() == 600 - 4 * 14
    assert np.nansum(tf.surface.tableland(z, extent=(0, 1500, 0, 1000), min_area=40).app.values) == 0
    assert np.nansum(tf.surface.tableland(z, extent=(0, 1500, 0, 1000), scarp=80).app.values) == 0
    # a hillside with no escarpment
    y = np.arange(40)[:, None] * np.ones((1, 60))
    assert np.nansum(tf.surface.tableland(y * 5.0, extent=(0, 1500, 0, 1000)).app.values) == 0
    with pytest.raises(ValueError, match="scarp"):
        tf.surface.tableland(z, scarp=90)


def test_tablelands_are_a_kind_of_app():
    a = tf.forest_code.app(tablelands=grid([[1.0, 0.0], [1.0, 1.0]]), slope=grid([[50.0, 50.0], [2.0, np.nan]]))
    assert a.app.values.tolist() == [[5.0, 5.0], [9.0, 9.0]]
    assert a.table["name"].tolist()[-1] == "tableland" and a.table["cells"].tolist()[-1] == 3


# -- the compensation between properties ----------------------------------------------------------------------------------

def _balance(need, offer, old=None, modules=100.0):
    n = len(need)
    return pd.DataFrame({"property": np.arange(1.0, n + 1), "modules": modules, "counted_ha": 7.0,
                         "deficit_ha": np.asarray(need, float), "surplus_ha": np.asarray(offer, float),
                         "deficit_2008_ha": np.asarray(need if old is None else old, float)})


def test_the_compensation_follows_article_66():
    ids = grid([[1.0, 2.0, 3.0, 4.0]] * 2, 100)
    b = _balance([10, 0, 0, 0], [0, 6, 50, 3])
    run = tf.forest_code.compensate
    # the nearest first, then the others
    near = run(ids, b)
    assert near.pairs[["property", "offered_by", "area_ha", "distance"]].to_numpy().tolist() == [
        [1, 2, 6, 100], [1, 3, 4, 200]]
    assert near.balance.values.tolist() == [[0, 0, 46, 3]] * 2
    # only in the same biome, and in another state only in a priority area
    biome, state = grid([[1.0, 2.0, 2.0, 1.0]] * 2, 100), grid([[1.0, 2.0, 2.0, 1.0]] * 2, 100)
    assert run(ids, b, biome=biome).pairs["offered_by"].tolist() == [4]
    assert run(ids, b, biome=biome).biomes["uncovered_ha"].tolist() == [7, 0]
    assert run(ids, b, state=state).pairs["offered_by"].tolist() == [4]
    assert run(ids, b, state=state, priority=grid([[0.0, 0.0, 1.0, 0.0]] * 2, 100)).pairs["area_ha"].tolist() == [10]
    # what was cleared after 2008 is not compensated
    p = run(ids, _balance([10, 0, 0, 0], [0, 6, 50, 3], old=[4, 0, 0, 0])).properties
    assert p.loc[0, ["compensable_ha", "compensated_ha", "remaining_ha"]].tolist() == [4, 4, 6]
    assert run(ids, b, max_distance=150).pairs["area_ha"].tolist() == [6]
    # the quotas of the small properties
    small = b.assign(modules=[100, 2, 100, 100])
    assert run(ids, small, small_quotas=True).pairs["area_ha"].tolist() == [7, 3]
    with pytest.warns(UserWarning, match="22 July 2008"):
        run(ids, b.drop(columns="deficit_2008_ha"))
    with pytest.raises(ValueError, match="not those of the balance"):
        run(ids, b.iloc[:3])


def test_the_most_area_comes_before_the_nearest():
    # 2 can only be served by 3, which is also the nearest of 1: 1 goes farther so that both are served
    ids = grid([[4.0, 0.0, 1.0, 3.0, 2.0]] * 2, 100)
    r = tf.forest_code.compensate(ids, _balance([5, 5, 0, 0], [0, 0, 5, 5]), max_distance=210)
    assert r.pairs[["property", "offered_by"]].to_numpy().tolist() == [[1, 4], [2, 3]]


def test_the_compensation_is_the_best_there_is():
    """Against networkx's minimum cost flow, in whole hectares."""
    nx = pytest.importorskip("networkx")
    rng = np.random.default_rng(3)
    for _ in range(8):
        n = 24
        ids = grid(rng.permutation(np.arange(1.0, 37)).reshape(6, 6), 100)
        need = np.where(np.arange(36) < n // 2, rng.integers(0, 12, 36), 0)
        offer = np.where(np.arange(36) >= n // 2, rng.integers(0, 9, 36), 0)
        r = tf.forest_code.compensate(ids, _balance(need, offer), max_distance=260)
        row, col = np.unravel_index(np.argsort(ids.values.ravel()), (6, 6))
        g = nx.DiGraph()
        for a in range(36):
            g.add_edge("s", ("b", a), capacity=int(need[a]), weight=0)
            g.add_edge(("o", a), "t", capacity=int(offer[a]), weight=0)
            for b in range(36):
                d = 100 * np.hypot(row[a] - row[b], col[a] - col[b])
                if need[a] and offer[b] and d <= 260:
                    g.add_edge(("b", a), ("o", b), weight=round(d * 1000))
        flow = nx.max_flow_min_cost(g, "s", "t")
        assert r.pairs["area_ha"].sum() == pytest.approx(sum(flow["s"].values()), abs=1e-4)
        assert (r.pairs["area_ha"] * r.pairs["distance"]).sum() == pytest.approx(nx.cost_of_flow(g, flow) / 1000, rel=1e-5)
        assert (r.properties["used_ha"] <= r.properties["offer_ha"] + 1e-6).all()
        assert (r.properties["compensated_ha"] <= r.properties["compensable_ha"] + 1e-6).all()


def test_transport_against_highs():
    """The network simplex against two linear programmes of HiGHS: the most in all, then the least cost."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    from terraflux import _core

    rng = np.random.default_rng(11)
    for _ in range(60):
        nb, ns = rng.integers(1, 9, 2)
        need, offer = rng.integers(1, 30, nb) / 2.0, rng.integers(1, 30, ns) / 2.0
        i, j = np.nonzero(rng.random((nb, ns)) < rng.uniform(0.2, 1))
        cost = rng.integers(0, 40, len(i)).astype(float)
        start = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=nb))])
        flow, _ = _core.opt_transport(need, offer, start, j.astype(np.int32), cost)
        assert flow.shape == cost.shape
        if len(i) == 0:
            continue
        assert (flow >= 0).all()
        assert (np.bincount(i, flow, nb) <= need + 1e-9).all()
        assert (np.bincount(j, flow, ns) <= offer + 1e-9).all()
        m = len(i)
        limits = coo_matrix((np.ones(2 * m), (np.r_[i, nb + j], np.r_[np.arange(m), np.arange(m)])),
                            shape=(nb + ns, m)).tocsr()
        room = np.r_[need, offer]
        most = -linprog(-np.ones(m), A_ub=limits, b_ub=room, method="highs").fun
        least = linprog(cost, A_ub=limits, b_ub=room, A_eq=np.ones((1, m)), b_eq=[most], method="highs").fun
        assert flow.sum() == pytest.approx(most, abs=1e-6)
        assert flow @ cost == pytest.approx(least, abs=1e-6)


def test_transport_refuses_pairs_that_do_not_fit():
    from terraflux import _core

    one = np.ones(1)
    with pytest.raises((ValueError, RuntimeError)):
        _core.opt_transport(one, one, np.array([0, 1]), np.array([3], dtype=np.int32), one)
    with pytest.raises((ValueError, RuntimeError)):
        _core.opt_transport(one, one, np.array([0, 2]), np.array([0], dtype=np.int32), one)
