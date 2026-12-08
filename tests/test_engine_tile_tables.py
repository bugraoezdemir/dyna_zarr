"""tilewise-ccl's reconciliation (operations.tile_tables) in the native engine (Workplan
WP17, task CC4).

The engine and dyna's Python path must give the same tables and counts; the tables
with label_tiles must give scipy.ndimage.label's objects over the whole array, numbered
by tilewise-ccl's rule (groups where they first appear, then each tile's other labels).
"""
import itertools

import numpy as np
import pytest
import scipy.ndimage as ndi
import zarr

from dyna_zarr import _engine, io
from dyna_zarr import operations as o
from dyna_zarr.operations import neighborhood as nb

pytestmark = pytest.mark.engine
core = pytest.importorskip("dyna_zarr_core")
if not hasattr(core, "tile_tables"):
    pytest.skip("this dyna-zarr-core has no tile_tables", allow_module_level=True)


@pytest.fixture(autouse=True)
def _engine_on():
    saved = _engine._choice
    _engine.set_engine(True)
    yield
    _engine._choice = saved


def _zarr(path, data, chunks):
    z = zarr.create_array(str(path), shape=data.shape, chunks=chunks, dtype=data.dtype)
    z[...] = data
    return io.read(str(path))


def _blobs(shape, q, seed):
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 1.2)
    return (f > np.quantile(f, 1 - q)).astype(np.uint8)


def _grid(shape, tile):
    return tuple(-(-s // t) for s, t in zip(shape, tile))


CASES = [
    ((300,), (17,)),
    ((61, 77), (16, 20)),
    ((23, 29, 31), (8, 10, 7)),
    ((40, 40, 40), (13, 40, 9)),
    ((9, 10, 11, 12), (4, 5, 6, 5)),
]


@pytest.mark.parametrize("q", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("shape, tile", CASES)
def test_engine_python_and_scipy_agree(tmp_path, shape, tile, q):
    data = _blobs(shape, q, seed=len(shape) * 10 + int(q * 10))
    a = _zarr(tmp_path / "m.zarr", data, tile)
    grid = _grid(shape, tile)
    for conn in range(1, len(shape) + 1):
        metas = o.tile_metadata(a, tile, conn, max_threads=2)
        e, ei = o.tile_tables(metas, grid, conn, max_threads=1)
        e4, e4i = o.tile_tables(metas, grid, conn, max_threads=4)
        p, pi = nb._tile_tables_python(metas, grid, conn)
        assert ei == e4i == pi, conn
        assert set(e) == set(p) == {m["tile_idx"] for m in metas}
        for k in p:
            assert e[k].dtype == p[k].dtype == np.int32
            np.testing.assert_array_equal(e[k], p[k], err_msg=f"{conn} {k}")
            np.testing.assert_array_equal(e4[k], p[k])
        # with label_tiles: scipy's objects over the whole array, one to one
        lab = np.asarray(o.label_tiles(a, e, tile, conn, np.int32)[...])
        ref, n = ndi.label(data, ndi.generate_binary_structure(len(shape), conn))
        assert ei["n_final"] == n
        pairs = np.unique(np.stack([lab.ravel(), ref.ravel()]), axis=1)
        assert pairs.shape[1] == len(np.unique(ref)) == len(np.unique(lab)), conn
        assert ei["n_groups"] + ei["n_interior"] == n
        assert ei["n_pieces"] == sum(len(m["touching_ids"]) for m in metas)
        assert ei["groups_single"] + ei["groups_crossing"] == ei["n_groups"]


def test_numbering_rule():
    # a 1-D grid of three tiles; local labels per tile and which touch the next tile:
    #   tile 0: labels 1, 2; label 2 on its face toward tile 1
    #   tile 1: labels 1, 2, 3; label 1 toward tile 0, label 3 toward tile 2
    #   tile 2: labels 1, 2; label 1 toward tile 1
    # objects: {t0:2, t1:1} (group 1), {t1:3, t2:1} (group 2); interior: t0:1 -> 3,
    # t1:2 -> 4, t2:2 -> 5
    u = np.uint8
    metas = [
        {"tile_idx": (0,), "n_local": 2, "touching_ids": np.array([2]),
         "boundaries": {(1,): np.array(2, u)}},
        {"tile_idx": (1,), "n_local": 3, "touching_ids": np.array([1, 3]),
         "boundaries": {(-1,): np.array(1, u), (1,): np.array(3, u)}},
        {"tile_idx": (2,), "n_local": 2, "touching_ids": np.array([1]),
         "boundaries": {(-1,): np.array(1, u)}},
    ]
    for tables, info in (o.tile_tables(metas, (3,), 1), nb._tile_tables_python(metas, (3,), 1)):
        assert [tables[(k,)].tolist() for k in range(3)] == [[0, 3, 1], [0, 1, 4, 2], [0, 2, 5]]
        assert (info["n_groups"], info["n_edges"], info["n_interior"]) == (2, 2, 3)
        assert (info["groups_crossing"], info["max_span"]) == (2, 2)
    # the order given sets the numbering: tile 2 first
    tables, _ = o.tile_tables(metas[::-1], (3,), 1)
    assert [tables[(k,)].tolist() for k in range(3)] == [[0, 5, 2], [0, 2, 4, 1], [0, 1, 3]]
    p, _ = nb._tile_tables_python(metas[::-1], (3,), 1)
    assert all(np.array_equal(tables[k], p[k]) for k in p)


def test_faces_of_any_integer_type(tmp_path):
    data = _blobs((30, 40), 0.5, seed=3)
    a = _zarr(tmp_path / "m.zarr", data, (10, 10))
    metas = o.tile_metadata(a, (10, 10), 2)
    want, _ = o.tile_tables(metas, (3, 4), 2)
    for t in (np.int16, np.int32, np.int64, np.uint32, np.uint64):
        cast = [dict(m, touching_ids=m["touching_ids"].astype(t),
                     boundaries={k: v.astype(t) for k, v in m["boundaries"].items()})
                for m in metas]
        got, _ = o.tile_tables(cast, (3, 4), 2)
        assert all(np.array_equal(got[k], want[k]) for k in want), t
    # faces that are views (not contiguous) too
    views = [dict(m, boundaries={k: np.repeat(v[..., None], 2, -1)[..., 0]
                                 for k, v in m["boundaries"].items()}) for m in metas]
    got, _ = o.tile_tables(views, (3, 4), 2)
    assert all(np.array_equal(got[k], want[k]) for k in want)


def test_no_foreground_and_no_faces():
    metas = [{"tile_idx": k, "n_local": 0, "touching_ids": np.zeros(0, np.int64),
              "boundaries": {}} for k in itertools.product(range(2), range(3))]
    tables, info = o.tile_tables(metas, (2, 3), 1)
    assert all(t.tolist() == [0] for t in tables.values())
    assert info["n_final"] == info["n_groups"] == info["n_edges"] == info["max_span"] == 0


def _one_face():
    u = np.uint8
    return [
        {"tile_idx": (0,), "n_local": 1, "touching_ids": np.array([1]),
         "boundaries": {(1,): np.array(1, u)}},
        {"tile_idx": (1,), "n_local": 1, "touching_ids": np.array([1]),
         "boundaries": {(-1,): np.array(1, u)}},
    ]


@pytest.mark.parametrize("python", [False, True])
def test_bad_input_fails_loudly(python):
    run = (lambda m, g, c: nb._tile_tables_python(m, g, c)) if python else o.tile_tables
    metas = _one_face()
    metas[1]["boundaries"][(-1,)] = np.array(1, np.uint8)
    metas[1]["touching_ids"] = np.zeros(0, np.int64)   # its face label is not touching
    with pytest.raises(ValueError, match="touching"):
        run(metas, (2,), 1)
    with pytest.raises(ValueError, match="twice"):
        run(_one_face() + _one_face()[:1], (2,), 1)
    if not python:
        with pytest.raises(ValueError, match="connectivity"):
            o.tile_tables(_one_face(), (2,), 2)
        bad = _one_face()
        bad[0]["touching_ids"] = np.array([1, 1])
        with pytest.raises(ValueError, match="ascend"):
            o.tile_tables(bad, (2,), 1)
        bad = _one_face()
        bad[0]["boundaries"][(1,)] = np.array([1, 1], np.uint8)   # not a corner's shape
        with pytest.raises(ValueError, match="faces"):
            o.tile_tables(bad, (2,), 1)
        bad = _one_face()
        bad[0]["boundaries"][(1,)] = np.array(1.0)
        with pytest.raises((ValueError, TypeError)):
            o.tile_tables(bad, (2,), 1)


def test_python_path_without_the_engine(tmp_path):
    data = _blobs((24, 26, 28), 0.5, seed=7)
    a = _zarr(tmp_path / "m.zarr", data, (8, 9, 10))
    metas = o.tile_metadata(a, (8, 9, 10), 3)
    e, ei = o.tile_tables(metas, (3, 3, 3), 3)
    _engine.set_engine(False)
    p, pi = o.tile_tables(metas, (3, 3, 3), 3)
    assert ei == pi
    assert all(np.array_equal(e[k], p[k]) for k in e)
