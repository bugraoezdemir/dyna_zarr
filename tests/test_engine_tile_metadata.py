"""tilewise-ccl's Phase A (operations.tile_metadata) read by the native engine (Workplan
WP17, task CC3).

The engine and dyna's Python path (scipy per tile) must give the same per-tile
metadata: the number of components, the labels touching a face, the face slabs (values,
dtype, shape) and with properties the areas and bounding boxes.
"""
import numpy as np
import pytest
import scipy.ndimage as ndi
import zarr

from dyna_zarr import _engine, _lowering, io
from dyna_zarr import operations as o

pytestmark = pytest.mark.engine
core = pytest.importorskip("dyna_zarr_core")
if not hasattr(core.Array, "tile_metadata"):
    pytest.skip("this dyna-zarr-core has no tile_metadata", allow_module_level=True)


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


def _both(fn):
    _engine.set_engine(True)
    e = fn()
    _engine.set_engine(False)
    p = fn()
    _engine.set_engine(True)
    return e, p


def _same(e, p, properties):
    assert len(e) == len(p)
    for a, b in zip(e, p):
        assert a["tile_idx"] == b["tile_idx"]
        assert a["n_local"] == b["n_local"], a["tile_idx"]
        assert a["touching_ids"].dtype == b["touching_ids"].dtype == np.int64
        np.testing.assert_array_equal(a["touching_ids"], b["touching_ids"])
        assert set(a["boundaries"]) == set(b["boundaries"]), a["tile_idx"]
        for off, slab in a["boundaries"].items():
            want = b["boundaries"][off]
            assert slab.dtype == want.dtype and slab.shape == want.shape, (a["tile_idx"], off)
            np.testing.assert_array_equal(slab, want)
        if properties:
            for k in ("areas", "bbox_lo", "bbox_hi"):
                assert a[k].dtype == b[k].dtype == np.int64
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{k} {a['tile_idx']}")
        else:
            assert "areas" not in a and "areas" not in b


def _blobs(shape, q, seed):
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 1.2)
    return (f > np.quantile(f, 1 - q)).astype(np.uint8)


CASES = [
    # shape, chunks, tiles
    ((9, 70, 61), (3, 16, 16), (4, 17, 23)),
    ((9, 70, 61), (3, 16, 16), (9, 70, 61)),
    ((9, 70, 61), (3, 16, 16), (1, 64, 8)),
    ((40, 50), (16, 16), (13, 20)),
    ((3, 4, 10, 12), (2, 2, 5, 6), (2, 3, 4, 5)),
    ((200,), (64,), (33,)),
]


@pytest.mark.parametrize("properties", [False, True])
@pytest.mark.parametrize("q", [0.05, 0.5, 1.0])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "x".join(map(str, c[0])) + "-t" + "x".join(map(str, c[2])))
def test_engine_gives_the_python_paths_metadata(tmp_path, case, q, properties):
    shape, chunks, tile = case
    d = np.ones(shape, np.uint8) if q == 1.0 else _blobs(shape, q, len(shape))
    m = _zarr(tmp_path / "m.zarr", d * 200, chunks) > 100
    assert _lowering.lowered(m) is not None
    for connectivity in range(1, len(shape) + 1):
        for threads in (1, 3):
            e, p = _both(lambda: o.tile_metadata(m, tile, connectivity, properties, threads))
            _same(e, p, properties)


def test_metadata_matches_scipy_and_label_tiles(tmp_path):
    """The local labels are scipy's per tile: n_local equals ndi.label's count, the areas
    its bincount, and a table built from the metadata maps label_tiles' reads."""
    d = _blobs((12, 48, 40), 0.3, 1)
    m = _zarr(tmp_path / "m.zarr", d, (4, 16, 16)) > 0
    tile = (6, 20, 17)
    meta = o.tile_metadata(m, tile, 2, properties=True, max_threads=2)
    struct = ndi.generate_binary_structure(3, 2)
    tables = {}
    for t in meta:
        sl = tuple(slice(i * w, min((i + 1) * w, s)) for i, w, s in zip(t["tile_idx"], tile, d.shape))
        lab, n = ndi.label(d[sl] > 0, structure=struct)
        assert t["n_local"] == n
        np.testing.assert_array_equal(t["areas"], np.bincount(lab.ravel(), minlength=n + 1))
        tables[t["tile_idx"]] = np.arange(n + 1, dtype=np.int32) * 3
    got = np.asarray(o.label_tiles(m, tables, tile, 2).compute())
    for t in meta:
        sl = tuple(slice(i * w, min((i + 1) * w, s)) for i, w, s in zip(t["tile_idx"], tile, d.shape))
        lab, _ = ndi.label(d[sl] > 0, structure=struct)
        np.testing.assert_array_equal(got[sl], lab * 3)


@pytest.mark.parametrize("dtype", ["uint16", "int8", "float32", "bool"])
def test_masks_of_other_types(tmp_path, dtype):
    d = _blobs((10, 30, 30), 0.4, 2)
    vals = np.where(d > 0, 5, -3 if np.dtype(dtype).kind in "if" else 0).astype(dtype)
    m = _zarr(tmp_path / "m.zarr", vals, (5, 10, 10))
    e, p = _both(lambda: o.tile_metadata(m, (5, 16, 13), 3, True, 2))
    _same(e, p, True)


def test_many_components_take_wider_slabs(tmp_path):
    """More than 255 (and 65535) components in a tile: uint16 (uint32) face slabs."""
    d = np.zeros((1, 600, 600), np.uint8)
    d[0, ::2, ::2] = 1                                  # 90,000 isolated points
    m = _zarr(tmp_path / "m.zarr", d, (1, 300, 300)) > 0
    for tile, want in (((1, 40, 600), np.uint16), ((1, 600, 501), np.uint32)):
        e, p = _both(lambda: o.tile_metadata(m, tile, 1, False, 2))
        _same(e, p, False)
        # each tile's slabs in the narrowest type for its own count; `want` occurs
        for t in e:
            n = t["n_local"]
            narrow = np.uint8 if n < 256 else np.uint16 if n < 65536 else np.uint32
            assert all(sl.dtype == narrow for sl in t["boundaries"].values())
        assert any(sl.dtype == want for t in e for sl in t["boundaries"].values())


@pytest.mark.parametrize("compare", [False, True])
def test_nothing_carries_over_between_tiles(tmp_path, compare):
    """Each worker keeps its buffers from one tile to the next: a tile read after a full
    one, from a chunk never written (all zeros, so zarr stores none), has no components,
    and a smaller clipped tile after a larger one sees only its own elements."""
    d = np.zeros((11, 32, 32), np.uint8)
    d[:4] = 7                                           # tile 0 full, tiles 1 and 2 empty
    d[8:, 3:9, 5:7] = 9                                 # tile 2 (clipped to 3 planes): one box
    z = zarr.create_array(str(tmp_path / "m.zarr"), shape=d.shape, chunks=(4, 32, 32), dtype=d.dtype)
    z[...] = d
    assert len(list((tmp_path / "m.zarr" / "c").iterdir())) == 2    # chunk 1 was not written
    m = io.read(str(tmp_path / "m.zarr"))
    m = m > 0 if compare else m
    meta = o.tile_metadata(m, (4, 32, 32), 3, properties=True, max_threads=1)
    assert [t["n_local"] for t in meta] == [1, 0, 1]
    assert meta[0]["areas"].tolist() == [0, 4 * 32 * 32]
    assert meta[2]["areas"].tolist() == [3 * 32 * 32 - 3 * 6 * 2, 3 * 6 * 2]
    assert meta[2]["bbox_lo"][1].tolist() == [8, 3, 5] and meta[2]["bbox_hi"][1].tolist() == [11, 9, 7]
    e, p = _both(lambda: o.tile_metadata(m, (4, 32, 32), 3, True, 1))
    _same(e, p, True)


def test_wrong_arguments(tmp_path):
    m = _zarr(tmp_path / "m.zarr", np.zeros((4, 10, 10), np.uint8), (2, 5, 5)) > 0
    with pytest.raises(ValueError, match="tiles of"):
        o.tile_metadata(m, (2, 10), 1)
    with pytest.raises(ValueError, match="tiles of"):
        o.tile_metadata(m, (2, 0, 10), 1)
    meta = o.tile_metadata(m, (2, 10, 10), 1, properties=True)
    assert [t["n_local"] for t in meta] == [0, 0]
    assert all(t["boundaries"] == {} and t["touching_ids"].size == 0 for t in meta)
