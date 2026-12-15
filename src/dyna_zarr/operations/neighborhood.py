"""Neighbourhood primitive (pull-model ``map_overlap``) and the filters built on it.

A neighbourhood op is shape-preserving but each output element depends on a local window
of the input (halo/``depth``). In the pull model this is just map_blocks with a widened
read window: to produce the block for ``key`` we read ``key`` expanded by ``depth`` on
every side (padding at the true array edges per ``boundary``), apply the (shape-preserving)
function to that expanded block, then crop the halo back off. Because every read pulls its
own halo, the result is independent of the region size that drove it -- i.e. chunk/region
invariant, and exact vs applying the function to the whole array (given ``depth`` >= the
function's radius and a matching ``boundary``).

At an edge of the array the halo is what the array has there, and the function applies
``boundary`` itself, as it would to the whole array. ``wrap`` is the exception: the
function would wrap the block around itself, so a wrap read takes the halo from the far
end of the axis instead (see _wrapped_runs).

This is the ``conservative . unary . neighbourhood`` taxonomy cell.
"""

import numpy as np
from typing import Optional, Union, Tuple, Dict

from ._base import Transform, _is_int_index
from ._backend import (array_namespace, ndimage_namespace, require_scipy, resolve_device,
                       to_device)


# boundary name (scipy.ndimage convention) -> (numpy.pad mode, extra pad kwargs) for the
# true array edges.
_BOUNDARY_TO_NPPAD = {
    "reflect": ("symmetric", {}),   # scipy 'reflect': (d c b a | a b c d) -- edge duplicated
    "mirror": ("reflect", {}),      # scipy 'mirror':  (d c b | a b c d) -- edge not duplicated
    "nearest": ("edge", {}),
    "wrap": ("wrap", {}),
    "constant": ("constant", {}),
    # odd-reflection = linear extrapolation (2*edge - inner); makes a central difference at
    # the boundary equal the one-sided difference, so gradient() matches numpy at the edges.
    "odd_reflect": ("reflect", {"reflect_type": "odd"}),
}


def _normalize_depth(depth, ndim) -> Tuple[int, ...]:
    """Normalize ``depth`` to a per-axis tuple of symmetric halo widths."""
    if isinstance(depth, dict):
        return tuple(int(depth.get(a, 0)) for a in range(ndim))
    if np.isscalar(depth):
        return (int(depth),) * ndim
    depth = tuple(int(d) for d in depth)
    if len(depth) != ndim:
        raise ValueError(f"depth {depth} does not match array ndim {ndim}")
    return depth


def _infer_overlap_dtype(func, array):
    """Infer output dtype by applying func to a small sample of the array's dtype."""
    from ..utils import parse_dtype
    np_dt = parse_dtype(array.dtype)[0]
    sample_shape = tuple(min(s, 3) for s in array.shape)
    try:
        return np.asarray(func(np.ones(sample_shape, dtype=np_dt))).dtype
    except Exception:
        return np_dt


class MapOverlapTransform(Transform):
    """Apply a shape-preserving neighbourhood ``func`` with a ``depth`` halo, lazily.

    ``func`` receives an expanded block (input window padded to include the halo) and must
    return an array of the *same shape*; the halo is then trimmed. ``depth`` may be an int
    (all axes), a per-axis sequence, or a ``{axis: depth}`` dict. ``boundary`` (scipy.ndimage
    names: reflect/mirror/nearest/wrap/constant) controls how the true array edges are
    extended. For an exact match to ``func`` applied to the whole array, ``depth`` must be
    >= the function's radius and ``boundary`` must match the function's edge mode.
    """

    def __init__(self, array, func, depth, boundary="reflect", dtype=None, name=None,
                 device=None, block_info=False, align=None, kernel=None):
        super().__init__()
        #: which named filter ``func`` is, with its arguments (``{"name": ..., ...}``), set
        #: by the filters below; dyna's native engine reads a transform it recognises
        #: (Workplan DR7, see _lowering). A ``func`` alone is never recognised.
        self.kernel = kernel
        if boundary not in _BOUNDARY_TO_NPPAD:
            raise ValueError(f"unknown boundary {boundary!r}; expected one of "
                             f"{sorted(_BOUNDARY_TO_NPPAD)}")
        self.array = array
        self.func = func
        self.device = device
        #: when True, ``func`` is called ``func(block, location)`` where ``location`` is the
        #: per-axis ``(start, stop)`` of the CORE region this block covers (the requested
        #: key, halo excluded) - the pull-model analogue of dask's ``block_info``
        #: ``array-location``. Lets a position-aware func map a global coordinate ``g`` to a
        #: block index as ``depth + (g - start)`` (uniform, edges included), e.g. to apply a
        #: per-tile lookup by global position. Off by default (the scipy filters are
        #: position-agnostic).
        self.block_info = block_info
        #: optional per-axis read-alignment grid. When set, every read EXPANDS its core to
        #: whole `align`-sized cells (floor start / ceil stop) before adding the halo, so the
        #: func always receives whole cells - then the result is cropped back to the requested
        #: region. Lets a position-aware func that needs whole tiles (e.g. tilewise-ccl Phase B's
        #: per-tile relabel) stay CORRECT for any requested region size, independent of the
        #: consumer's chunking (a region smaller than a cell just re-reads its cell). None =
        #: off (exact region reads).
        self.align = _normalize_depth(align, array.ndim) if align is not None else None
        self.name = name or getattr(func, "__name__", "map_overlap")
        self.depth = _normalize_depth(depth, array.ndim)
        self.boundary = boundary
        self.shape = array.shape
        self.chunks = array.chunks
        self.dtype = np.dtype(dtype) if dtype is not None else _infer_overlap_dtype(func, array)

    def read(self, key):
        ndim = self.array.ndim
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (ndim - len(key))

        read_runs = []        # per axis, the runs of input indices read, joined in order
        pad_widths = []       # (before, after) padding that restores the halo at true edges
        crop_slices = []      # crop the func output back to the core region + apply step
        squeeze_axes = []
        location = []         # per-axis (start, stop) of the CORE region (for block_info)
        for a in range(ndim):
            k = key[a]
            size = self.array.shape[a]
            d = self.depth[a]
            if _is_int_index(k):
                idx = int(k) if k >= 0 else size + int(k)
                start, stop, step = idx, idx + 1, 1
                squeeze_axes.append(a)
            else:
                start, stop, step = k.indices(size)
                if step < 0:
                    raise NotImplementedError("map_overlap: negative-step reads not supported")

            # expand the CORE to whole `al`-cells (floor start / ceil stop, clamped); the
            # func then sees whole cells and we crop back to the requested [start, stop).
            # This applies to an INTEGER index too: the axis is squeezed only AFTER the crop,
            # so alignment and squeezing are independent. Skipping it here (as an earlier
            # version did, "never align a squeezed axis") handed a position-aware func a
            # 1-voxel slab instead of a whole cell - e.g. tilewise-ccl's Phase B then
            # re-labelled that slab, produced local ids that did not match the tile's LUT,
            # and raised IndexError or silently returned wrong labels for `labels[z]`.
            al = self.align[a] if self.align is not None else 1
            astart = (start // al) * al
            astop = min(size, -(-stop // al) * al)

            # The halo is capped PER SIDE at the real data that side can supply.
            # Past that the read clamps to the axis anyway and only the `boundary`
            # padding grows, which adds no information: pre-padding a block and
            # letting the func apply the same mode itself agree EXACTLY (0.0,
            # float64) once the halo is at least the kernel's own reach, which is
            # the halo any correct caller already asks for. Below that they differ,
            # but by kernel truncation, which the uncapped path suffers too.
            #
            # Per SIDE, not one shared depth. A single
            # `d = min(d, max(astart, size - astop))` collapses to 0 on a core that
            # spans the whole axis, dropping the boundary border entirely, and the
            # crop below then reads from the wrong offset: gaussian_s2,
            # gaussian_aniso, gaussian_laplace and gauss_grad_mag all came out
            # wrong at every edge.
            #
            # The win is on short axes. A scalar sigma on a 5D
            # (2, 3, 48, 384, 384) volume gives depth 4 on every axis, so uncapped
            # the length-2 axis pads to 10 and the length-3 to 11 -- a ~19x block
            # inflation that scipy's separable passes then multiply again
            # (17.7 GB peak measured on a 162 MB array).
            d_lo = min(d, astart)
            d_hi = min(d, size - astop)

            # wrap: the function would wrap the block around ITSELF, not the array, so
            # a halo that stops at an edge must come from the far end of the axis. The
            # block then holds the whole halo on both sides and the function's own wrap
            # at the block's edges reaches only the halo, which the crop drops. A block
            # that spans the whole axis anyway (both sides capped) is the axis itself,
            # and the function's wrap is then the array's.
            if self.boundary == "wrap" and (astart - d > 0 or astop + d < size) \
                    and (d_lo < d or d_hi < d):
                d_lo = d_hi = d
                read_runs.append(_wrapped_runs(astart - d, astop + d, size))
            else:
                # read the ALIGNED core +/- halo (already within [0, size) by the cap)
                read_runs.append([slice(astart - d_lo, astop + d_hi)])
            pad_widths.append((0, 0))
            # The aligned core sits at block[d_lo : d_lo+(astop-astart)] -- d_lo, the
            # halo actually present on the leading side, NOT the requested depth.
            # The requested region is the sub-window [start, stop) inside it.
            crop_slices.append(
                slice(d_lo + (start - astart), d_lo + (stop - astart), step))
            location.append((astart, astop))

        block = to_device(_read_runs(self.array, read_runs), resolve_device(self.device))
        xp = array_namespace(block)
        if any(pb or pa for pb, pa in pad_widths):
            mode, pad_kw = _BOUNDARY_TO_NPPAD[self.boundary]
            block = xp.pad(block, pad_widths, mode=mode, **pad_kw)

        # func gets the padded block (dispatching ndimage on its device); with block_info it
        # also gets the core (start, stop) per axis so it can act by global position.
        out = self.func(block, tuple(location)) if self.block_info else self.func(block)
        out = out[tuple(crop_slices)]
        for a in sorted(squeeze_axes, reverse=True):
            out = xp.squeeze(out, axis=a)
        return out


def _wrapped_runs(lo, hi, size):
    """The input indices ``lo .. hi`` (hi excluded) taken modulo ``size``, as slices of
    consecutive indices in order: a halo past an edge continues at the far end, and one
    longer than the axis repeats it."""
    runs = []
    p = lo
    while p < hi:
        q = p % size
        n = min(hi - p, size - q)
        runs.append(slice(q, q + n))
        p += n
    return runs


def _read_runs(array, runs):
    """Read the box whose indices along axis ``a`` are the slices ``runs[a]``, joined in
    order (one read when every axis has a single slice)."""
    def part(axis, prefix):
        if axis == len(runs):
            return array._read_direct(tuple(prefix))
        pieces = [part(axis + 1, prefix + [r]) for r in runs[axis]]
        if len(pieces) == 1:
            return pieces[0]
        return array_namespace(pieces[0]).concatenate(pieces, axis=axis)
    return part(0, [])


# --------------------------------------------------------------------------- #
# depth helpers for the scipy-backed filters
# --------------------------------------------------------------------------- #

def _as_per_axis(value, ndim):
    if np.isscalar(value):
        return (value,) * ndim
    value = tuple(value)
    if len(value) != ndim:
        raise ValueError(f"expected a scalar or length-{ndim} sequence, got {value}")
    return value


def _gaussian_depth(sigma, ndim, truncate):
    sig = _as_per_axis(sigma, ndim)
    # scipy's 1-D Gaussian half-width: int(truncate * sigma + 0.5)
    return tuple(int(truncate * float(s) + 0.5) for s in sig)


def _size_depth(size, ndim):
    sz = _as_per_axis(size, ndim)
    # max half-extent of a length-n window (covers even sizes too)
    return tuple(int(n) // 2 for n in sz)


# --------------------------------------------------------------------------- #
# Public ops -- map_overlap primitive + scipy-backed neighbourhood filters
# --------------------------------------------------------------------------- #

def map_overlap(array, func, depth, boundary="reflect", dtype=None, name=None, device=None,
                block_info=False, align=None):
    """Apply a shape-preserving neighbourhood ``func`` with a ``depth`` halo, lazily and
    chunk-invariantly. Every read pulls its own halo, so the result is independent of the
    region size and exact vs applying ``func`` to the whole array (given depth >= radius and
    matching ``boundary``). The filters below wrap this. ``device`` (None=inherit, 'cpu',
    'cuda') runs it on that device.

    ``block_info=True`` makes the call ``func(block, location)``, where ``location`` is the
    per-axis ``(start, stop)`` of the CORE region the block covers (halo excluded) - the
    pull-model analogue of dask's ``block_info`` ``array-location``. A position-aware func
    can then map a global coordinate ``g`` to a block index via ``depth + (g - start)``
    (uniform across the array, edges included), e.g. to apply a per-tile lookup keyed by
    global position (as in tilewise-ccl's Phase-B label application).

    ``align`` (int or per-axis) expands every read's core to whole ``align``-sized cells
    before adding the halo, so a position-aware func that must see WHOLE cells (e.g. a
    per-tile relabel) stays correct for ANY requested region size - independent of the
    consumer's chunking. A requested region smaller than a cell just re-reads its cell
    (correct but with read amplification), so for speed drive it with regions that are
    whole aligned cells (e.g. write with ``chunks == align``)."""
    return array._with_transform(
        MapOverlapTransform(array, func, depth, boundary=boundary, dtype=dtype,
                            name=name, device=device, block_info=block_info, align=align)
    )


def _named(array, func, depth, boundary, name, device, kernel):
    """map_overlap for one of the named filters below, recording which it is (``kernel``)
    so the native engine can read it. Without scipy (the [filters] extra) it raises
    here, when the filter is asked for, not later inside a read."""
    require_scipy(name)
    return array._with_transform(
        MapOverlapTransform(array, func, depth, boundary=boundary, name=name,
                            device=device, kernel=kernel))


#: gaussian_filter keywords the engine follows; any other keeps the Python path
_GAUSSIAN_KW = {"order", "cval"}


def gaussian_filter(array, sigma, boundary="reflect", truncate=4.0, device=None, **kw):
    depth = _gaussian_depth(sigma, array.ndim, truncate)
    func = lambda b: ndimage_namespace(b).gaussian_filter(
        b, sigma=sigma, mode=boundary, truncate=truncate, **kw)
    kernel = None
    if set(kw) <= _GAUSSIAN_KW:
        kernel = {"name": "gaussian_filter", "sigma": sigma, "order": kw.get("order", 0),
                  "mode": boundary, "cval": kw.get("cval", 0.0), "truncate": truncate}
    return _named(array, func, depth, boundary, "gaussian_filter", device, kernel)


#: keywords the engine follows for the filters below; any other keeps the Python path
_CVAL_KW = {"cval"}


def _size_kernel(name, size, boundary, kw):
    """The kernel spec of a filter with a window of ``size`` (None: not for the engine)."""
    if not set(kw) <= _CVAL_KW:
        return None
    return {"name": name, "size": size, "mode": boundary, "cval": kw.get("cval", 0.0)}


def uniform_filter(array, size, boundary="reflect", device=None, **kw):
    func = lambda b: ndimage_namespace(b).uniform_filter(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "uniform_filter",
                  device, _size_kernel("uniform_filter", size, boundary, kw))


def median_filter(array, size, boundary="reflect", device=None, **kw):
    """Median of each ``size`` window (scipy.ndimage.median_filter)."""
    func = lambda b: ndimage_namespace(b).median_filter(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "median_filter",
                  device, _size_kernel("median_filter", size, boundary, kw))


def rank_filter(array, rank, size, boundary="reflect", device=None, **kw):
    """The element of rank ``rank`` (0 the smallest, -1 the largest) of each ``size``
    window (scipy.ndimage.rank_filter)."""
    func = lambda b: ndimage_namespace(b).rank_filter(b, rank, size=size, mode=boundary, **kw)
    kernel = _size_kernel("rank_filter", size, boundary, kw)
    if kernel is not None:
        kernel["rank"] = rank
    return _named(array, func, _size_depth(size, array.ndim), boundary, "rank_filter",
                  device, kernel)


def percentile_filter(array, percentile, size, boundary="reflect", device=None, **kw):
    """The ``percentile`` (0 to 100, or -100 to 0 counted from the top) of each ``size``
    window, as scipy picks it: the element of rank ``int(n * percentile / 100)`` of the
    window's n values (scipy.ndimage.percentile_filter)."""
    func = lambda b: ndimage_namespace(b).percentile_filter(
        b, percentile, size=size, mode=boundary, **kw)
    kernel = _size_kernel("percentile_filter", size, boundary, kw)
    if kernel is not None:
        kernel["percentile"] = percentile
    return _named(array, func, _size_depth(size, array.ndim), boundary, "percentile_filter",
                  device, kernel)


def minimum_filter(array, size, boundary="reflect", device=None, **kw):
    func = lambda b: ndimage_namespace(b).minimum_filter(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "minimum_filter", device,
                  _size_kernel("minimum_filter", size, boundary, kw))


def maximum_filter(array, size, boundary="reflect", device=None, **kw):
    func = lambda b: ndimage_namespace(b).maximum_filter(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "maximum_filter", device,
                  _size_kernel("maximum_filter", size, boundary, kw))


def grey_erosion(array, size, boundary="reflect", device=None, **kw):
    func = lambda b: ndimage_namespace(b).grey_erosion(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "grey_erosion", device,
                  _size_kernel("grey_erosion", size, boundary, kw))


def grey_dilation(array, size, boundary="reflect", device=None, **kw):
    func = lambda b: ndimage_namespace(b).grey_dilation(b, size=size, mode=boundary, **kw)
    return _named(array, func, _size_depth(size, array.ndim), boundary, "grey_dilation", device,
                  _size_kernel("grey_dilation", size, boundary, kw))


def _kernel_depth(weights, ndim):
    """Halo per axis for a convolution/correlation kernel: half the kernel size (>= the
    kernel's reach on either side, so map_overlap stays exact vs the whole-array result)."""
    w = np.asarray(weights)
    if w.ndim != ndim:
        raise ValueError(
            f"weights ndim {w.ndim} must match array ndim {ndim}; use size-1 axes to leave "
            f"an axis untouched (e.g. a (1, ky, kx) kernel over a (z, y, x) volume)"
        )
    return w, tuple(int(s) // 2 for s in w.shape)


def convolve(array, weights, boundary="reflect", cval=0.0, device=None):
    """Multidimensional convolution with a ``weights`` kernel (like scipy.ndimage.convolve).
    ``weights`` must have the same ndim as ``array`` (size-1 axes leave an axis untouched).
    The kernel is moved to the block's namespace, so this runs on CPU or GPU per ``device``."""
    w, depth = _kernel_depth(weights, array.ndim)
    func = lambda b: ndimage_namespace(b).convolve(
        b, array_namespace(b).asarray(w), mode=boundary, cval=cval)
    return _named(array, func, depth, boundary, "convolve", device,
                  {"name": "convolve", "weights": w, "mode": boundary, "cval": cval})


def correlate(array, weights, boundary="reflect", cval=0.0, device=None):
    """Multidimensional cross-correlation with a ``weights`` kernel (like
    scipy.ndimage.correlate). Same as ``convolve`` but the kernel is not flipped."""
    w, depth = _kernel_depth(weights, array.ndim)
    func = lambda b: ndimage_namespace(b).correlate(
        b, array_namespace(b).asarray(w), mode=boundary, cval=cval)
    return _named(array, func, depth, boundary, "correlate", device,
                  {"name": "correlate", "weights": w, "mode": boundary, "cval": cval})


def laplace(array, boundary="reflect", device=None, **kw):
    """Laplace filter via the second-derivative [1, -2, 1] stencil (scipy.ndimage.laplace).
    Fixed radius 1 on every axis."""
    func = lambda b: ndimage_namespace(b).laplace(b, mode=boundary, **kw)
    kernel = None
    if set(kw) <= _CVAL_KW:
        kernel = {"name": "laplace", "mode": boundary, "cval": kw.get("cval", 0.0)}
    return _named(array, func, (1,) * array.ndim, boundary, "laplace", device, kernel)


def gaussian_laplace(array, sigma, boundary="reflect", truncate=4.0, device=None, **kw):
    """Laplace of Gaussian (scipy.ndimage.gaussian_laplace). Halo is the Gaussian radius
    ``int(truncate * sigma + 0.5)`` per axis, as for ``gaussian_filter``."""
    depth = _gaussian_depth(sigma, array.ndim, truncate)
    func = lambda b: ndimage_namespace(b).gaussian_laplace(
        b, sigma=sigma, mode=boundary, truncate=truncate, **kw)
    return _named(array, func, depth, boundary, "gaussian_laplace", device,
                  _gaussian_kernel("gaussian_laplace", sigma, boundary, truncate, kw))


def gaussian_gradient_magnitude(array, sigma, boundary="reflect", truncate=4.0,
                                device=None, **kw):
    """Gradient magnitude using Gaussian derivatives (scipy.ndimage.
    gaussian_gradient_magnitude). Halo is the Gaussian radius per axis."""
    depth = _gaussian_depth(sigma, array.ndim, truncate)
    func = lambda b: ndimage_namespace(b).gaussian_gradient_magnitude(
        b, sigma=sigma, mode=boundary, truncate=truncate, **kw)
    return _named(array, func, depth, boundary, "gaussian_gradient_magnitude", device,
                  _gaussian_kernel("gaussian_gradient_magnitude", sigma, boundary, truncate,
                                   kw))


def _gaussian_kernel(name, sigma, boundary, truncate, kw):
    """The kernel spec of gaussian_laplace / gaussian_gradient_magnitude (None: not for
    the engine)."""
    if not set(kw) <= _CVAL_KW:
        return None
    return {"name": name, "sigma": sigma, "mode": boundary, "cval": kw.get("cval", 0.0),
            "truncate": truncate}


# --------------------------------------------------------------------------- #
# Labels of a tiled mask (tilewise-ccl's Phase B)
# --------------------------------------------------------------------------- #

def _label_tiles_block(block, location, tables, tile, struct, dtype):
    """Phase B on one read: every tile it holds (whole, by ``align=tile``) labeled on its
    own with scipy.ndimage.label and mapped through its table."""
    import itertools
    ndi = require_scipy("label_tiles")
    ndim = len(tile)
    starts = [lo for lo, _ in location]
    stops = [hi for _, hi in location]
    out = np.zeros(block.shape, dtype=dtype)
    lo = [starts[a] // tile[a] for a in range(ndim)]
    hi = [(stops[a] - 1) // tile[a] for a in range(ndim)]
    if any(stops[a] <= starts[a] for a in range(ndim)):
        return out
    for tidx in itertools.product(*[range(lo[a], hi[a] + 1) for a in range(ndim)]):
        # the tile's core, inside the read (align gives whole tiles; the last ones are
        # clipped at the array's end, where the read stops too)
        cs = [tidx[a] * tile[a] for a in range(ndim)]
        ce = [min(cs[a] + tile[a], stops[a]) for a in range(ndim)]
        sl = tuple(slice(cs[a] - starts[a], ce[a] - starts[a]) for a in range(ndim))
        local, _ = ndi.label(np.asarray(block[sl]) > 0, structure=struct)
        out[sl] = tables[tidx][local]
    return out


def label_tiles(mask, tables, tile_shape, connectivity=1, dtype=np.int32):
    """The final labels of a tiled ``mask`` (tilewise-ccl's Phase B), lazily.

    The mask is cut into tiles of ``tile_shape`` (the last ones clipped at the array's
    end). Each tile's foreground (``mask > 0``) is labeled on its own with
    ``scipy.ndimage.label`` and ``generate_binary_structure(ndim, connectivity)``, and
    its local label ``l`` becomes ``tables[tile_index][l]``: ``tables`` maps every tile's
    grid index (a tuple) to a 1-D array holding the background's entry and one per local
    label (tilewise-ccl's Phase A builds them). ``dtype``: int32 or int64.

    Every read covers whole tiles (``align=tile_shape``), since a tile's local labels
    depend on the whole tile; io.write takes that alignment as its region size. dyna's
    native engine reads it (Workplan DR7 step 8) with the same labels."""
    tile = tuple(int(t) for t in tile_shape)
    if len(tile) != mask.ndim or any(t < 1 for t in tile):
        raise ValueError(f"label_tiles: tiles of {tile_shape} for an array of shape "
                         f"{tuple(mask.shape)}")
    from functools import partial
    ndi = require_scipy("label_tiles")
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        raise ValueError(f"label_tiles: labels as {dtype}; use int32 or int64")
    struct = ndi.generate_binary_structure(mask.ndim, connectivity)
    func = partial(_label_tiles_block, tables=tables, tile=tile, struct=struct, dtype=dtype)
    kernel = {"name": "label_tiles", "tables": tables, "tile": tile,
              "connectivity": int(connectivity), "dtype": dtype}
    return mask._with_transform(
        MapOverlapTransform(mask, func, 0, boundary="constant", dtype=dtype,
                            name="label_tiles", block_info=True, align=tile, kernel=kernel))



def _tile_neighbours(ndim, connectivity):
    """The directions of the neighbouring tiles ``connectivity`` joins across: every
    offset in {-1, 0, 1}^ndim with 1 to ``connectivity`` nonzero values, in C order."""
    import itertools
    return [off for off in itertools.product((-1, 0, 1), repeat=ndim)
            if 1 <= sum(1 for v in off if v != 0) <= connectivity]


def _narrow(n):
    """The narrowest unsigned type that holds labels up to ``n``."""
    for t in (np.uint8, np.uint16, np.uint32):
        if n <= np.iinfo(t).max:
            return np.dtype(t)
    return np.dtype(np.uint64)


def _tile_metadata_python(mask, tile, connectivity, properties, max_threads):
    """tile_metadata on dyna's Python path: scipy per tile, tiles on a thread pool."""
    import itertools
    from concurrent.futures import ThreadPoolExecutor
    ndi = require_scipy("tile_metadata (without the native engine)")
    ndim = mask.ndim
    shape = tuple(int(s) for s in mask.shape)
    grid = tuple(-(-s // t) for s, t in zip(shape, tile))
    struct = ndi.generate_binary_structure(ndim, connectivity)
    offsets = _tile_neighbours(ndim, max(1, int(connectivity)))

    def one(tidx):
        sl = tuple(slice(i * t, min((i + 1) * t, s)) for i, t, s in zip(tidx, tile, shape))
        lab, n = ndi.label(np.asarray(mask._read_direct(sl)) > 0, structure=struct)
        touch = np.zeros(n + 1, dtype=bool)
        boundaries = {}
        if n > 0:
            for off in offsets:
                nb = tuple(i + o for i, o in zip(tidx, off))
                if not all(0 <= nb[a] < grid[a] for a in range(ndim)):
                    continue
                idx = tuple((0 if o < 0 else lab.shape[a] - 1) if o else slice(None)
                            for a, o in enumerate(off))
                slab = np.array(lab[idx], dtype=_narrow(n))
                if slab.size and slab.max() > 0:
                    touch[slab.reshape(-1)] = True
                    boundaries[off] = slab
            touch[0] = False
        meta = {"tile_idx": tidx, "n_local": int(n),
                "touching_ids": np.flatnonzero(touch).astype(np.int64),
                "boundaries": boundaries}
        if properties:
            meta["areas"] = np.bincount(lab.ravel(), minlength=n + 1)[: n + 1].astype(np.int64)
            lo = np.zeros((n + 1, ndim), dtype=np.int64)
            hi = np.zeros((n + 1, ndim), dtype=np.int64)
            for lid, objs in enumerate(ndi.find_objects(lab, max_label=n), start=1):
                if objs is not None:
                    lo[lid] = [s_.start + o.start for s_, o in zip(sl, objs)]
                    hi[lid] = [s_.start + o.stop for s_, o in zip(sl, objs)]
            meta["bbox_lo"], meta["bbox_hi"] = lo, hi
        return meta

    tiles = list(itertools.product(*[range(g) for g in grid]))
    if max_threads > 1 and len(tiles) > 1:
        with ThreadPoolExecutor(max_workers=max_threads) as ex:
            return list(ex.map(one, tiles))
    return [one(t) for t in tiles]


def tile_metadata(mask, tile_shape, connectivity=1, properties=False, max_threads=None):
    """tilewise-ccl's Phase A over a tiled ``mask``, at once (not lazy).

    The mask is cut into tiles of ``tile_shape`` (the last ones clipped at the array's
    end), and each tile's foreground (``mask > 0``) is labeled on its own as
    ``scipy.ndimage.label`` labels it with ``generate_binary_structure(ndim,
    connectivity)``: the local labels :func:`label_tiles` reads again. One dict per tile,
    in C order of the tile grid:

    - ``tile_idx``: the tile's grid index; ``n_local``: its components;
    - ``touching_ids``: the local labels on a face toward a neighbouring tile (int64,
      ascending);
    - ``boundaries``: for each neighbouring tile that ``connectivity`` joins across and
      whose face holds foreground, the direction (a tuple of -1 / 0 / 1) -> the tile's
      labels on that face, in the narrowest unsigned type that holds ``n_local``;
    - with ``properties``: ``areas`` (int64, n_local + 1 sizes, the background's first)
      and ``bbox_lo`` / ``bbox_hi`` (int64, (n_local + 1) x ndim, half-open, in the
      array's coordinates; zero for the background).

    dyna's native engine computes it without the GIL (Workplan WP17, task CC3) when it
    can read the mask; else scipy per tile. ``max_threads``: tiles at once (default 1)."""
    tile = tuple(int(t) for t in tile_shape)
    if len(tile) != mask.ndim or any(t < 1 for t in tile):
        raise ValueError(f"tile_metadata: tiles of {tile_shape} for an array of shape "
                         f"{tuple(mask.shape)}")
    if np.dtype(mask.dtype).kind == "c":
        raise ValueError(f"tile_metadata: a mask of {np.dtype(mask.dtype)} (complex numbers "
                         f"have no foreground)")
    threads = max(1, int(max_threads or 1))
    from .. import _lowering
    eng = _lowering.lowered(mask)
    if eng is None or not hasattr(eng, "tile_metadata"):
        return _tile_metadata_python(mask, tile, int(connectivity), bool(properties), threads)
    import itertools
    ndim = mask.ndim
    shape = tuple(int(s) for s in mask.shape)
    grid = [-(-s // t) for s, t in zip(shape, tile)]
    raw = eng.tile_metadata(list(tile), int(connectivity), bool(properties), threads)
    items = {1: np.dtype("<u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4")}
    out = []
    for tidx, (n, touching, slabs, extents) in zip(
            itertools.product(*[range(g) for g in grid]), raw):
        meta = {"tile_idx": tidx, "n_local": int(n),
                "touching_ids": np.frombuffer(touching, dtype="<u4").astype(np.int64),
                "boundaries": {tuple(off): np.frombuffer(data, dtype=items[item])
                               .astype(items[item].newbyteorder("="), copy=False)
                               .reshape(fshape)
                               for off, fshape, item, data in slabs}}
        if extents is not None:
            areas, lo, hi = (np.frombuffer(b, dtype="<u8").astype(np.int64) for b in extents)
            meta["areas"] = areas
            meta["bbox_lo"] = lo.reshape(n + 1, ndim)
            meta["bbox_hi"] = hi.reshape(n + 1, ndim)
        out.append(meta)
    return out

def _tile_tables_python(tiles, grid, connectivity):
    """tile_tables on dyna's Python path: NumPy per tile pair, a union-find over pieces."""
    import itertools
    ndim = len(grid)
    at = {tuple(int(i) for i in t["tile_idx"]): k for k, t in enumerate(tiles)}
    if len(at) != len(tiles):
        raise ValueError("tile_tables: a tile given twice")
    touching = [np.asarray(t["touching_ids"], dtype=np.int64).reshape(-1) for t in tiles]
    piece_at = np.concatenate([[0], np.cumsum([len(t) for t in touching])]).astype(np.int64)
    parent = list(range(int(piece_at[-1])))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    directions = [d for d in _tile_neighbours(ndim, connectivity)
                  if next(v for v in d if v != 0) > 0]
    n_edges = 0
    for k, t in enumerate(tiles):
        idx = tuple(int(i) for i in t["tile_idx"])
        for d in directions:
            k2 = at.get(tuple(i + o for i, o in zip(idx, d)))
            if k2 is None:
                continue
            fa = t["boundaries"].get(d)
            fb = tiles[k2]["boundaries"].get(tuple(-v for v in d))
            if fa is None or fb is None:
                continue
            fa = np.atleast_1d(np.asarray(fa, dtype=np.int64))
            fb = np.atleast_1d(np.asarray(fb, dtype=np.int64))
            n_delta = sum(1 for v in d if v != 0)
            pairs = []
            for o in itertools.product((-1, 0, 1), repeat=ndim - n_delta):
                if sum(1 for v in o if v != 0) > connectivity - n_delta:
                    continue
                sa = tuple(slice(1, None) if v < 0 else slice(0, -1) if v > 0 else slice(None)
                           for v in o)
                sb = tuple(slice(0, -1) if v < 0 else slice(1, None) if v > 0 else slice(None)
                           for v in o)
                a, b = fa[sa] if o else fa, fb[sb] if o else fb
                both = (a != 0) & (b != 0)
                pairs.append(np.stack([a[both], b[both]], axis=-1))
            pairs = np.unique(np.concatenate(pairs), axis=0)
            n_edges += len(pairs)
            for x, y in pairs.tolist():
                ja = int(np.searchsorted(touching[k], x))
                jb = int(np.searchsorted(touching[k2], y))
                if (ja >= len(touching[k]) or touching[k][ja] != x
                        or jb >= len(touching[k2]) or touching[k2][jb] != y):
                    raise ValueError("tile_tables: a label on a face but not among the "
                                     "tile's touching labels")
                ra, rb = find(int(piece_at[k]) + ja), find(int(piece_at[k2]) + jb)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

    group_of, dense, spans, last = [], {}, [], []
    for k in range(len(tiles)):
        for i in range(int(piece_at[k]), int(piece_at[k + 1])):
            r = find(i)
            if r not in dense:
                dense[r] = len(dense) + 1
                spans.append(0)
                last.append(-1)
            g = dense[r]
            group_of.append(g)
            if last[g - 1] != k:
                last[g - 1] = k
                spans[g - 1] += 1
    n_groups = len(dense)
    n_interior = sum(int(t["n_local"]) - len(touching[k]) for k, t in enumerate(tiles))
    n_final = n_groups + n_interior
    dtype = np.dtype(np.int32 if n_final <= np.iinfo(np.int32).max else np.int64)
    group_of = np.asarray(group_of, dtype=dtype)
    tables, next_interior = {}, n_groups + 1
    for k, t in enumerate(tiles):
        n = int(t["n_local"])
        table = np.zeros(n + 1, dtype=dtype)
        table[touching[k]] = group_of[piece_at[k]:piece_at[k + 1]]
        interior = np.ones(n + 1, dtype=bool)
        interior[0] = False
        interior[touching[k]] = False
        m = int(np.count_nonzero(interior))
        table[interior] = np.arange(next_interior, next_interior + m, dtype=dtype)
        next_interior += m
        tables[tuple(int(i) for i in t["tile_idx"])] = table
    info = {"dtype": dtype.name, "n_groups": n_groups, "n_edges": n_edges,
            "n_interior": n_interior, "n_pieces": int(piece_at[-1]), "n_final": n_final,
            "groups_single": sum(1 for s in spans if s == 1),
            "groups_crossing": sum(1 for s in spans if s >= 2),
            "groups_crossing_gt3": sum(1 for s in spans if s > 3),
            "max_span": max(spans, default=0)}
    return tables, info


def tile_tables(tiles, grid_shape, connectivity=1, max_threads=None):
    """tilewise-ccl's reconciliation: every tile's table from :func:`tile_metadata`.

    ``tiles``: the dicts :func:`tile_metadata` gives (``tile_idx``, ``n_local``,
    ``touching_ids``, ``boundaries``; any order, each tile once) for a grid of
    ``grid_shape`` tiles labeled with ``connectivity``. Two tiles' labels that touch
    across their shared face (or edge or corner, as ``connectivity`` allows) belong to one
    object. Returns ``(tables, info)``:

    - ``tables``: tile index -> its table, ``n_local + 1`` ids with the background's 0
      first, for :func:`label_tiles`. Objects that touch a neighbouring tile's face are
      numbered from 1 where one of their labels first appears (tiles in the order given,
      each tile's touching labels ascending); then each tile's other labels in turn,
      ascending. int32 when every id fits, else int64.
    - ``info``: ``dtype``; ``n_groups`` (objects on a face toward a neighbouring tile),
      ``n_edges`` (distinct pairs of touching labels), ``n_interior`` (labels on no such
      face), ``n_pieces`` (labels on such a face), ``n_final`` (objects);
      ``groups_single`` / ``groups_crossing`` / ``groups_crossing_gt3``: objects of the
      first kind in 1 tile / in 2 or more / in more than 3; ``max_span``: the most tiles
      one of them spans.

    dyna's native engine computes it without the GIL (Workplan WP17, task CC4) when it
    is installed. ``max_threads``: tile pairs compared at once (default 1)."""
    grid = tuple(int(g) for g in grid_shape)
    if not 1 <= int(connectivity) <= len(grid):
        raise ValueError(f"tile_tables: connectivity {connectivity} for {len(grid)} "
                         f"dimensions: 1 to {len(grid)}")
    threads = max(1, int(max_threads or 1))
    from .. import _engine
    eng = _engine.engine()
    if eng is None or not hasattr(eng, "tile_tables"):
        return _tile_tables_python(list(tiles), grid, int(connectivity))
    tiles = list(tiles)
    # each face flat, its shape apart (a corner's face is 0-d, which the buffer protocol
    # does not hand over)
    raw = [(list(t["tile_idx"]), int(t["n_local"]),
            np.ascontiguousarray(t["touching_ids"]).reshape(-1),
            [(off, np.shape(face), np.ascontiguousarray(face).reshape(-1))
             for off, face in t["boundaries"].items()])
           for t in tiles]
    try:
        values, offsets, info = eng.tile_tables(raw, list(grid), int(connectivity), threads)
    except eng.ReadError as e:
        raise ValueError(f"tile_tables: {e}") from None
    flat = np.frombuffer(values, dtype=info["dtype"])
    tables = {tuple(int(i) for i in t["tile_idx"]):
              flat[o:o + int(t["n_local"]) + 1] for t, o in zip(tiles, offsets)}
    return tables, info


__all__ = [
    "MapOverlapTransform", "map_overlap", "label_tiles", "tile_metadata", "tile_tables",
    "gaussian_filter", "uniform_filter", "median_filter", "rank_filter", "percentile_filter",
    "minimum_filter", "maximum_filter", "grey_erosion", "grey_dilation",
    "convolve", "correlate",
    "laplace", "gaussian_laplace", "gaussian_gradient_magnitude",
]
