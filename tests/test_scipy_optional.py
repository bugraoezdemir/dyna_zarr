"""scipy is the [filters] extra, not a dependency (Workplan DEP2).

Each check runs in a fresh interpreter in which ``import scipy`` fails, as in an install
without the extra: dyna-zarr imports, reads, computes and writes, and only the
operations that need scipy (the named filters, label_tiles) raise, when they are asked
for, with an ImportError that names the extra.
"""

import subprocess
import sys
import textwrap

import pytest

# Blocks scipy as a missing package: sys.modules[name] = None makes every
# ``import scipy`` / ``import scipy.ndimage`` raise ImportError.
_NO_SCIPY = "import sys; sys.modules['scipy'] = None; sys.modules['scipy.ndimage'] = None\n"


def _run(body, tmp_path):
    code = _NO_SCIPY + textwrap.dedent(body)
    proc = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc.stdout


def test_core_runs_without_scipy(tmp_path):
    out = _run("""
        import numpy as np
        import dyna_zarr
        from dyna_zarr import from_array, io, operations as ops

        x = np.arange(4 * 64 * 96, dtype=np.uint16).reshape(4, 64, 96)
        lazy = from_array(x, chunks=(1, 32, 32))
        result = ops.clip(lazy * 2, 0, 5000).astype(np.uint16)
        io.write(result, "out.zarr", zarr_format=3)
        back = io.read("out.zarr")
        assert np.array_equal(back.compute(), np.clip(x * 2, 0, 5000).astype(np.uint16))

        down = ops.coarsen(back, (1, 2, 2), method="mean").compute()
        assert down.shape == (4, 32, 48)

        # a neighbourhood operation with the caller's own function needs no scipy
        same = ops.map_overlap(lazy, lambda b: b, depth=1).compute()
        assert np.array_equal(same, x)

        assert sys.modules.get("scipy") is None, "something imported scipy"
        print("ok")
    """, tmp_path)
    assert out.strip().endswith("ok")


@pytest.mark.parametrize("call", [
    "ops.gaussian_filter(lazy, sigma=1)",
    "ops.median_filter(lazy, size=3)",
    "ops.uniform_filter(lazy, size=3)",
    "ops.laplace(lazy)",
    "ops.convolve(lazy, np.ones((1, 3, 3)))",
    "ops.label_tiles(lazy > 0, {}, (1, 32, 32))",
])
def test_filters_name_the_extra(call, tmp_path):
    out = _run(f"""
        import numpy as np
        from dyna_zarr import from_array, operations as ops

        lazy = from_array(np.zeros((2, 64, 64), dtype=np.float32), chunks=(1, 32, 32))
        try:
            {call}
        except ImportError as exc:
            assert 'pip install "dyna-zarr[filters]"' in str(exc), str(exc)
            print("raised:", exc)
        else:
            raise AssertionError("no ImportError without scipy")
    """, tmp_path)
    assert "raised:" in out
