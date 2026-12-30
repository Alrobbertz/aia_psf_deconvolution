"""
Record reference PSF arrays from Stefan Hofmeister's script on a small grid.

The script file is run as written (not copied into this package) and its output
is saved to ``tests/psf_answer_key.npz``. The tests compare our build
against these arrays. Re-run only if the reference script changes.

Usage, from the repository root::

    python scripts/make_psf_answer_key.py ../Docs/derive_psf_function.py

Only run this on a script you trust: its functions are executed.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import io
from pathlib import Path

import numpy as np
import scipy.fft

SIZE = 128
# passed to the script's psf(), whose own default (11) is not the released setting
SAMPLES_PER_MINOR_PEAK = 21
CHANNELS = (94, 131, 171, 193, 211, 304, 335)
OUTPUT = Path(__file__).resolve().parents[1] / "tests" / "psf_answer_key.npz"
FUNCTIONS = (
    "filter_mesh_parameters",
    "psf",
    "derive_diffraction_pattern",
    "derive_gaussian_core",
    "double_lorentzian",
    "convolve_image",
    "pad_img",
)


def insert_psf_weights(psf, x_pos, y_pos, weights):
    """NumPy stand-in for the reference script's numba loop."""
    np.add.at(psf, (x_pos, y_pos), weights)
    return psf


def load_reference(source: Path) -> dict:
    """Load only the needed functions, so plotting and GPU imports are skipped."""
    tree = ast.parse(source.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS
    ]
    for node in nodes:
        node.decorator_list = []
    namespace: dict = {"HAS_CUPY": False, "np": np, "scipy": scipy}
    exec(compile(ast.Module(nodes, []), str(source), "exec"), namespace)
    namespace["insert_psf_weights"] = insert_psf_weights
    return namespace


def run_channel(source: Path, channel: int, size: int) -> dict[str, np.ndarray]:
    namespace = load_reference(source)
    logs: dict[str, list] = {"double_lorentzian": [], "convolve_image": []}
    for name, log in logs.items():
        original = namespace[name]

        def recording(*args, _original=original, _log=log, **kwargs):
            _log.append(_original(*args, **kwargs))
            return _log[-1]

        namespace[name] = recording

    with contextlib.redirect_stdout(io.StringIO()), np.errstate(divide="ignore"):
        psf = namespace["psf"](
            channel,
            use_gpu=False,
            replace_grid_parameters={"size": [size, size]},
            superres_1d=SAMPLES_PER_MINOR_PEAK,
            cpu_workers=-1,
        )

    start = 3 * ((size // 4) // 2) - 1
    crop = slice(start, start + 3 * size)

    def crop_rebin(fine: np.ndarray) -> np.ndarray:
        return fine[crop, crop].reshape(size, 3, size, 3).sum(axis=(1, 3))

    tail = logs["double_lorentzian"][0]
    return {
        f"psf_{channel}": psf,
        # the last convolution is entrance with focal (the core blur is off)
        f"diffraction_{channel}": crop_rebin(logs["convolve_image"][-1]),
        f"tail_{channel}": crop_rebin(tail),
        f"scattered_{channel}": np.float64(tail.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="path to derive_psf_function.py")
    source = parser.parse_args().source.resolve()

    arrays: dict[str, np.ndarray] = {
        "size": np.int64(SIZE),
        "samples_per_minor_peak": np.int64(SAMPLES_PER_MINOR_PEAK),
        "source_sha256": np.str_(hashlib.sha256(source.read_bytes()).hexdigest()),
    }
    for number, channel in enumerate(CHANNELS, 1):
        print(f"[{number}/{len(CHANNELS)}] {channel} A", flush=True)
        arrays.update(run_channel(source, channel, SIZE))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT, **arrays)
    print(f"written -> {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
