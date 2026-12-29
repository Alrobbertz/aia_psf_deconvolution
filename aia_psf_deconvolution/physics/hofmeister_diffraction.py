"""Diffraction part of the Hofmeister et al. (2025) AIA PSFs, and the full build.

Based in part on code by Stefan Hofmeister (line sampling, effective
wavelengths, focal magnification, angle convention, grid layout). If you use it
in scientific publications, please cite Hofmeister et al. (2025), ApJS 278, 8,
doi:10.3847/1538-4365/adbaed.

The pattern is ``entrance * focal`` (``*`` is convolution):

- Each mesh direction gives a 1-D pattern, sampled finely and laid along a line
  through the centre of a grid with 3 x 3 sub-pixels per detector pixel.
  ``cos(alpha)`` moves along rows (array axis 0), ``sin(alpha)`` along columns.
- One mesh is the convolution of its two lines. ``entrance`` is the average of
  the two entrance meshes; ``focal`` is the focal-plane mesh.
- The result is cropped and summed back to detector pixels.

Building those 2-D sub-pixel grids at 8192 would take about 7 GB each, so they
are never built. A sub-pixel sits at one of 9 positions inside its detector
pixel. The entrance pattern is kept as 9 detector-grid images (one per
position), ``focal`` as 9 matching detector-grid kernels, and the result is the
sum of the 9 convolutions. This is the same sum, only reordered.

Table 2 of the paper gives the mesh angles, pitches, wire widths, diffracted
fractions D, and their 1-sigma values. D is not used as a weight: the split
between centre and arms follows from the wire widths. D is kept as a check.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
from numba import njit, prange
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import gaussian_filter

from .grigis_2012 import GRIGIS_CORE_SIGMA_PX
from .hofmeister_psf_model import (
    PSF_SHAPE,
    SUPERSAMPLING,
    TAIL_PARAMETERS,
    FineGrid,
    TailParameters,
    assemble_psf,
    diffuse_tail,
)

N_ILLUMINATED_WIRES = 550
PLATE_SCALE_RAD_PER_PX = 0.6 * 1.0 / 3600.0 / 180.0 * np.pi
# Angle scale of the focal-plane mesh. The paper prints the reciprocal, 0.0232.
FOCAL_MAGNIFICATION = 43.13
# Reproduces the released files. The reference script's psf() defaults to 11.
SAMPLES_PER_MINOR_PEAK = 21
# Sample spacing is computed in blocks of this many samples (affects rounding).
SAMPLE_BLOCK = 1e8 / 8
PIECE_SAMPLES = 1 << 20  # unit of parallel work when sampling a line
CoreMode = Literal["point", "grigis"]


@dataclass(frozen=True)
class MeshDirection:
    """One 1-D grating pattern: angle, pitch, and wire width, each with 1 sigma."""

    alpha_deg: float
    alpha_sigma_deg: float
    pitch_um: float
    pitch_sigma_um: float
    width_um: float
    width_sigma_um: float


@dataclass(frozen=True)
class EntranceMesh:
    horizontal: MeshDirection
    vertical: MeshDirection


@dataclass(frozen=True)
class ChannelDiffraction:
    wavelength_angstrom: int
    telescope: int
    # Wavelength of the light that dominates the channel; used for the patterns.
    effective_wavelength_nm: float
    diffracted_percent: float
    diffracted_sigma_percent: float
    entrance_mesh_1: EntranceMesh
    entrance_mesh_2: EntranceMesh


FOCAL_HORIZONTAL = MeshDirection(45.0, 0.0, 362.9, 5.2, 34.3, 4.0)
FOCAL_VERTICAL = MeshDirection(135.0, 0.0, 362.9, 5.2, 34.3, 4.0)


def _direction(
    alpha: float,
    alpha_s: float,
    pitch: float,
    pitch_s: float,
    width: float,
    width_s: float,
) -> MeshDirection:
    return MeshDirection(alpha, alpha_s, pitch, pitch_s, width, width_s)


# Table 2, grouped by telescope. Entries are (horizontal, vertical) per mesh.
_TELESCOPE_MESHES: dict[int, tuple[EntranceMesh, EntranceMesh]] = {
    1: (
        EntranceMesh(
            _direction(39.65, 0.01, 362.7, 0.2, 33.38, 0.06),
            _direction(129.65, 0.03, 362.5, 0.2, 34.79, 0.05),
        ),
        EntranceMesh(
            _direction(49.97, 0.03, 362.5, 0.2, 31.05, 0.05),
            _direction(140.00, 0.02, 362.4, 0.3, 32.39, 0.05),
        ),
    ),
    2: (
        EntranceMesh(
            _direction(40.12, 0.03, 362.3, 0.2, 34.15, 0.05),
            _direction(130.11, 0.03, 362.8, 0.4, 34.67, 0.12),
        ),
        EntranceMesh(
            _direction(50.39, 0.09, 362.6, 0.6, 32.42, 0.05),
            _direction(140.35, 0.08, 362.7, 0.4, 33.75, 0.23),
        ),
    ),
    3: (
        EntranceMesh(
            _direction(40.02, 0.07, 362.0, 0.3, 33.41, 0.30),
            _direction(130.05, 0.05, 362.4, 0.8, 32.84, 0.18),
        ),
        EntranceMesh(
            _direction(50.33, 0.14, 360.7, 0.5, 32.49, 0.22),
            _direction(140.23, 0.05, 362.1, 0.9, 32.87, 0.50),
        ),
    ),
    4: (
        EntranceMesh(
            _direction(40.19, 0.03, 362.5, 0.4, 32.59, 0.14),
            _direction(130.12, 0.03, 362.4, 0.4, 31.40, 0.05),
        ),
        EntranceMesh(
            _direction(50.07, 0.04, 362.7, 0.2, 31.79, 0.20),
            _direction(139.93, 0.04, 362.2, 0.4, 32.78, 0.11),
        ),
    ),
}

# wavelength -> (telescope, effective wavelength nm, diffracted percent, 1 sigma)
_CHANNEL_SUMMARY: dict[int, tuple[int, float, float, float]] = {
    94: (4, 9.396, 24.34, 0.02),
    131: (1, 12.875, 27.19, 0.01),
    171: (3, 17.107, 29.96, 0.09),
    193: (2, 19.203, 30.33, 0.04),
    211: (2, 21.132, 30.40, 0.04),
    304: (4, 30.378, 30.08, 0.03),
    335: (1, 33.541, 33.24, 0.02),
}

DIFFRACTION_CHANNELS: dict[int, ChannelDiffraction] = {
    wavelength: ChannelDiffraction(
        wavelength_angstrom=wavelength,
        telescope=telescope,
        effective_wavelength_nm=effective,
        diffracted_percent=diffracted,
        diffracted_sigma_percent=sigma,
        entrance_mesh_1=_TELESCOPE_MESHES[telescope][0],
        entrance_mesh_2=_TELESCOPE_MESHES[telescope][1],
    )
    for wavelength, (telescope, effective, diffracted, sigma) in (
        _CHANNEL_SUMMARY.items()
    )
}


class LinePattern(NamedTuple):
    """Occupied sub-pixels of one 1-D pattern on the wider grid; unit sum."""

    rows: np.ndarray
    cols: np.ndarray
    weights: np.ndarray


def slit_width_um(direction: MeshDirection) -> float:
    """Slit width: the open window between wires, ``pitch - wire width``."""
    return direction.pitch_um - direction.width_um


@njit(cache=True)
def _intensity(x_rad: float, wavelength: float, pitch: float, window: float) -> float:
    """Single-slit envelope times the N-wire grating factor (unnormalized)."""
    a1 = np.sin(x_rad) / wavelength
    a2 = window * a1
    envelope = 1.0 if a2 == 0.0 else np.sin(np.pi * a2) / (np.pi * a2)
    b2 = np.pi * pitch * a1
    if abs(b2) < 1e-5:
        return (envelope * N_ILLUMINATED_WIRES) ** 2
    return (envelope * np.sin(N_ILLUMINATED_WIRES * b2) / np.sin(b2)) ** 2


@njit(cache=True)
def _intensity_array(
    x_rad: np.ndarray, wavelength: float, pitch: float, window: float
) -> np.ndarray:
    out = np.empty(x_rad.size)
    for i in range(x_rad.size):
        out[i] = _intensity(x_rad[i], wavelength, pitch, window)
    return out


def mesh_intensity(
    theta_rad: np.ndarray, wavelength_nm: float, direction: MeshDirection
) -> np.ndarray:
    """Intensity of one mesh direction at angles ``theta_rad`` from the centre."""
    theta = np.asarray(theta_rad, dtype=np.float64)
    return _intensity_array(
        theta.ravel(),
        wavelength_nm / 1000.0,
        direction.pitch_um,
        slit_width_um(direction),
    ).reshape(theta.shape)


@njit(parallel=True, cache=True)
def _sample_pieces(
    first: np.ndarray,
    delta: np.ndarray,
    k_begin: np.ndarray,
    k_end: np.ndarray,
    cos_a: float,
    sin_a: float,
    half: int,
    width: int,
    magnification: float,
    wavelength: float,
    pitch: float,
    window: float,
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    used: np.ndarray,
) -> None:
    """Sum the sample intensities falling in each sub-pixel, piece by piece."""
    for piece in prange(first.size):
        count = 0
        for k in range(k_begin[piece], k_end[piece]):
            x = first[piece] + k * delta[piece]  # detector pixels
            row = int(np.rint(cos_a * x * SUPERSAMPLING)) + half
            col = int(np.rint(sin_a * x * SUPERSAMPLING)) + half
            if row < 0 or row >= width or col < 0 or col >= width:
                continue
            value = _intensity(
                x * PLATE_SCALE_RAD_PER_PX * magnification, wavelength, pitch, window
            )
            if (
                count
                and rows[piece, count - 1] == row
                and cols[piece, count - 1] == col
            ):
                values[piece, count - 1] += value
            else:
                rows[piece, count] = row
                cols[piece, count] = col
                values[piece, count] = value
                count += 1
        used[piece] = count


def line_pattern(
    wavelength_nm: float,
    direction: MeshDirection,
    size: int,
    magnification: float = 1.0,
    roll_deg: float = 0.0,
) -> LinePattern:
    """Sample one 1-D pattern along its mesh direction on the sub-pixel grid.

    The samples are dense enough to resolve the fine peaks between grating
    orders: ``SAMPLES_PER_MINOR_PEAK`` per peak spacing.
    """
    grid = FineGrid(size)
    wavelength = wavelength_nm / 1000.0  # um, like pitch and width
    pitch = direction.pitch_um
    main_spacing = np.arcsin(wavelength / pitch) / PLATE_SCALE_RAD_PER_PX
    minor_spacing = main_spacing / (N_ILLUMINATED_WIRES - 1)
    per_pixel = int(np.ceil(SAMPLES_PER_MINOR_PEAK * (1.0 / minor_spacing)))

    length = np.sqrt(2) * grid.width
    x_start, x_end = -length // 2, length // 2
    x_step = 1.0 / magnification / per_pixel
    pieces: list[tuple[float, float, int, int]] = []
    for x in np.arange(x_start, x_end, x_step * SAMPLE_BLOCK):
        x_stop = min(x + SAMPLE_BLOCK * x_step, x_end)
        count = int(np.ceil((x_stop - x) / x_step))
        spacing = (x + x_step) - x
        pieces += [
            (x, spacing, k, min(k + PIECE_SAMPLES, count))
            for k in range(0, count, PIECE_SAMPLES)
        ]
    first, delta, k_begin, k_end = (np.array(column) for column in zip(*pieces))

    angle = (direction.alpha_deg + roll_deg) / 180.0 * np.pi
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    cells_per_sample = (abs(cos_a) + abs(sin_a)) * SUPERSAMPLING * delta.max()
    capacity = int(np.ceil(cells_per_sample * PIECE_SAMPLES)) + 8
    rows = np.empty((first.size, capacity), dtype=np.int64)
    cols = np.empty((first.size, capacity), dtype=np.int64)
    values = np.empty((first.size, capacity))
    used = np.zeros(first.size, dtype=np.int64)
    _sample_pieces(
        first,
        delta,
        k_begin,
        k_end,
        cos_a,
        sin_a,
        grid.width // 2,
        grid.width,
        float(magnification),
        wavelength,
        pitch,
        slit_width_um(direction),
        rows,
        cols,
        values,
        used,
    )

    filled = np.arange(capacity)[None, :] < used[:, None]
    cells, inverse = np.unique(
        rows[filled] * grid.width + cols[filled], return_inverse=True
    )
    weights = np.bincount(inverse, weights=values[filled])
    return LinePattern(cells // grid.width, cells % grid.width, weights / weights.sum())


def _by_position(line: LinePattern) -> tuple[np.ndarray, ...]:
    """Line points sorted by position inside their pixel, with the 9 offsets."""
    position = SUPERSAMPLING * (line.rows % SUPERSAMPLING) + line.cols % SUPERSAMPLING
    order = np.argsort(position, kind="stable")
    offsets = np.searchsorted(position[order], np.arange(SUPERSAMPLING**2 + 1))
    return line.rows[order], line.cols[order], line.weights[order], offsets


@njit(parallel=True, cache=True)
def _pair_parts(
    rows_a: np.ndarray,
    cols_a: np.ndarray,
    w_a: np.ndarray,
    rows_b: np.ndarray,
    cols_b: np.ndarray,
    w_b: np.ndarray,
    centre: int,
    width: int,
) -> np.ndarray:
    parts = np.zeros(w_a.size)
    for a in prange(w_a.size):
        for b in range(w_b.size):
            i = rows_a[a] + rows_b[b] - centre
            j = cols_a[a] + cols_b[b] - centre
            if 0 <= i < width and 0 <= j < width:
                parts[a] += w_a[a] * w_b[b]
    return parts


def _pair_total(
    first: LinePattern, second: LinePattern, centre: int, width: int
) -> float:
    """Sum of the convolution of two lines inside the grid."""
    return float(np.sum(_pair_parts(*first, *second, centre, width)))


@njit(parallel=True, cache=True)
def _add_entrance(
    images: np.ndarray,
    rows_a: np.ndarray,
    cols_a: np.ndarray,
    w_a: np.ndarray,
    off_a: np.ndarray,
    rows_b: np.ndarray,
    cols_b: np.ndarray,
    w_b: np.ndarray,
    off_b: np.ndarray,
    centre: int,
    width: int,
    scale: float,
) -> None:
    """Add line_a * line_b into 9 images, one per position inside a pixel."""
    for phase in prange(9):  # each thread writes its own image
        p0, p1 = phase // 3, phase % 3
        for group_a in range(9):
            # the only group of b whose sum with group_a lands at (p0, p1)
            group_b = 3 * ((p0 + centre - group_a // 3) % 3) + (
                (p1 + centre - group_a % 3) % 3
            )
            for a in range(off_a[group_a], off_a[group_a + 1]):
                for b in range(off_b[group_b], off_b[group_b + 1]):
                    i = rows_a[a] + rows_b[b] - centre
                    j = cols_a[a] + cols_b[b] - centre
                    if 0 <= i < width and 0 <= j < width:
                        images[phase, i // 3, j // 3] += scale * w_a[a] * w_b[b]


@njit(parallel=True, cache=True)
def _add_focal(
    kernels: np.ndarray,
    rows_a: np.ndarray,
    cols_a: np.ndarray,
    w_a: np.ndarray,
    rows_b: np.ndarray,
    cols_b: np.ndarray,
    w_b: np.ndarray,
    centre: int,
    width: int,
    start: int,
    lowest: int,
) -> None:
    """Add line_a * line_b into the 9 kernels that pair with the 9 images."""
    for phase in prange(9):
        shift0 = phase // 3 - centre - start
        shift1 = phase % 3 - centre - start
        for a in range(w_a.size):
            for b in range(w_b.size):
                i = rows_a[a] + rows_b[b] - centre
                j = cols_a[a] + cols_b[b] - centre
                if 0 <= i < width and 0 <= j < width:
                    kernels[
                        phase, (i + shift0) // 3 - lowest, (j + shift1) // 3 - lowest
                    ] += w_a[a] * w_b[b]


@njit(cache=True)
def _add_detector(
    image: np.ndarray,
    rows_a: np.ndarray,
    cols_a: np.ndarray,
    w_a: np.ndarray,
    rows_b: np.ndarray,
    cols_b: np.ndarray,
    w_b: np.ndarray,
    centre: int,
    start: int,
) -> None:
    limit = 3 * image.shape[0]
    for a in range(w_a.size):
        for b in range(w_b.size):
            i = rows_a[a] + rows_b[b] - centre - start
            j = cols_a[a] + cols_b[b] - centre - start
            if 0 <= i < limit and 0 <= j < limit:
                image[i // 3, j // 3] += w_a[a] * w_b[b]


def crossed_lines_image(
    first: LinePattern, second: LinePattern, size: int
) -> np.ndarray:
    """One mesh pattern (the convolution of its two lines) on detector pixels.

    For display and tests. It is cropped like the PSF, so its sum is below 1
    by the light that falls outside.
    """
    grid = FineGrid(size)
    total = _pair_total(first, second, grid.centre, grid.width)
    image = np.zeros((size, size))
    _add_detector(image, *first, *second, grid.centre, grid.start)
    return image / total


def _record(channel: int | ChannelDiffraction) -> ChannelDiffraction:
    if isinstance(channel, ChannelDiffraction):
        return channel
    return DIFFRACTION_CHANNELS[int(channel)]


def render_diffraction(
    channel: int | ChannelDiffraction,
    size: int = PSF_SHAPE[0],
    *,
    core: CoreMode = "point",
    roll_deg: float = 0.0,
    entrance_width_um: float | None = None,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """Entrance pattern convolved with the focal pattern, on detector pixels.

    The result is neither clipped nor renormalized: its sum is below 1 by the
    light that falls outside the grid. ``assemble_psf`` expects it this way.

    Parameters
    ----------
    channel : int or ChannelDiffraction
        Wavelength in Angstroms, or a (possibly perturbed) channel record.
    size : int
        PSF width in detector pixels (multiple of 8).
    core : {"point", "grigis"}
        ``"grigis"`` also blurs the pattern with a Gaussian of width
        ``GRIGIS_CORE_SIGMA_PX`` (Grigis 2012, Table 3).
    roll_deg : float
        CCD roll added to every mesh angle.
    entrance_width_um : float, optional
        One wire width for all entrance mesh directions.
    scratch_dir : Path, optional
        Where the temporary working arrays go (about 15 GB at 8192). They are
        deleted on return. Default: the system temporary directory.
    """
    if core not in ("point", "grigis"):
        raise ValueError(f"Unknown core mode: {core!r}")
    record = _record(channel)
    wavelength_nm = record.effective_wavelength_nm
    grid = FineGrid(size)

    def line(direction: MeshDirection, magnification: float = 1.0) -> LinePattern:
        return line_pattern(wavelength_nm, direction, size, magnification, roll_deg)

    entrance = []
    for mesh in (record.entrance_mesh_1, record.entrance_mesh_2):
        directions = (mesh.horizontal, mesh.vertical)
        if entrance_width_um is not None:
            directions = tuple(
                replace(d, width_um=entrance_width_um) for d in directions
            )
        entrance.append(tuple(line(d) for d in directions))
    focal = [line(d, FOCAL_MAGNIFICATION) for d in (FOCAL_HORIZONTAL, FOCAL_VERTICAL)]

    # Offsets (in detector pixels) reached by the focal pattern after the crop.
    lowest = (-grid.centre - grid.start) // 3
    highest = (grid.width - 1 + 2 - grid.centre - grid.start) // 3
    fft = next_fast_len(
        max(size - lowest, grid.pixels + highest, highest - lowest + 1), real=True
    )
    shape = (fft, fft)

    with tempfile.TemporaryDirectory(dir=scratch_dir) as tmp:
        work = Path(tmp)

        images = np.zeros((9, grid.pixels, grid.pixels))
        for first, second in entrance:
            total = _pair_total(first, second, grid.centre, grid.width)
            _add_entrance(
                images,
                *_by_position(first),
                *_by_position(second),
                grid.centre,
                grid.width,
                0.5 / total,  # the two meshes count equally
            )
        for phase in range(9):
            np.save(work / f"entrance_{phase}.npy", images[phase])
        del images

        span = highest - lowest + 1
        kernels = np.zeros((9, span, span))
        _add_focal(
            kernels, *focal[0], *focal[1], grid.centre, grid.width, grid.start, lowest
        )
        total = _pair_total(*focal, grid.centre, grid.width)
        for phase in range(9):
            kernels[phase] /= total
            np.save(work / f"focal_{phase}.npy", kernels[phase])
        del kernels

        out = np.zeros((size, size))
        window = slice(-lowest, -lowest + size)
        for phase in range(9):
            spectrum = rfft2(
                np.load(work / f"entrance_{phase}.npy"), s=shape, workers=-1
            )
            spectrum *= rfft2(np.load(work / f"focal_{phase}.npy"), s=shape, workers=-1)
            full = irfft2(spectrum, s=shape, workers=-1, overwrite_x=True)
            del spectrum
            out += full[window, window]
            del full

    if core == "grigis":
        out = gaussian_filter(
            out,
            sigma=GRIGIS_CORE_SIGMA_PX[record.wavelength_angstrom],
            mode="constant",
        )
    return out


def build_channel_psf(
    channel: int | ChannelDiffraction,
    size: int = PSF_SHAPE[0],
    *,
    tail: TailParameters | None = None,
    core: CoreMode = "point",
    roll_deg: float = 0.0,
    entrance_width_um: float | None = None,
    scratch_dir: Path | None = None,
) -> np.ndarray:
    """Full PSF: diffraction and diffuse tail, ``size`` x ``size``, unit sum.

    Pass a channel record and ``tail`` to build perturbed versions. The other
    arguments are those of ``render_diffraction``.
    """
    record = _record(channel)
    params = TAIL_PARAMETERS[record.wavelength_angstrom] if tail is None else tail
    diffraction = render_diffraction(
        record,
        size,
        core=core,
        roll_deg=roll_deg,
        entrance_width_um=entrance_width_um,
        scratch_dir=scratch_dir,
    )
    tail_image, scattered = diffuse_tail(size, params.a, params.c, params.d, params.f)
    return assemble_psf(diffraction, tail_image, scattered)


def _order_px(wavelength_angstrom: int, direction: MeshDirection, order: int) -> float:
    wavelength_um = _record(wavelength_angstrom).effective_wavelength_nm / 1000.0
    return (
        math.asin(order * wavelength_um / direction.pitch_um) / PLATE_SCALE_RAD_PER_PX
    )


def first_order_px(wavelength_angstrom: int, mesh_direction: MeshDirection) -> float:
    """Distance in px from the center to the first grating order along a direction."""
    return _order_px(wavelength_angstrom, mesh_direction, 1)


def predicted_order_px(
    wavelength_angstrom: int, mesh_direction: MeshDirection, orders: int = 3
) -> list[float]:
    """Physical grating-equation positions ``asin(n lambda / d) / s`` for n = 1..orders."""
    return [
        _order_px(wavelength_angstrom, mesh_direction, order)
        for order in range(1, orders + 1)
    ]
