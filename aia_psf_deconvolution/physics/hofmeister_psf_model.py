"""Diffuse-scattering tail and assembly of the Hofmeister et al. (2025) AIA PSFs.

Based in part on code by Stefan Hofmeister (tail sampling, grid layout, crop,
and assembly order). If you use it in scientific publications, please cite
Hofmeister et al. (2025), ApJS 278, 8, doi:10.3847/1538-4365/adbaed.

- a, c, d, f: the values in his code, which round Table 5 differently for 131 A
  (f), 304 A (f), and 335 A (a). The 1-sigma values and scattered fractions are
  Table 5. The parenthetical digits there are in the last place, e.g.
  ``2.33(9)`` is 2.33 +/- 0.09.
- b = e = 0: stated (the revised fit uses two power laws).
- Grid: the PSF is built on a grid 25% wider than the final one, with 3 x 3
  sub-pixels per detector pixel, then cropped and summed back to detector
  pixels.
- Tail: evaluated at each sub-pixel, divided by 9, with the centre 3 x 3 block
  (the centre detector pixel) set to zero.
- Assembly: ``(1 - S) * diffraction + tail``, with S the tail summed over the
  whole wider grid; negatives are then clipped and the result renormalized.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

PSF_SHAPE: tuple[int, int] = (8192, 8192)
PSF_CENTER: tuple[int, int] = (PSF_SHAPE[0] // 2, PSF_SHAPE[1] // 2)
SUPERSAMPLING = 3


@dataclass(frozen=True)
class FineGrid:
    """Sub-pixel build grid for a ``size`` x ``size`` PSF.

    The PSF centre lands on detector pixel ``size // 2``.
    """

    size: int

    def __post_init__(self) -> None:
        if self.size < 8 or self.size % 8:
            raise ValueError(f"PSF size must be a multiple of 8, got {self.size}")

    @property
    def over(self) -> int:
        """Extra width in detector pixels (25%)."""
        return self.size // 4

    @property
    def pixels(self) -> int:
        """Width of the wider grid in detector pixels."""
        return self.size + self.over

    @property
    def width(self) -> int:
        """Width of the wider grid in sub-pixels."""
        return SUPERSAMPLING * self.pixels

    @property
    def centre(self) -> int:
        """Sub-pixel index of the PSF centre on the wider grid."""
        return self.width // 2

    @property
    def start(self) -> int:
        """First sub-pixel kept by the crop."""
        return SUPERSAMPLING * (self.over // 2) - 1


@dataclass(frozen=True)
class TailParameters:
    """Power-law tail, ``a * r**-c + d * r**-f`` with b = e = 0."""

    wavelength_angstrom: int
    a: float
    a_sigma: float
    c: float
    c_sigma: float
    d: float
    d_sigma: float
    f: float
    f_sigma: float
    scattered_percent: float
    scattered_sigma_percent: float


# Revised Hofmeister et al. (2025) AIA PSF diffuse tail parameters, Eq. 8, Table 5.
TAIL_PARAMETERS: dict[int, TailParameters] = {
    171: TailParameters(
        171, 3.65e-3, 1.27e-3, 2.33, 0.09, 2.09e-6, 3.29e-6, 0.96, 0.12, 15.5, 1.8
    ),
    # f: 0.935 in the code, 0.94 in Table 5
    131: TailParameters(
        131, 1.47e-2, 0.50e-2, 2.49, 0.10, 2.56e-6, 3.60e-6, 0.935, 0.21, 34.4, 6.0
    ),
    # a: 1.69e-2 in the code, 1.70e-2 in Table 5
    335: TailParameters(
        335, 1.69e-2, 0.58e-2, 2.47, 0.13, 5.06e-6, 4.10e-6, 1.13, 0.36, 32.5, 9.6
    ),
    193: TailParameters(
        193, 1.05e-2, 0.28e-2, 2.35, 0.07, 2.85e-6, 2.76e-6, 1.03, 0.12, 26.9, 3.3
    ),
    211: TailParameters(
        211, 5.90e-3, 2.25e-3, 2.27, 0.08, 8.60e-6, 3.41e-6, 1.22, 0.13, 18.9, 3.1
    ),
    94: TailParameters(
        94, 5.62e-3, 2.89e-3, 2.32, 0.07, 5.06e-6, 1.45e-6, 1.04, 0.18, 23.1, 4.8
    ),
    # f: 1.14 in the code, 1.15 in Table 5
    304: TailParameters(
        304, 3.16e-3, 0.93e-3, 2.22, 0.06, 1.93e-6, 3.91e-6, 1.14, 0.29, 10.3, 1.5
    ),
}


@njit(cache=True)
def _tail_value(dy: int, dx: int, a: float, c: float, d: float, f: float) -> float:
    """Tail weight of the sub-pixel ``(dy, dx)`` sub-pixels from the centre."""
    if -1 <= dy <= 1 and -1 <= dx <= 1:
        return 0.0
    y = dy / SUPERSAMPLING
    x = dx / SUPERSAMPLING
    r = np.sqrt(x * x + y * y)
    return (a / r**c + d / r**f) / SUPERSAMPLING**2


@njit(parallel=True, cache=True)
def _binned_tail(
    size: int, offset: int, a: float, c: float, d: float, f: float
) -> np.ndarray:
    """Cropped tail summed into detector pixels; ``offset`` is start - centre."""
    out = np.zeros((size, size))
    for row in prange(size):
        for sub_row in range(SUPERSAMPLING):
            dy = offset + SUPERSAMPLING * row + sub_row
            for col in range(size):
                for sub_col in range(SUPERSAMPLING):
                    dx = offset + SUPERSAMPLING * col + sub_col
                    out[row, col] += _tail_value(dy, dx, a, c, d, f)
    return out


@njit(parallel=True, cache=True)
def _tail_row_sums(
    width: int, centre: int, a: float, c: float, d: float, f: float
) -> np.ndarray:
    out = np.zeros(width)
    for row in prange(width):
        total = 0.0
        for col in range(width):
            total += _tail_value(row - centre, col - centre, a, c, d, f)
        out[row] = total
    return out


def diffuse_tail(
    size: int, a: float, c: float, d: float, f: float
) -> tuple[np.ndarray, float]:
    """Diffuse tail on the detector grid, and the scattered fraction S.

    Parameters
    ----------
    size : int
        Width of the PSF in detector pixels (multiple of 8).
    a, c, d, f : float
        Parameters of ``a * r**-c + d * r**-f``, r in detector pixels.

    Returns
    -------
    tail : np.ndarray
        ``size`` x ``size`` tail weights, zero at pixel ``size // 2``.
    scattered : float
        S, the tail summed over the whole wider grid. It is larger than
        ``tail.sum()``, which covers the cropped area only.
    """
    grid = FineGrid(size)
    a, c, d, f = float(a), float(c), float(d), float(f)
    tail = _binned_tail(size, grid.start - grid.centre, a, c, d, f)
    scattered = float(np.sum(_tail_row_sums(grid.width, grid.centre, a, c, d, f)))
    return tail, scattered


def diffuse_tail_for_channel(
    wavelength_angstrom: int, size: int = PSF_SHAPE[0]
) -> tuple[np.ndarray, float]:
    """``diffuse_tail`` with the nominal parameters of one channel."""
    params = TAIL_PARAMETERS[int(wavelength_angstrom)]
    return diffuse_tail(size, params.a, params.c, params.d, params.f)


def assemble_psf(
    diffraction: np.ndarray, tail: np.ndarray, scattered: float
) -> np.ndarray:
    """``(1 - S) * diffraction + tail``, clipped and renormalized to unit sum.

    Pass the diffraction part as built, neither clipped nor renormalized.
    """
    if diffraction.shape != tail.shape:
        raise ValueError(
            f"Shape mismatch: diffraction {diffraction.shape} vs tail {tail.shape}"
        )
    psf = (1.0 - scattered) * diffraction + tail
    np.clip(psf, 0.0, None, out=psf)
    psf /= psf.sum()
    return psf


def decompose_published_psf(
    psf: np.ndarray, tail: np.ndarray, scattered: float
) -> np.ndarray:
    """Recover the diffraction component of an assembled PSF.

    For comparisons only. It inverts ``assemble_psf`` assuming that no
    diffraction light falls outside the cropped grid, so it is approximate.
    The released files were built with a tail shifted by 1/3 px, which adds
    error near the centre when they are decomposed with this tail.
    """
    norm = 1.0 - (scattered - float(tail.sum()))
    return (psf * norm - tail) / (1.0 - scattered)
