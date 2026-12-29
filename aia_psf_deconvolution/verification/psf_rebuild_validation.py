"""rebuild the released Hofmeister et al. (2025) AIA PSFs.

Each function returns a plain dict so results can be written to JSON or shown in a
notebook.

Definitions, fixed before the gates are run:

- Unit-mass released diffraction part: ``P_rel = (released - tail) / (1 - S)``.
- Core disk: ``r <= R_c`` with ``R_c`` = half the mean first-order position over the
  four mesh directions.
- Diffracted fraction ``D`` = mass outside the core disk (``1 - sum(P[core])``).
- Core L1 = ``sum |P_model - P_rel|`` over the core, divided by the released core mass.
- Full-grid relative L1 = ``sum |rebuilt - released| / sum(released)``.
- Reproduction scale = median over ``50 <= r <= 1000`` px of the pixel-wise
  root-sum-square of the four 1-sigma tail shifts (a, c, d, f).
- BID output comparison is ``max |dDN|``, with pass <= 0.1 DN and floor <= 0.5 DN.

``ru_maxrss`` is the process-lifetime peak, so the memory figure is an upper bound
for the build that produced it.

Change note (2026-12-23): the build now follows Stefan Hofmeister's code
(``cos(alpha)`` along rows, effective wavelengths, S summed over the wider
grid). The with/without focal-mesh comparison was dropped because the focal mesh
is always applied. Tolerances are unchanged.
"""

from __future__ import annotations


import numpy as np
from scipy.ndimage import map_coordinates

from ..physics.hofmeister_diffraction import (
    DIFFRACTION_CHANNELS,
    MeshDirection,
    first_order_px,
    predicted_order_px,
)

PEAK_SEARCH_PX = 1.5
RAY_HALF_WIDTH_PX = 1.0
RAY_STEP_PX = 0.05


def ray_directions(wavelength_angstrom: int) -> dict[str, MeshDirection]:
    channel = DIFFRACTION_CHANNELS[int(wavelength_angstrom)]
    return {
        "M1H": channel.entrance_mesh_1.horizontal,
        "M1V": channel.entrance_mesh_1.vertical,
        "M2H": channel.entrance_mesh_2.horizontal,
        "M2V": channel.entrance_mesh_2.vertical,
    }


def core_radius_px(wavelength_angstrom: int) -> float:
    firsts = [
        first_order_px(int(wavelength_angstrom), direction)
        for direction in ray_directions(wavelength_angstrom).values()
    ]
    return 0.5 * float(np.mean(firsts))


def ray_profile(psf: np.ndarray, angle_deg: float, radii: np.ndarray) -> np.ndarray:
    """Maximum over +/-RAY_HALF_WIDTH_PX perpendicular offsets along one ray."""
    theta = np.radians(angle_deg)
    center = (psf.shape[0] // 2, psf.shape[1] // 2)
    best = np.zeros_like(radii)
    for offset in np.linspace(-RAY_HALF_WIDTH_PX, RAY_HALF_WIDTH_PX, 9):
        rows = center[0] + radii * np.cos(theta) - offset * np.sin(theta)
        cols = center[1] + radii * np.sin(theta) + offset * np.cos(theta)
        best = np.maximum(best, map_coordinates(psf, [rows, cols], order=1))
    return best


def ray_peaks(
    psf: np.ndarray, direction: MeshDirection, wavelength_angstrom: int
) -> list[dict[str, float]]:
    """Observed peak position per predicted grating order along one mesh ray."""
    predicted = predicted_order_px(int(wavelength_angstrom), direction, orders=3)
    radii = np.arange(0.0, max(predicted) + PEAK_SEARCH_PX + 1.0, RAY_STEP_PX)
    profile = ray_profile(psf, direction.alpha_deg, radii)
    peaks: list[dict[str, float]] = []
    for order, position in enumerate(predicted, start=1):
        window = np.flatnonzero(np.abs(radii - position) <= PEAK_SEARCH_PX)
        observed = float(radii[window[int(np.argmax(profile[window]))]])
        peaks.append(
            {
                "order": float(order),
                "predicted_px": float(position),
                "observed_px": observed,
                "error_px": observed - float(position),
            }
        )
    return peaks
