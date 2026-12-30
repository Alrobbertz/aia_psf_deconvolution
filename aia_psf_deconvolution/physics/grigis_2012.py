"""Values stated in Grigis et al. (2012), Original AIA PSF report.

Used as cross-checks of the diffraction model and as an alternative PSF core
treatment. Nothing here is fitted or tuned.

- Table 2 ``Spacing*``: entrance-mesh first-order spacing in px, measured.
- Table 2 ``Spacing⋆``: focal-plane-filter first-order spacing in px. The paper
  computes it assuming a 70 lines/inch mesh pitch, so it is not independent of
  the pitch.
- Table 3 ``sigma``: Gaussian core width in px of ``I = exp(-r^2 / 2 sigma^2)``
  (Sec. 4). Derived from the predicted RMS spot diameter, which the paper calls an
  upper limit. The default ``aia_calc_psf`` uses a narrower core.
- Sec. 4 two-pattern rule: each diffraction pattern carries ``sigma / sqrt(2)``
  so that the convolution of the two patterns has width ``sigma``.
"""

from __future__ import annotations

GRIGIS_ENTRANCE_SPACING_PX: dict[int, float] = {
    94: 8.99,
    131: 12.37,
    171: 16.26,
    193: 18.39,
    211: 19.97,
    304: 28.87,
    335: 31.83,
}

GRIGIS_FOCAL_SPACING_PX: dict[int, float] = {
    94: 0.207,
    131: 0.289,
    171: 0.377,
    193: 0.425,
    211: 0.465,
    304: 0.670,
    335: 0.738,
}

GRIGIS_CORE_SIGMA_PX: dict[int, float] = {
    94: 1.025,
    131: 0.984,
    171: 1.019,
    193: 0.813,
    211: 0.913,
    304: 0.896,
    335: 1.019,
}
