"""Checks of the diffraction build and the full PSF on small grids."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aia_psf_deconvolution.physics import hofmeister_diffraction as hd
from aia_psf_deconvolution.physics.hofmeister_psf_model import TAIL_PARAMETERS
from aia_psf_deconvolution.verification.psf_rebuild_validation import (
    PEAK_TOLERANCE_PX,
    ray_directions,
    ray_peaks,
)

SIZE = 256
WAVELENGTH = 171
ANSWER_KEY = Path(__file__).with_name("psf_answer_key.npz")
REFERENCE_SCRIPT = Path(__file__).resolve().parents[2] / "Docs/derive_psf_function.py"


@pytest.fixture(scope="module")
def key() -> dict[str, np.ndarray]:
    with np.load(ANSWER_KEY) as data:
        return dict(data)


@pytest.fixture(scope="module")
def pattern() -> np.ndarray:
    return hd.render_diffraction(WAVELENGTH, SIZE)


@pytest.mark.parametrize("wavelength", sorted(hd.DIFFRACTION_CHANNELS))
def test_matches_reference_code(wavelength: int, key: dict[str, np.ndarray]) -> None:
    size = int(key["size"])
    diffraction = hd.render_diffraction(wavelength, size)
    diffraction = np.clip(diffraction, 0.0, None)
    np.testing.assert_allclose(
        diffraction / diffraction.sum(),
        key[f"diffraction_{wavelength}"] / key[f"diffraction_{wavelength}"].sum(),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        hd.build_channel_psf(wavelength, size),
        key[f"psf_{wavelength}"],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.skipif(not REFERENCE_SCRIPT.exists(), reason="reference script absent")
def test_answer_key_was_made_from_the_current_reference_script(
    key: dict[str, np.ndarray],
) -> None:
    digest = hashlib.sha256(REFERENCE_SCRIPT.read_bytes()).hexdigest()
    assert str(key["source_sha256"]) == digest


def test_answer_key_uses_the_module_sampling(key: dict[str, np.ndarray]) -> None:
    # 21 reproduces the released files; see the notebook
    assert hd.SAMPLES_PER_MINOR_PEAK == 21
    assert int(key["samples_per_minor_peak"]) == hd.SAMPLES_PER_MINOR_PEAK


def test_pattern_is_nearly_unit_mass_and_symmetric(pattern: np.ndarray) -> None:
    assert 0.99 < pattern.sum() <= 1.0 + 1e-12
    assert pattern.min() > -1e-12
    # pixel SIZE // 2 is the centre, so row and column 0 have no mirror image
    inner = pattern[1:, 1:]
    # Not exact: the sample positions, taken from the reference method, are not
    # mirrored about zero, so some far-arm samples round to a different pixel.
    np.testing.assert_allclose(inner, inner[::-1, ::-1], rtol=0.0, atol=1e-7)


def test_first_order_peaks_match_grating_equation(pattern: np.ndarray) -> None:
    for direction in ray_directions(WAVELENGTH).values():
        first = ray_peaks(pattern, direction, WAVELENGTH)[0]
        assert abs(first["error_px"]) <= PEAK_TOLERANCE_PX


def test_cosine_of_the_mesh_angle_runs_along_rows() -> None:
    direction = replace(hd.FOCAL_HORIZONTAL, alpha_deg=10.0)
    line = hd.line_pattern(17.107, direction, 64)
    centre = 3 * (64 + 16) // 2
    far = np.abs(line.rows - centre) > 30
    assert np.all(np.abs(line.rows[far] - centre) > np.abs(line.cols[far] - centre))


def test_slit_width_is_pitch_minus_wire_width() -> None:
    # 362.9 um pitch and 34.3 um wire leave the paper's 328.6 um window
    assert hd.slit_width_um(hd.FOCAL_HORIZONTAL) == pytest.approx(328.6)


def test_line_pattern_is_unit_mass() -> None:
    direction = hd.DIFFRACTION_CHANNELS[WAVELENGTH].entrance_mesh_1.horizontal
    assert hd.line_pattern(17.107, direction, 64).weights.sum() == pytest.approx(1.0)


def test_one_mesh_image_is_nearly_unit_mass() -> None:
    mesh = hd.DIFFRACTION_CHANNELS[WAVELENGTH].entrance_mesh_1
    lines = [
        hd.line_pattern(17.107, direction, 64)
        for direction in (mesh.horizontal, mesh.vertical)
    ]
    image = hd.crossed_lines_image(*lines, 64)
    assert image.min() >= 0.0
    assert 0.9 < image.sum() <= 1.0 + 1e-12


def test_built_psf_is_unit_mass_and_nonnegative() -> None:
    psf = hd.build_channel_psf(WAVELENGTH, 64)
    assert psf.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(psf >= 0.0)


def test_tail_override_changes_the_psf() -> None:
    steeper = replace(TAIL_PARAMETERS[WAVELENGTH], c=2.5)
    nominal = hd.build_channel_psf(WAVELENGTH, 64)
    changed = hd.build_channel_psf(WAVELENGTH, 64, tail=steeper)
    assert not np.allclose(nominal, changed)


def test_perturbed_channel_record_is_used() -> None:
    record = hd.DIFFRACTION_CHANNELS[WAVELENGTH]
    shifted = replace(record, effective_wavelength_nm=19.0)
    assert not np.allclose(
        hd.render_diffraction(record, 64), hd.render_diffraction(shifted, 64)
    )


def test_grigis_core_is_softer_at_center() -> None:
    sharp = hd.render_diffraction(WAVELENGTH, 64)
    blurred = hd.render_diffraction(WAVELENGTH, 64, core="grigis")
    assert blurred[32, 32] < sharp[32, 32]


def test_scratch_files_are_removed(tmp_path: Path) -> None:
    hd.render_diffraction(WAVELENGTH, 64, scratch_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_unknown_core_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unknown core mode"):
        hd.render_diffraction(WAVELENGTH, 64, core="bogus")  # type: ignore[arg-type]


def test_size_must_be_a_multiple_of_8() -> None:
    with pytest.raises(ValueError, match="multiple of 8"):
        hd.render_diffraction(WAVELENGTH, 65)
