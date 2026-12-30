"""Checks of the diffuse tail and the assembly step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aia_psf_deconvolution.physics.hofmeister_psf_model import (
    TAIL_PARAMETERS,
    FineGrid,
    assemble_psf,
    decompose_published_psf,
    diffuse_tail,
    diffuse_tail_for_channel,
)

SIZE = 64
MID = SIZE // 2
ANSWER_KEY = Path(__file__).with_name("psf_answer_key.npz")


@pytest.fixture(scope="module")
def tail() -> tuple[np.ndarray, float]:
    return diffuse_tail_for_channel(171, SIZE)


def _unit_diffraction() -> np.ndarray:
    pattern = np.random.default_rng(0).random((SIZE, SIZE))
    pattern[MID, MID] += 5.0
    return pattern / pattern.sum()


@pytest.mark.parametrize("wavelength", sorted(TAIL_PARAMETERS))
def test_tail_matches_reference_code(wavelength: int) -> None:
    with np.load(ANSWER_KEY) as key:
        image, scattered = diffuse_tail_for_channel(wavelength, int(key["size"]))
        np.testing.assert_allclose(
            image, key[f"tail_{wavelength}"], rtol=0.0, atol=1e-13
        )
        assert scattered == pytest.approx(
            float(key[f"scattered_{wavelength}"]), abs=1e-13
        )


def test_center_tail_is_zero(tail: tuple[np.ndarray, float]) -> None:
    assert tail[0][MID, MID] == 0.0


def test_tail_decreases_with_radius(tail: tuple[np.ndarray, float]) -> None:
    image = tail[0]
    assert np.all(image >= 0.0)
    assert image[MID, MID + 2] > image[MID, MID + 20]


def test_tail_is_symmetric(tail: tuple[np.ndarray, float]) -> None:
    inner = tail[0][1:, 1:]
    np.testing.assert_allclose(inner, inner[::-1, ::-1], rtol=1e-12)


def test_scattered_fraction_includes_the_cropped_border(
    tail: tuple[np.ndarray, float],
) -> None:
    image, scattered = tail
    assert scattered > image.sum()


def test_assembly_sums_to_one(tail: tuple[np.ndarray, float]) -> None:
    psf = assemble_psf(_unit_diffraction(), *tail)
    assert psf.sum() == pytest.approx(1.0, abs=1e-12)


def test_decompose_approximately_inverts_assembly(
    tail: tuple[np.ndarray, float],
) -> None:
    diffraction = _unit_diffraction()
    recovered = decompose_published_psf(assemble_psf(diffraction, *tail), *tail)
    np.testing.assert_allclose(recovered, diffraction, atol=1e-12)


def test_assemble_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="Shape mismatch"):
        assemble_psf(np.zeros((9, 9)), np.zeros((7, 7)), 0.1)


def test_grid_rejects_sizes_that_are_not_multiples_of_8() -> None:
    with pytest.raises(ValueError, match="multiple of 8"):
        FineGrid(65)


def test_zero_parameters_give_no_tail() -> None:
    image, scattered = diffuse_tail(16, 0.0, 2.0, 0.0, 1.0)
    assert scattered == 0.0
    assert not image.any()


def test_table5_channels_all_present() -> None:
    assert sorted(TAIL_PARAMETERS) == [94, 131, 171, 193, 211, 304, 335]
