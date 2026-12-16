import numpy as np
import pytest
import torch

from wireless_ai.phy_abstraction import (
    effective_sinr_db,
    fit_bler_table,
    predict_bler,
)


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="CUDA unavailable",
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_constant_sinr(device):

    x = torch.full(
        (8, 1, 2, 624),
        10.0,
        device=device,
    )

    result = effective_sinr_db(x)

    assert result.shape == (8, 1, 2)
    assert result.device == x.device

    torch.testing.assert_close(
        result,
        torch.full_like(result, 10.0),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_frequency_selective_channel(device):

    uniform = torch.tensor(
        [8.0, 8.0, 8.0, 8.0],
        device=device,
    )

    selective = torch.tensor(
        [1.0, 15.0, 1.0, 15.0],
        device=device,
    )

    assert uniform.mean() == selective.mean()

    assert (
        effective_sinr_db(selective)
        < effective_sinr_db(uniform)
    )


def test_monotonic_calibration():

    x = np.repeat([-5.0, 0.0, 5.0], 10)

    y = np.array(
        [1] * 9 + [0]
        + [1] * 3 + [0] * 7
        + [1] * 5 + [0] * 5
    )

    table = fit_bler_table(x, y)

    probabilities = np.array(table["bler"])

    assert np.all(np.diff(probabilities) <= 0)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    assert sum(table["counts"]) == 30
    assert sum(table["errors"]) == 17


def test_interpolation():

    table = {
        "sinr_db": [0.0, 10.0],
        "bler": [0.8, 0.2],
    }

    p, outside = predict_bler([5.0], table)

    np.testing.assert_allclose(p, [0.5])

    assert not outside.any()


def test_outside_range():

    table = {
        "sinr_db": [0.0, 10.0],
        "bler": [0.8, 0.2],
    }

    p, outside = predict_bler(
        [-10.0, 5.0, 20.0], table
    )

    np.testing.assert_allclose(
        p, [0.8, 0.5, 0.2]
    )

    assert outside.tolist() == [
        True, False, True
    ]


def test_invalid_sinr():

    with pytest.raises(ValueError):

        effective_sinr_db(
            torch.tensor([-1.0, 5.0])
        )