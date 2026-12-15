import math

import pytest
import torch

from wireless_ai.ofdm_link import WirelessPHY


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


# Test 1: Deterministic SISO and MIMO

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("antennas", [1, 2])
def test_noiseless_link(device, antennas):

    phy = WirelessPHY(
        antennas=antennas,
        device=device,
    )

    result = phy.run(
        batch_size=8,
        mode="sanity",
    )

    assert result["perfect"]["ber"] == 0
    assert result["perfect"]["bler"] == 0
    assert result["estimated"]["ber"] == 0
    assert result["estimated"]["bler"] == 0

    assert result["channel_mse"] < 1e-8

    assert result["information_bits_per_grid"] == (
        624 * antennas
    )


# Test 2: Equal-power SISO versus MIMO

@pytest.mark.parametrize("device", DEVICES)
def test_equal_transmit_power(device):

    siso = WirelessPHY(
        antennas=1,
        device=device,
    ).run(batch_size=8, mode="sanity")

    mimo = WirelessPHY(
        antennas=2,
        device=device,
    ).run(batch_size=8, mode="sanity")

    assert abs(
        siso["tx_power"] - mimo["tx_power"]
    ) < 1e-5


# Test 3: Statistical fading and mobility

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("antennas", [1, 2])
def test_mobile_tdl(device, antennas):

    phy = WirelessPHY(
        antennas=antennas,
        speed_kmh=60,
        device=device,
    )

    result = phy.run(
        batch_size=8,
        ebno_db=5,
        mode="tdl",
        return_tensors=True,
    )

    expected_device = (
        "cuda:0" if device == "cuda" else "cpu"
    )

    assert result["device"] == expected_device
    assert math.isfinite(result["channel_mse"])

    for receiver in ("perfect", "estimated"):

        metrics = result[receiver]

        assert 0 <= metrics["ber"] <= 1
        assert 0 <= metrics["bler"] <= 1

        assert metrics["total_blocks"] == 8 * antennas

        sinr = metrics["sinr_linear"]
        failures = metrics["block_failures"]

        assert sinr.shape == (8, 1, antennas, 624)
        assert failures.shape == (8, 1, antennas)

        assert sinr.device == torch.device(
            expected_device
        )

        assert torch.isfinite(sinr).all()
        assert (sinr > 0).all()

        assert metrics["block_errors"] == (
            failures.sum().item()
        )


# Test 4: Reuse the same simulator

def test_reusable_simulator():

    phy = WirelessPHY(device="cpu")

    for batch_size in (4, 8):

        result = phy.run(
            batch_size=batch_size,
            mode="sanity",
        )

        assert result["perfect"]["total_blocks"] == (
            batch_size
        )

        assert result["estimated"]["bler"] == 0


# Test 5: Invalid configurations

@pytest.mark.parametrize("antennas", [0, 3])
def test_invalid_antennas(antennas):

    with pytest.raises(ValueError):
        WirelessPHY(antennas=antennas)


def test_invalid_speed():

    with pytest.raises(ValueError):
        WirelessPHY(speed_kmh=-10)