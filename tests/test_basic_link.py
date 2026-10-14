"""Automated tests for the coded SISO AWGN link."""

import pytest
import torch

from wireless_ai.basic_link import simulate_basic_link


def test_cpu_link():
    """Verify that the coded PHY runs and returns valid statistics."""

    result = simulate_basic_link(
        device_name="cpu",
        ebno_db=0.0,
        batch_size=32,
    )

    assert result["device"] == "cpu"
    assert result["total_blocks"] == 32
    assert result["total_bits"] == 32 * 512
    assert 0 <= result["ber"] <= 1
    assert 0 <= result["bler"] <= 1

    assert result["bit_errors"] <= result["total_bits"]
    assert result["block_errors"] <= result["total_blocks"]


def test_high_snr_cpu():
    """Check decoding reliability at a high Eb/N0."""

    result = simulate_basic_link(
        device_name="cpu",
        ebno_db=10.0,
        batch_size=32,
    )

    assert result["ber"] < 0.01
    assert result["bler"] < 0.1


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU not available",
)
def test_cuda_link():
    """Verify execution on an actual CUDA GPU."""

    result = simulate_basic_link(
        device_name="cuda",
        ebno_db=0.0,
        batch_size=32,
    )

    assert result["device"] == "cuda:0"
    assert result["total_blocks"] == 32
    assert 0 <= result["ber"] <= 1
    assert 0 <= result["bler"] <= 1


def test_invalid_device():
    """Reject unsupported devices."""

    with pytest.raises(ValueError):
        simulate_basic_link(device_name="invalid")


def test_invalid_batch_size():
    """Reject invalid batch sizes."""

    with pytest.raises(ValueError):
        simulate_basic_link(batch_size=0)


def test_invalid_code_rate():
    """Reject invalid information and coded bit counts."""

    with pytest.raises(ValueError):
        simulate_basic_link(k=1024, n=512)
