"""Reusable coded SISO AWGN link for WirelessAI-RAN."""

import math

import torch

from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
from sionna.phy.utils import ebnodb2no


def simulate_basic_link(
    device_name="cpu",
    ebno_db=5.0,
    batch_size=256,
    k=512,
    n=1024,
    num_bits_per_symbol=2,
):
    """Simulate a coded SISO AWGN link and return error statistics."""

    if device_name not in ("cpu", "cuda"):
        raise ValueError("device_name must be 'cpu' or 'cuda'.")

    if not math.isfinite(ebno_db):
        raise ValueError("ebno_db must be finite.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if not 0 < k < n:
        raise ValueError("Require 0 < k < n.")

    if n % num_bits_per_symbol != 0:
        raise ValueError("n must be divisible by num_bits_per_symbol.")

    device = "cuda:0" if device_name == "cuda" else "cpu"

    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    coderate = k / n

    # Transmitter and receiver
    source = BinarySource(device=device)

    encoder = LDPC5GEncoder(
        k=k,
        n=n,
        num_bits_per_symbol=num_bits_per_symbol,
        device=device,
    )

    mapper = Mapper(
        constellation_type="qam",
        num_bits_per_symbol=num_bits_per_symbol,
        device=device,
    )

    channel = AWGN(device=device)

    demapper = Demapper(
        demapping_method="app",
        constellation_type="qam",
        num_bits_per_symbol=num_bits_per_symbol,
        device=device,
    )

    decoder = LDPC5GDecoder(
        encoder=encoder,
        num_iter=20,
        return_infobits=True,
        hard_out=True,
        device=device,
    )

    # Transmitter
    bits = source([batch_size, k])
    coded_bits = encoder(bits)
    symbols = mapper(coded_bits)

    # Noise power
    no = ebnodb2no(
        ebno_db=ebno_db,
        num_bits_per_symbol=num_bits_per_symbol,
        coderate=coderate,
        device=device,
    )

    # Channel
    received_symbols = channel(symbols, no)

    # Receiver
    llr = demapper(received_symbols, no)
    decoded_bits = decoder(llr)

    # Count information-bit errors
    bit_error_mask = bits != decoded_bits

    bit_errors = int(bit_error_mask.sum().item())
    total_bits = bits.numel()

    ber = bit_errors / total_bits

    # One block consists of k information bits
    block_error_mask = torch.any(bit_error_mask, dim=-1)

    block_errors = int(block_error_mask.sum().item())
    total_blocks = batch_size

    bler = block_errors / total_blocks

    if device_name == "cuda":
        torch.cuda.synchronize()

    # Return results instead of printing them
    return {
        "device": device,
        "ebno_db": ebno_db,
        "batch_size": batch_size,
        "k": k,
        "n": n,
        "num_bits_per_symbol": num_bits_per_symbol,
        "code_rate": coderate,
        "bit_errors": bit_errors,
        "total_bits": total_bits,
        "ber": ber,
        "block_errors": block_errors,
        "total_blocks": total_blocks,
        "bler": bler,
    }
