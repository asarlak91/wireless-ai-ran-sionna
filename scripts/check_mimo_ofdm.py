import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sionna.phy import config

from sionna.phy.mapping import (
    BinarySource,
    Mapper,
    Demapper,
)

from sionna.phy.fec.ldpc import (
    LDPC5GEncoder,
    LDPC5GDecoder,
)

from sionna.phy.ofdm import (
    ResourceGrid,
    ResourceGridMapper,
    LSChannelEstimator,
    LMMSEEqualizer,
)

from sionna.phy.mimo import StreamManagement
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import OFDMChannel
from sionna.phy.utils import ebnodb2no


# 1. Configuration
# ==================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cpu", "cuda"],
    default="cpu",
)

parser.add_argument(
    "--batch-size",
    type=int,
    default=128,
)

parser.add_argument(
    "--ebno",
    type=float,
    default=5.0,
)

parser.add_argument(
    "--speed",
    type=float,
    default=0.0,
)

parser.add_argument(
    "--mode",
    choices=["sanity", "tdl"],
    default="tdl",
)

parser.add_argument(
    "--seed",
    type=int,
    default=42,
)

args = parser.parse_args()

device = "cuda:0" if args.device == "cuda" else "cpu"

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

assert args.batch_size > 0
assert args.speed >= 0

batch_size = args.batch_size
speed_ms = args.speed / 3.6

fft_size = 64
num_ofdm_symbols = 14
num_bits_per_symbol = 2
code_rate = 0.5

results = []

print("Device:", device)
print("Batch size:", batch_size)
print("Reference Eb/N0:", args.ebno)
print("Vehicle speed:", args.speed)
print("Mode:", args.mode)


# 2. Complete wireless link
# ==================================================

def simulate_link(num_antennas):

    config.seed = args.seed
    torch.manual_seed(args.seed)

    num_streams = num_antennas

    name = (
        "SISO" if num_antennas == 1 else "MIMO"
    )

    print(f"\n========== {name} ==========")

    # OFDM resource grid

    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm_symbols,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=num_streams,
        cyclic_prefix_length=16,
        num_guard_carriers=(5, 6),
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
        device=device,
    )

    num_data_symbols = int(rg.num_data_symbols)

    n = num_data_symbols * num_bits_per_symbol
    k = int(n * code_rate)

    # Initialize transmitter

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

    rg_mapper = ResourceGridMapper(
        rg,
        device=device,
    )

    # Generate and encode independent streams

    b = source(
        [batch_size, 1, num_streams, k]
    )

    c = encoder(b)
    x = mapper(c)
    x_grid = rg_mapper(x)

    # Preserve total transmission power

    power_scale = 1.0 / math.sqrt(num_streams)

    x_tx = x_grid * power_scale

    print("Information bits:", b.shape)
    print("Transmitted grid:", x_tx.shape)
    print("Power scale:", power_scale)

    assert k == 624
    assert n == 1248

    assert x_tx.shape == (
        batch_size,
        1,
        num_streams,
        num_ofdm_symbols,
        fft_size,
    )

    # Average total transmit power across antennas

    tx_power = (
        x_tx.abs().square()
        .sum(dim=2)
        .mean()
    )

    print("Average total TX power:", tx_power.item())

    print("TRANSMITTER VERIFIED")


    # 3. Wireless channel
    # ==============================================

    # Use the same SISO-referenced noise variance
    # for a fixed-total-power comparison.

    reference_rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm_symbols,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=1,
        cyclic_prefix_length=16,
        num_guard_carriers=(5, 6),
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[2, 11],
        device=device,
    )

    no = ebnodb2no(
        ebno_db=args.ebno,
        num_bits_per_symbol=num_bits_per_symbol,
        coderate=code_rate,
        resource_grid=reference_rg,
        device=device,
    )

    if args.mode == "sanity":

        # Deterministic noiseless channel

        if num_antennas == 1:

            matrix = torch.tensor(
                [[1.0]],
                dtype=torch.complex64,
                device=device,
            )

        else:

            matrix = torch.tensor(
                [[1.0, 0.5],
                 [0.2, 1.0]],
                dtype=torch.complex64,
                device=device,
            )

        # Apply antenna mixing

        y = torch.einsum(
            "rt,btsk->brsk",
            matrix,
            x_tx[:, 0],
        ).unsqueeze(1)

        # Construct full channel tensor

        h_freq = matrix.reshape(
            1, 1, num_antennas,
            1, num_streams, 1, 1
        ).expand(
            batch_size,
            1,
            num_antennas,
            1,
            num_streams,
            num_ofdm_symbols,
            fft_size,
        )

        no = torch.zeros_like(no)

        # Positive numerical reference for LMMSE

        no_receiver = torch.full_like(no, 1e-4)

    else:

        # Statistical MIMO TDL-A channel

        tdl = TDL(
            model="A",
            delay_spread=300e-9,
            carrier_frequency=3.5e9,
            min_speed=speed_ms,
            max_speed=speed_ms,
            num_rx_ant=num_antennas,
            num_tx_ant=num_antennas,
            device=device,
        )

        channel = OFDMChannel(
            channel_model=tdl,
            resource_grid=rg,
            normalize_channel=False,
            return_channel=True,
            device=device,
        )

        y, h_freq = channel(x_tx, no)

        no_receiver = no

    # Effective channel includes transmit scaling

    h_eff = h_freq * power_scale

    assert torch.isfinite(y).all()
    assert torch.isfinite(h_eff).all()

    assert y.shape == (
        batch_size,
        1,
        num_antennas,
        num_ofdm_symbols,
        fft_size,
    )

    assert h_eff.shape == (
        batch_size,
        1,
        num_antennas,
        1,
        num_streams,
        num_ofdm_symbols,
        fft_size,
    )

    print("Received grid:", y.shape)
    print("Channel tensor:", h_eff.shape)
    print("Noise variance:", no.item())

    print("CHANNEL VERIFIED")


    # ==============================================
    # 4. Channel estimation and equalization
    # ==============================================

    active_indices = torch.as_tensor(
        rg.effective_subcarrier_ind,
        dtype=torch.long,
        device=device,
    )

    h_true = h_eff.index_select(
        -1,
        active_indices,
    )

    # Estimate the effective channel from pilots

    ls_estimator = LSChannelEstimator(
        resource_grid=rg,
        interpolation_type="lin",
        device=device,
    )

    h_ls, err_var = ls_estimator(y, no)

    assert h_ls.shape == h_true.shape

    channel_mse = (
        h_ls - h_true
    ).abs().square().mean()

    print("Channel estimation MSE:",
          channel_mse.item())

    # One vehicle and one base station

    sm = StreamManagement(
        np.array([[1]]),
        num_streams_per_tx=num_streams,
    )

    equalizer = LMMSEEqualizer(
        resource_grid=rg,
        stream_management=sm,
        device=device,
    )

    # Perfect CSI receiver

    x_perfect, no_eff_perfect = equalizer(
        y,
        h_true,
        torch.zeros_like(h_true.real),
        no_receiver,
    )

    # Estimated CSI receiver

    x_estimated, no_eff_estimated = equalizer(
        y,
        h_ls,
        err_var,
        no_receiver,
    )

    assert x_perfect.shape == x.shape
    assert x_estimated.shape == x.shape

    assert torch.isfinite(x_perfect).all()
    assert torch.isfinite(x_estimated).all()

    assert torch.isfinite(no_eff_perfect).all()
    assert torch.isfinite(no_eff_estimated).all()

    assert (no_eff_perfect > 0).all()
    assert (no_eff_estimated > 0).all()

    print("Equalized symbols:", x_perfect.shape)

    if args.mode == "sanity":

        torch.testing.assert_close(
            h_ls,
            h_true,
            rtol=1e-4,
            atol=1e-5,
        )

        # LMMSE uses a small regularization
        # variance, so allow a small residual.

        torch.testing.assert_close(
            x_perfect,
            x,
            rtol=1e-3,
            atol=1e-3,
        )

        torch.testing.assert_close(
            x_estimated,
            x,
            rtol=1e-3,
            atol=1e-3,
        )

    print("EQUALIZATION VERIFIED")


    # ==============================================
    # 5. Decode and evaluate
    # ==============================================

    demapper = Demapper(
        demapping_method="app",
        constellation_type="qam",
        num_bits_per_symbol=num_bits_per_symbol,
        hard_out=False,
        device=device,
    )

    decoder = LDPC5GDecoder(
        encoder,
        num_iter=20,
        return_infobits=True,
        hard_out=True,
        device=device,
    )

    def evaluate(receiver_name, symbols, noise):

        llr = demapper(symbols, noise)
        b_hat = decoder(llr)

        assert b_hat.shape == b.shape

        bit_errors = b_hat != b
        block_errors = bit_errors.any(dim=-1)

        total_bits = b.numel()
        total_blocks = block_errors.numel()

        num_bit_errors = bit_errors.sum().item()
        num_block_errors = block_errors.sum().item()

        ber = num_bit_errors / total_bits
        bler = num_block_errors / total_blocks

        successful_blocks = (
            total_blocks - num_block_errors
        )

        delivered_bits = successful_blocks * k

        delivered_per_grid = (
            delivered_bits / batch_size
        )

        symbol_mse = (
            symbols - x
        ).abs().square().mean().item()

        if args.mode == "sanity":
            assert num_bit_errors == 0

        print(f"\nReceiver: {receiver_name}")
        print("BER:", ber)
        print("BLER:", bler)
        print("Block errors:", num_block_errors)
        print("Total blocks:", total_blocks)
        print("Delivered bits per grid:",
              delivered_per_grid)

        return {
            "ber": ber,
            "bler": bler,
            "symbol_mse": symbol_mse,
            "bit_errors": num_bit_errors,
            "block_errors": num_block_errors,
            "total_bits": total_bits,
            "total_blocks": total_blocks,
            "delivered_bits_per_grid":
                delivered_per_grid,
        }

    perfect = evaluate(
        "Perfect CSI",
        x_perfect,
        no_eff_perfect,
    )

    estimated = evaluate(
        "Estimated CSI",
        x_estimated,
        no_eff_estimated,
    )

    assert b.device == torch.device(device)
    assert y.device == b.device
    assert h_true.device == b.device
    assert x_perfect.device == b.device

    print(f"\n{name} LINK VERIFIED")

    return {
        "system": name,
        "num_antennas": num_antennas,
        "num_streams": num_streams,
        "information_bits_per_stream": k,
        "information_bits_per_grid": k * num_streams,
        "average_total_tx_power": tx_power.item(),
        "noise_variance": no.item(),
        "channel_mse": channel_mse.item(),
        "perfect_csi": perfect,
        "estimated_csi": estimated,
    }


# ==================================================
# 6. Run comparison and save results
# ==================================================

results.append(simulate_link(1))
results.append(simulate_link(2))

siso = results[0]
mimo = results[1]

# Verify equal total transmitted power

assert abs(
    siso["average_total_tx_power"]
    - mimo["average_total_tx_power"]
) < 1e-5

assert abs(
    siso["noise_variance"]
    - mimo["noise_variance"]
) < 1e-6

print("\nEQUAL TRANSMIT POWER VERIFIED")

output_dir = Path("results/step3")
output_dir.mkdir(parents=True, exist_ok=True)

tag = (
    f"{args.mode}_{args.device}_"
    f"{args.ebno:g}dB_"
    f"{args.speed:g}kmh_"
    f"B{batch_size}_seed{args.seed}"
)

summary = {
    "device": device,
    "mode": args.mode,
    "reference_ebno_db": args.ebno,
    "speed_kmh": args.speed,
    "batch_size": batch_size,
    "seed": args.seed,
    "comparison": results,
}

json_path = output_dir / f"mimo_{tag}.json"

with json_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# Generate comparison figures

labels = ["SISO", "2x2 MIMO"]
positions = np.arange(2)
width = 0.35

metrics = [
    ("bler", "Code-block error rate"),
    (
        "delivered_bits_per_grid",
        "Successfully decoded bits per grid",
    ),
]

for metric, ylabel in metrics:

    perfect_values = [
        r["perfect_csi"][metric]
        for r in results
    ]

    estimated_values = [
        r["estimated_csi"][metric]
        for r in results
    ]

    plt.figure(figsize=(8, 4.5))

    plt.bar(
        positions - width / 2,
        perfect_values,
        width,
        label="Perfect CSI",
    )

    plt.bar(
        positions + width / 2,
        estimated_values,
        width,
        label="Estimated CSI",
    )

    plt.xticks(positions, labels)
    plt.ylabel(ylabel)
    plt.title("SISO versus 2x2 MIMO")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    figure_path = (
        output_dir / f"mimo_{metric}_{tag}.png"
    )

    plt.savefig(figure_path, dpi=200)
    plt.close()

    print("Figure saved:", figure_path.resolve())

print("Results saved:", json_path.resolve())

print("\nSTEP 3E MIMO EXPERIMENT COMPLETED")