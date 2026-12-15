import argparse
import json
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


# ==================================================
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
    default=256,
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
    choices=["noiseless", "tdl"],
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

assert args.speed >= 0
assert args.batch_size > 0

config.seed = args.seed
torch.manual_seed(args.seed)

batch_size = args.batch_size
speed_ms = args.speed / 3.6

fft_size = 64
num_ofdm_symbols = 14
num_bits_per_symbol = 2
code_rate = 0.5
carrier_frequency = 3.5e9

doppler = speed_ms * carrier_frequency / 3e8

print("Device:", device)
print("Batch size:", batch_size)
print("Speed (km/h):", args.speed)
print("Maximum Doppler (Hz):", doppler)
print("Eb/N0 (dB):", args.ebno)
print("Mode:", args.mode)


# ==================================================
# 2. OFDM transmitter
# ==================================================

rg = ResourceGrid(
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

num_data_symbols = int(rg.num_data_symbols)

n = num_data_symbols * num_bits_per_symbol
k = int(n * code_rate)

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

b = source([batch_size, 1, 1, k])
c = encoder(b)
x = mapper(c)
x_grid = rg_mapper(x)

assert k == 624
assert n == 1248

print("\nInformation bits:", b.shape)
print("OFDM grid:", x_grid.shape)
print("TRANSMITTER VERIFIED")


# ==================================================
# 3. Time-varying mobile channel
# ==================================================

tdl = TDL(
    model="A",
    delay_spread=300e-9,
    carrier_frequency=carrier_frequency,
    min_speed=speed_ms,
    max_speed=speed_ms,
    num_rx_ant=1,
    num_tx_ant=1,
    device=device,
)

channel = OFDMChannel(
    channel_model=tdl,
    resource_grid=rg,
    normalize_channel=False,
    return_channel=True,
    device=device,
)

no = ebnodb2no(
    ebno_db=args.ebno,
    num_bits_per_symbol=num_bits_per_symbol,
    coderate=code_rate,
    resource_grid=rg,
    device=device,
)

if args.mode == "noiseless":
    no = torch.zeros_like(no)
    y, h_freq = channel(x_grid)
else:
    y, h_freq = channel(x_grid, no)

assert torch.isfinite(y).all()
assert torch.isfinite(h_freq).all()

print("\nReceived grid:", y.shape)
print("True channel:", h_freq.shape)
print("Noise variance:", no.item())
print("MOBILE CHANNEL VERIFIED")


# ==================================================
# 4. Pilot-based channel estimation
# ==================================================

active_indices = torch.as_tensor(
    rg.effective_subcarrier_ind,
    dtype=torch.long,
    device=device,
)

h_true = h_freq.index_select(
    -1,
    active_indices,
)

ls_estimator = LSChannelEstimator(
    resource_grid=rg,
    interpolation_type="lin_time_avg",
    device=device,
)

h_ls, err_var_sionna = ls_estimator(y, no)

assert h_ls.shape == h_true.shape
assert torch.isfinite(h_ls).all()

# Measure actual estimation error

channel_mse = (
    h_ls - h_true
).abs().square().mean()

# Noise-only contribution from averaging two pilots

noise_only_mse = no / 2

# Measure channel variation during one OFDM grid

h_siso = h_true[:, 0, 0, 0, 0, :, :]

channel_variation = (
    h_siso - h_siso[:, 0:1, :]
).abs().square().mean()

print("\nChannel estimation")
print("Estimated channel:", h_ls.shape)
print("Channel MSE:", channel_mse.item())
print("Noise-only MSE:", noise_only_mse.item())
print("Channel variation MSE:", channel_variation.item())

# Stationary-channel verification

if args.speed == 0:

    assert channel_variation.item() < 1e-8

    if args.mode == "noiseless":

        torch.testing.assert_close(
            h_ls,
            h_true,
            rtol=1e-5,
            atol=2e-6,
        )

    elif batch_size >= 64:

        torch.testing.assert_close(
            channel_mse,
            noise_only_mse,
            rtol=0.10,
            atol=0.0,
        )

else:

    assert channel_variation.item() > 0

print("CHANNEL ESTIMATION VERIFIED")


# ==================================================
# 5. Perfect and estimated CSI receivers
# ==================================================

sm = StreamManagement(
    np.array([[1]]),
    num_streams_per_tx=1,
)

equalizer = LMMSEEqualizer(
    resource_grid=rg,
    stream_management=sm,
    device=device,
)

if args.mode == "noiseless":
    no_receiver = torch.full_like(no, 0.01)
else:
    no_receiver = no

# Receiver A: Perfect CSI

err_var_perfect = torch.zeros_like(
    h_true.real
)

x_perfect, no_eff_perfect = equalizer(
    y,
    h_true,
    err_var_perfect,
    no_receiver,
)

# Receiver B: Estimated CSI
# Noise-only uncertainty model used as a baseline

err_var_estimated = torch.ones_like(
    h_ls.real
) * noise_only_mse

x_estimated, no_eff_estimated = equalizer(
    y,
    h_ls,
    err_var_estimated,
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

# Soft demapper

demapper = Demapper(
    demapping_method="app",
    constellation_type="qam",
    num_bits_per_symbol=num_bits_per_symbol,
    hard_out=False,
    device=device,
)

# LDPC decoder

decoder = LDPC5GDecoder(
    encoder,
    num_iter=20,
    return_infobits=True,
    hard_out=True,
    device=device,
)


def evaluate_receiver(name, symbols, noise):

    llr = demapper(symbols, noise)

    assert llr.shape == c.shape
    assert torch.isfinite(llr).all()

    b_hat = decoder(llr)

    assert b_hat.shape == b.shape

    bit_errors = b_hat != b
    block_errors = bit_errors.any(dim=-1)

    num_bit_errors = bit_errors.sum().item()
    num_block_errors = block_errors.sum().item()

    ber = num_bit_errors / b.numel()
    bler = num_block_errors / block_errors.numel()

    mse = (
        symbols - x
    ).abs().square().mean().item()

    print("\nReceiver:", name)
    print("Symbol MSE:", mse)
    print("Bit errors:", num_bit_errors)
    print("Block errors:", num_block_errors)
    print("Total blocks:", block_errors.numel())
    print("BER:", ber)
    print("BLER:", bler)

    return {
        "symbol_mse": mse,
        "ber": ber,
        "bler": bler,
        "bit_errors": num_bit_errors,
        "block_errors": num_block_errors,
        "total_bits": b.numel(),
        "total_blocks": block_errors.numel(),
    }


results_perfect = evaluate_receiver(
    "Perfect CSI",
    x_perfect,
    no_eff_perfect,
)

results_estimated = evaluate_receiver(
    "Estimated CSI",
    x_estimated,
    no_eff_estimated,
)

if args.mode == "noiseless":

    assert results_perfect["bit_errors"] == 0

    if args.speed == 0:
        assert results_estimated["bit_errors"] == 0

assert h_true.device == torch.device(device)
assert h_ls.device == h_true.device
assert x_perfect.device == h_true.device
assert x_estimated.device == h_true.device

print("\nPerfect CSI BLER:",
      results_perfect["bler"])

print("Estimated CSI BLER:",
      results_estimated["bler"])

print("MOBILE OFDM LINK VERIFIED")


# ==================================================
# 6. Save numerical results and figures
# ==================================================

output_dir = Path("results/step3")
output_dir.mkdir(parents=True, exist_ok=True)

tag = (
    f"mobile_{args.speed:g}kmh_"
    f"{args.mode}_{args.device}_"
    f"{args.ebno:g}dB_B{batch_size}_"
    f"seed{args.seed}"
)

summary = {
    "device": device,
    "speed_kmh": args.speed,
    "doppler_hz": doppler,
    "mode": args.mode,
    "ebno_db": args.ebno,
    "batch_size": batch_size,
    "seed": args.seed,
    "noise_variance": no.item(),
    "channel_mse": channel_mse.item(),
    "noise_only_mse": noise_only_mse.item(),
    "channel_variation_mse": channel_variation.item(),
    "perfect_csi": results_perfect,
    "estimated_csi": results_estimated,
}

json_path = output_dir / f"csi_{tag}.json"

with json_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# Plot true and estimated channel over time

true_curve = (
    h_true[0, 0, 0, 0, 0, :, 26]
    .abs().cpu().numpy()
)

estimated_curve = (
    h_ls[0, 0, 0, 0, 0, :, 26]
    .abs().cpu().numpy()
)

plt.figure(figsize=(9, 4.5))

plt.plot(
    range(num_ofdm_symbols),
    true_curve,
    marker="o",
    label="True channel",
)

plt.plot(
    range(num_ofdm_symbols),
    estimated_curve,
    "--",
    label="Estimated channel",
)

plt.axvline(2, linestyle=":", alpha=0.5)
plt.axvline(11, linestyle=":", alpha=0.5)

plt.xlabel("OFDM symbol index")
plt.ylabel("Channel amplitude")
plt.title(f"Mobile OFDM: {args.speed:g} km/h")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

figure_path = output_dir / f"csi_channel_{tag}.png"

plt.savefig(figure_path, dpi=200)
plt.close()

print("\nResults saved:", json_path.resolve())
print("Figure saved:", figure_path.resolve())

print("\nMOBILE OFDM EXPERIMENT COMPLETED")