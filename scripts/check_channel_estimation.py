import argparse
import numpy as np
import torch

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
    raise RuntimeError("CUDA is not available.")

assert args.batch_size > 0

config.seed = args.seed
torch.manual_seed(args.seed)

batch_size = args.batch_size
fft_size = 64
num_ofdm_symbols = 14
num_bits_per_symbol = 2
code_rate = 0.5

pilot_rows = [2, 11]

print("Device:", device)
print("Batch size:", batch_size)
print("Eb/N0:", args.ebno)
print("Mode:", args.mode)
print("Seed:", args.seed)

# OFDM resource grid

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
    pilot_ofdm_symbol_indices=pilot_rows,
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

print("\nTransmitter")
print("Information bits:", b.shape)
print("OFDM grid:", x_grid.shape)

print("TRANSMITTER VERIFIED")

# Statistical TDL-A channel

tdl = TDL(
    model="A",
    delay_spread=300e-9,
    carrier_frequency=3.5e9,
    min_speed=0.0,
    max_speed=0.0,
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

print("\nWireless channel")
print("Received grid:", y.shape)
print("True channel:", h_freq.shape)
print("Actual noise variance:", no.item())

assert torch.isfinite(y).all()
assert torch.isfinite(h_freq).all()

print("CHANNEL VERIFIED")

#--------------- Active subcarrier indices ---------------

active_indices = torch.as_tensor(
    rg.effective_subcarrier_ind,
    dtype=torch.long,
    device=device,

)

# Remove guard and DC carriers

y_active = y.index_select(
    dim=-1,
    index=active_indices,
)

h_true = h_freq.index_select(
    dim=-1,
    index=active_indices,
)

print("\nActive subcarriers")
print("Active indices:", active_indices.shape)
print("Active received grid:", y_active.shape)
print("Active true channel:", h_true.shape)

assert active_indices.numel() == 52

#-------------- Construct a reference grid containing known pilots -------------

pilot_grid = rg_mapper(
    torch.zeros_like(x[:1])
)

pilot_active = pilot_grid.index_select(
    -1,
    active_indices,
)

# Extract received pilot symbols

y_pilots = y_active[
    :, 0, 0, pilot_rows, :
]

# Extract known transmitted pilot symbols

p = pilot_active[
    0, 0, 0, pilot_rows, :
]

print("\nPilot extraction")
print("Received pilots:", y_pilots.shape)
print("Known pilots:", p.shape)

assert y_pilots.shape == (
    batch_size, 2, 52
)

assert p.shape == (2, 52)

assert (p.abs() > 0).all()

torch.testing.assert_close(p.abs(), torch.ones_like(p.abs()))

print("PILOTS VERIFIED")

#---------- Least-squares estimates at pilot positions --------

h_ls_pilots = y_pilots / p

# Average the two pilot observations

h_avg = h_ls_pilots.mean(dim=1)

# Expand across all OFDM symbols

h_manual = h_avg[:, None, :].expand(
    -1,
    num_ofdm_symbols,
    -1,
)

print("\nManual LS estimation")
print("Pilot estimates:", h_ls_pilots.shape)
print("Averaged estimates:", h_avg.shape)
print("Full manual estimate:", h_manual.shape)

assert h_manual.shape == (
    batch_size, 14, 52
)

assert torch.isfinite(h_manual).all()

#------------- Simplify the true SISO channel -------------

h_true_siso = h_true[
    :, 0, 0, 0, 0, :, :
]

# Verify that the channel is stationary

torch.testing.assert_close(
    h_true_siso,
    h_true_siso[:, :1, :].expand_as(h_true_siso),
    rtol=1e-5,
    atol=2e-6,
)

# Evaluate channel-estimation error

estimation_error = h_manual - h_true_siso

channel_mse = estimation_error.abs().square().mean()

theoretical_mse = no / 2

print("\nChannel estimation performance")
print("Measured channel MSE:", channel_mse.item())
print("Theoretical channel MSE:", theoretical_mse.item())

if args.mode == "noiseless":

    torch.testing.assert_close(
        h_manual,
        h_true_siso,
        rtol=1e-5,
        atol=2e-6,
    )

elif batch_size >= 64:

    torch.testing.assert_close(
        channel_mse,
        theoretical_mse,
        rtol=0.10,
        atol=0.0,
    )

print("MANUAL LS ESTIMATION VERIFIED")

# Sionna LS channel estimator

ls_estimator = LSChannelEstimator(
    resource_grid=rg,
    interpolation_type="lin_time_avg",
    device=device,
)

h_ls, err_var_sionna = ls_estimator(y, no)

print("\nSionna LS estimation")
print("Channel estimate:", h_ls.shape)
print("Error variance:", err_var_sionna.shape)

#---------- Simplify Sionna's channel estimate -------------

h_ls_siso = h_ls[
    :, 0, 0, 0, 0, :, :
]

# Compare Sionna with our manual implementation

difference = (
    h_ls_siso - h_manual
).abs().max()

print("Maximum implementation difference:",
      difference.item())

torch.testing.assert_close(
    h_ls_siso,
    h_manual,
    rtol=1e-5,
    atol=2e-6,
)

assert torch.isfinite(err_var_sionna).all()

print("Mean Sionna error variance:",
      err_var_sionna.mean().item())

print("SIONNA LS ESTIMATOR VERIFIED")

#----------- Define transmitter-receiver association ----------

rx_tx_association = np.array([[1]])

sm = StreamManagement(
    rx_tx_association,
    num_streams_per_tx=1,
)

# Create the OFDM equalizer

equalizer = LMMSEEqualizer(
    resource_grid=rg,
    stream_management=sm,
    device=device,
)

print("\nStream management initialized")

#--------- Numerical reference variance for noiseless decoding ----------

if args.mode == "noiseless":

    no_receiver = torch.full_like(no, 0.01)

else:

    no_receiver = no

# Perfect CSI has no channel-estimation uncertainty

err_var_perfect = torch.zeros_like(
    h_true.real
)

# Equalize using the true channel

x_perfect, no_eff_perfect = equalizer(
    y,
    h_true,
    err_var_perfect,
    no_receiver,
)

print("\nPerfect CSI receiver")
print("Equalized symbols:", x_perfect.shape)
print("Effective noise:", no_eff_perfect.shape)

# Numerical reference variance for noiseless decoding

if args.mode == "noiseless":

    no_receiver = torch.full_like(no, 0.01)

else:

    no_receiver = no

# Perfect CSI has no channel-estimation uncertainty

err_var_perfect = torch.zeros_like(
    h_true.real
)

# Equalize using the true channel

x_perfect, no_eff_perfect = equalizer(
    y,
    h_true,
    err_var_perfect,
    no_receiver,
)

print("\nPerfect CSI receiver")
print("Equalized symbols:", x_perfect.shape)
print("Effective noise:", no_eff_perfect.shape)

# Analytical estimation-error variance
#-----------------------------------------------

err_var_estimated = (
    torch.ones_like(h_ls.real) * (no / 2)
)

# Equalize using only the estimated channel

x_estimated, no_eff_estimated = equalizer(
    y,
    h_ls,
    err_var_estimated,
    no_receiver,
)

print("\nEstimated CSI receiver")
print("Equalized symbols:", x_estimated.shape)
print("Effective noise:", no_eff_estimated.shape)

assert x_perfect.shape == x.shape
assert x_estimated.shape == x.shape

assert torch.isfinite(x_perfect).all()
assert torch.isfinite(x_estimated).all()

assert torch.isfinite(no_eff_perfect).all()
assert torch.isfinite(no_eff_estimated).all()

assert (no_eff_perfect > 0).all()
assert (no_eff_estimated > 0).all()

if args.mode == "noiseless":

    torch.testing.assert_close(
        x_perfect,
        x,
        rtol=1e-4,
        atol=1e-5,
    )

    torch.testing.assert_close(
        x_estimated,
        x,
        rtol=1e-4,
        atol=1e-5,
    )

print("BOTH EQUALIZERS VERIFIED")

#-------------------------------------------------------
# Initialize common receiver components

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


def evaluate_receiver(name, symbols, noise):

    # Soft demapping

    llr = demapper(symbols, noise)

    assert llr.shape == c.shape
    assert torch.isfinite(llr).all()

    # LDPC decoding

    b_hat = decoder(llr)

    assert b_hat.shape == b.shape

    # Calculate information-bit errors

    bit_errors = b_hat != b

    num_bit_errors = bit_errors.sum().item()

    ber = num_bit_errors / b.numel()

    # Calculate block errors

    block_errors = bit_errors.any(dim=-1)

    num_block_errors = block_errors.sum().item()

    bler = num_block_errors / block_errors.numel()

    # Calculate symbol reconstruction MSE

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



#---------------------------------------------
# Evaluate perfect CSI

results_perfect = evaluate_receiver(
    "Perfect CSI",
    x_perfect,
    no_eff_perfect,
)

# Evaluate estimated CSI

results_estimated = evaluate_receiver(
    "Estimated CSI",
    x_estimated,
    no_eff_estimated,
)

# Quantify the observed BLER difference

bler_gap = (
    results_estimated["bler"]
    - results_perfect["bler"]
)

print("\nComparison")
print("Perfect CSI BLER:",
      results_perfect["bler"])

print("Estimated CSI BLER:",
      results_estimated["bler"])

print("BLER difference:", bler_gap)

if args.mode == "noiseless":

    assert results_perfect["bit_errors"] == 0
    assert results_estimated["bit_errors"] == 0

# Verify GPU or CPU placement

assert h_true.device == torch.device(device)
assert h_ls.device == h_true.device
assert y.device == h_true.device

assert x_perfect.device == h_true.device
assert x_estimated.device == h_true.device

print("\nCHANNEL ESTIMATION LINK VERIFIED")

#-------------------------
import json

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

output_dir = Path("results/step3")
output_dir.mkdir(parents=True, exist_ok=True)

tag = (
    f"{args.mode}_{args.device}_"
    f"{args.ebno:g}dB_B{batch_size}_seed{args.seed}"
)

# Save numerical evidence

summary = {
    "device": device,
    "mode": args.mode,
    "ebno_db": args.ebno,
    "batch_size": batch_size,
    "seed": args.seed,
    "channel_mse": channel_mse.item(),
    "theoretical_channel_mse": theoretical_mse.item(),
    "noise_variance": no.item(),
    "perfect_csi": results_perfect,
    "estimated_csi": results_estimated,
}

json_path = output_dir / f"csi_{tag}.json"

with json_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

# Compare channel estimates for one realization

true_curve = (
    h_true_siso[0, 0].abs().cpu().numpy()
)

estimated_curve = (
    h_ls_siso[0, 0].abs().cpu().numpy()
)

subcarriers = (
    active_indices.cpu().numpy() - fft_size // 2
)

plt.figure(figsize=(9, 4))

plt.plot(
    subcarriers,
    true_curve,
    label="True channel",
)

plt.plot(
    subcarriers,
    estimated_curve,
    "--",
    label="LS estimated channel",
)

plt.xlabel("Subcarrier index")
plt.ylabel("Channel amplitude")
plt.title(f"Channel estimation at {args.ebno:g} dB")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

figure_path = output_dir / f"csi_channel_{tag}.png"

plt.savefig(figure_path, dpi=200)
plt.close()

print("JSON saved:", json_path.resolve())
print("Figure saved:", figure_path.resolve())