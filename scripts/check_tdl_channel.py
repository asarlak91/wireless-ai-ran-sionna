import argparse
import torch

from sionna.phy import config
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import (
    subcarrier_frequencies,
    cir_to_ofdm_channel,
)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cpu", "cuda"],
    default="cpu",
)

args = parser.parse_args()

device = "cuda:0" if args.device == "cuda" else "cpu"

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

config.seed = 42
torch.manual_seed(42)

batch_size = 4096
fft_size = 64
subcarrier_spacing = 30e3
cp_length = 16

carrier_frequency = 3.5e9
delay_spread = 300e-9

num_time_steps = 1

sampling_frequency = (
    fft_size * subcarrier_spacing
    / (fft_size + cp_length)
)

print("Device:", device)
print("Batch size:", batch_size)
print("Carrier frequency:", carrier_frequency)
print("Delay spread:", delay_spread)
print("Sampling frequency:", sampling_frequency)

#------------------ Construct the TDL-A channel model --------------------

tdl = TDL(
    model="A",
    delay_spread=delay_spread,
    carrier_frequency=carrier_frequency,
    min_speed=0.0,
    max_speed=0.0,
    num_rx_ant=1,
    num_tx_ant=1,
    precision="single",
    device=device,
    )

# Generate channel realizations

a, tau = tdl(
    batch_size=batch_size,
    num_time_steps=num_time_steps,
    sampling_frequency=sampling_frequency,
    )

print("\nTDL channel results")
print("Coefficients shape:", a.shape)
print("Delays shape:", tau.shape)
print("Coefficients dtype:", a.dtype)
print("Delays dtype:", tau.dtype)


# --------------- Extract the SISO channel coefficients -----------------

a_siso = a[:, 0, 0, 0, 0, :, 0]

tau_siso = tau[:, 0, 0, :]

print("\nSimplified tensors")
print("a_siso:", a_siso.shape)
print("tau_siso:", tau_siso.shape)

num_paths = a_siso.shape[1]

print("Number of paths:", num_paths)
print("First channel coefficients:", a_siso[0, :5])
print("First five delays (ns):", tau_siso[0, :5] * 1e9)

#----------- Calculate the average power delay profile -----------------

tap_power = torch.abs(a_siso) ** 2

mean_tap_power = tap_power.mean(dim=0)

total_power = mean_tap_power.sum()

print("Mean tap powers:", mean_tap_power)
print("Total average power:", total_power.item())

# Verify normalized average channel power

assert abs(total_power.item() - 1.0) < 0.10

print("TDL AVERAGE POWER VERIFIED")

#------------- Normalize the empirical tap powers ----------------

p = mean_tap_power / total_power

# TDL-A has the same tap delays across this batch

delays = tau_siso[0]

# Power-weighted mean delay

mean_delay = torch.sum(p * delays)

# RMS delay spread

rms_delay = torch.sqrt(torch.sum(p * (delays - mean_delay) ** 2))

print("\nDelay statistics")
print("Mean delay (ns):", mean_delay.item() * 1e9)
print("RMS delay spread (ns):", rms_delay.item() * 1e9)

assert abs(
    rms_delay.item() / delay_spread - 1.0
) < 0.15

print("TDL DELAY SPREAD VERIFIED")

#-------------- Generate the baseband subcarrier frequencies ----------------

frequencies = subcarrier_frequencies(
    fft_size,
    subcarrier_spacing,
    precision="single",
    device=device,
    )
    
# Convert the channel impulse response to OFDM

h_freq = cir_to_ofdm_channel(
    frequencies,
    a,
    tau,
    normalize=False,
    )

print("\nOFDM channel")
print("Frequencies shape:", frequencies.shape)
print("Full channel shape:", h_freq.shape)

# Extract the SISO frequency response

H = h_freq[:, 0, 0, 0, 0, 0, :]

print("Simplified channel shape:", H.shape)
print("First five coefficients:", H[0, :5])


#------------ Validate tensor shapes ------------

assert a.shape == (
    batch_size, 1, 1, 1, 1,
    num_paths, num_time_steps)

assert tau.shape == (
    batch_size, 1, 1, num_paths
)

assert H.shape == (batch_size, fft_size)

# Validate numerical values

assert torch.isfinite(a).all()
assert torch.isfinite(tau).all()
assert torch.isfinite(H).all()

assert (tau >= 0).all()

# Validate device placement

assert a.device == H.device
assert tau.device == H.device
assert frequencies.device == H.device

assert H.device == torch.device(device)

# Average channel frequency-domain power

channel_power = H.abs().square().mean()

print("Average OFDM channel power:", channel_power.item())

assert abs(channel_power.item() - 1.0) < 0.10

# Verify that realizations are different

assert not torch.allclose(H[0], H[1])

print("Channel device:", H.device)

print("\nTDL CHANNEL VERIFIED")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

output_dir = Path("results/step3")
output_dir.mkdir(parents=True, exist_ok=True)

# Plot the measured power delay profile

plt.figure(figsize=(9, 4))

plt.stem(
    delays.detach().cpu().numpy() * 1e9,
    mean_tap_power.detach().cpu().numpy(),
)

plt.xlabel("Delay (ns)")
plt.ylabel("Average tap power")
plt.title("TDL-A Power Delay Profile")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / f"tdl_pdp_{args.device}.png",
    dpi=200,
)

plt.close()

# Plot four independent channel realizations

plt.figure(figsize=(9, 4))

for i in range(4):
    plt.plot(
        frequencies.cpu().numpy() / 1e6,
        H[i].abs().cpu().numpy(),
        label=f"Realization {i + 1}",
    )

plt.xlabel("Baseband frequency (MHz)")
plt.ylabel("Channel amplitude")
plt.title("TDL-A Frequency Responses")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / f"tdl_frequency_{args.device}.png",
    dpi=200,
)

plt.close()

print("TDL figures saved.")

























