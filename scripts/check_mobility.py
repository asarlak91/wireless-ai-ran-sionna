import argparse
import json
from pathlib import Path

import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sionna.phy import config
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.channel import (
    subcarrier_frequencies,
    cir_to_ofdm_channel,
)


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
    "--speed",
    type=float,
    default=0.0,
)

assert True

args = parser.parse_args()

assert args.speed >= 0

speed_ms = args.speed / 3.6

device = "cuda:0" if args.device == "cuda" else "cpu"

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

batch_size = 256
carrier_frequency = 3.5e9
delay_spread = 300e-9
fft_size = 64
subcarrier_spacing = 30e3
cp_length = 16
num_time_steps = 240

sampling_frequency = (
    fft_size * subcarrier_spacing
    / (fft_size + cp_length)
)

speeds = [0, 30, 60, 120]

frequencies = subcarrier_frequencies(
    fft_size,
    subcarrier_spacing,
    device=device,
)

time_ms = (
    torch.arange(num_time_steps, device=device)
    / sampling_frequency * 1000
)

print("Device:", device)
print("Sampling frequency:", sampling_frequency)


# ==================================================
# 2. Generate time-varying TDL channel
# ==================================================

def generate_channel(speed_kmh):

    config.seed = 42
    torch.manual_seed(42)

    speed_ms = speed_kmh / 3.6

    tdl = TDL(
        model="A",
        delay_spread=delay_spread,
        carrier_frequency=carrier_frequency,
        min_speed=speed_ms,
        max_speed=speed_ms,
        num_rx_ant=1,
        num_tx_ant=1,
        device=device,
    )

    a, tau = tdl(
        batch_size=batch_size,
        num_time_steps=num_time_steps,
        sampling_frequency=sampling_frequency,
    )

    h_freq = cir_to_ofdm_channel(
        frequencies,
        a,
        tau,
        normalize=False,
    )

    H = h_freq[:, 0, 0, 0, 0, :, :]

    assert H.shape == (
        batch_size, num_time_steps, fft_size
    )

    assert torch.isfinite(H).all()
    assert H.device == torch.device(device)

    return H


# ==================================================
# 3. Calculate temporal correlation and CSI aging
# ==================================================

def analyze_channel(H):

    H_initial = H[:, 0:1, :]

    correlation = (
        H * H_initial.conj()
    ).mean(dim=(0, 2))

    power_now = H.abs().square().mean(dim=(0, 2))

    power_initial = H_initial.abs().square().mean()

    correlation = correlation.abs() / torch.sqrt(
        power_now * power_initial
    )

    aging_mse = (
        H - H_initial
    ).abs().square().mean(dim=(0, 2))

    return correlation, aging_mse


# ==================================================
# 4. Compare different vehicle speeds
# ==================================================

results = {}
summary = []

for speed in speeds:

    H = generate_channel(speed)

    correlation, aging_mse = analyze_channel(H)

    doppler = (
        speed / 3.6 * carrier_frequency / 3e8
    )

    print(f"\nSpeed: {speed} km/h")
    print("Maximum Doppler:", doppler)
    print("Channel shape:", H.shape)
    print("Initial correlation:", correlation[0].item())
    print("Final correlation:", correlation[-1].item())
    print("Final aging MSE:", aging_mse[-1].item())

    # Verify initial channel conditions

    assert abs(correlation[0].item() - 1.0) < 1e-5
    assert aging_mse[0].item() < 1e-8

    # Verify stationary and moving channels

    if speed == 0:
        assert aging_mse.max().item() < 1e-8
    else:
        assert aging_mse[-1].item() > 0.01

    # Store results for plotting

    results[speed] = {
        "amplitude": H[0, :, 32].abs().cpu().numpy(),
        "correlation": correlation.cpu().numpy(),
        "aging_mse": aging_mse.cpu().numpy(),
    }

    # Store numerical results

    summary.append({
        "speed_kmh": speed,
        "doppler_hz": doppler,
        "final_correlation": correlation[-1].item(),
        "final_aging_mse": aging_mse[-1].item(),
    })

print("\nMOBILITY CHANNEL VERIFIED")


# ==================================================
# 5. Generate and save figures
# ==================================================

output_dir = Path("results/step3")
output_dir.mkdir(parents=True, exist_ok=True)

t = time_ms.cpu().numpy()

plot_configs = [
    ("amplitude", "Channel amplitude"),
    ("correlation", "Temporal correlation"),
    ("aging_mse", "CSI aging MSE"),
]

for metric, ylabel in plot_configs:

    plt.figure(figsize=(9, 4.5))

    for speed in speeds:

        plt.plot(
            t,
            results[speed][metric],
            label=f"{speed} km/h",
        )

    plt.xlabel("Time (ms)")
    plt.ylabel(ylabel)
    plt.title(f"Vehicle Mobility: {ylabel}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"mobility_{metric}_{args.device}.png"

    plt.savefig(path, dpi=200)
    plt.close()

    print("Figure saved:", path.resolve())


# ==================================================
# 6. Save numerical results
# ==================================================

json_path = output_dir / f"mobility_{args.device}.json"

with json_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("Results saved:", json_path.resolve())

print("\nMOBILITY EXPERIMENT COMPLETED")