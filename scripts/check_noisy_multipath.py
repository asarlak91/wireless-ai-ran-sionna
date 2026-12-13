import argparse
import torch

from sionna.phy import config
from sionna.phy.mapping import BinarySource, Mapper 
from sionna.phy.channel import AWGN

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

fft_size = 64
batch_size = 8192
delay = 4
reflection_gain = 0.6
noise_power = 0.1

print("Device:", device)
print("Batch size:", batch_size)
print("Noise power:", noise_power)

#---------- Construct the two-path channel --------------

k = torch.arange(
    -fft_size // 2,
    fft_size // 2,
    device=device,
    dtype=torch.float32,
)

H = 1 + reflection_gain * torch.exp(
    -1j * 2 * torch.pi * k * delay / fft_size
)

# Generate QPSK symbols

source = BinarySource(device=device)

mapper = Mapper(
    constellation_type="qam",
    num_bits_per_symbol=2,
    device=device,
)

bits = source([batch_size, fft_size * 2])

x = mapper(bits)

print("Channel shape:", H.shape)
print("Bits shape:", bits.shape)
print("QPSK shape:", x.shape)
print("QPSK dtype:", x.dtype)


#-------------- Apply frequency-selective fading -----------------

y_clean = H * x

# Verify the noiseless reference

assert torch.all(torch.abs(H) > 1e-6)
 
torch.testing.assert_close(y_clean/H, x, atol=1e-5, rtol=1e-5,)
 
# Add complex Gaussian noise

awgn = AWGN(device=device)

no = torch.tensor(noise_power, dtype=torch.float32, device=device,)

y = awgn(y_clean, no)

# Extract the actual added noise

w = y - y_clean

measured_noise = torch.mean(torch.abs(w) ** 2)

print("Received shape:", y.shape)
print("Measured noise power:", measured_noise.item())

assert abs(measured_noise.item() - noise_power) < 0.005

# Perfect-CSI zero-forcing equalization

x_hat = y / H

# Calculate symbol reconstruction error

error = x_hat - x

squared_error = torch.abs(error) ** 2

# Average over independent batches

mse_per_subcarrier = squared_error.mean(dim=0)

# Theoretical effective noise variance

theoretical_mse = no / torch.abs(H) ** 2

print("Recovered shape:", x_hat.shape)
print("Measured MSE shape:", mse_per_subcarrier.shape)
print("Theoretical MSE shape:", theoretical_mse.shape)


#------------- Identify weakest and strongest subcarriers --------------

weak_idx = torch.argmin(torch.abs(H)).item()
strong_idx = torch.argmax(torch.abs(H)).item()

print("\nWeakest subcarrier")
print("Index:", k[weak_idx].item())
print("Amplitude:", torch.abs(H[weak_idx]).item())
print("Measured MSE:", mse_per_subcarrier[weak_idx].item())
print("Theoretical MSE:", theoretical_mse[weak_idx].item())

print("\nStrongest subcarrier")
print("Index:", k[strong_idx].item())
print("Amplitude:", torch.abs(H[strong_idx]).item())
print("Measured MSE:", mse_per_subcarrier[strong_idx].item())
print("Theoretical MSE:", theoretical_mse[strong_idx].item())

# Verify statistical agreement

torch.testing.assert_close(mse_per_subcarrier, theoretical_mse, rtol=0.08, atol=0.0)

assert H.device == x.device
assert y.device == x.device
assert x_hat.device == x.device

print("\nTensor device:", x_hat.device)
print("NOISY MULTIPATH CHANNEL VERIFIED")



























