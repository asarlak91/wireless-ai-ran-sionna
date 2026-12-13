import torch
from sionna.phy.mapping import BinarySource, Mapper

# step 3B.1: Frequency response of a two-path channel

fft_size = 64
delay_samples = 4

direct_gain = 1.0
reflected_gain = 0.6

#frequency indices: -32 to +31
k = torch.arange(-fft_size // 2, fft_size // 2)

# channel frequency response
phase = -2j * torch.pi * k * delay_samples / fft_size

H = direct_gain + reflected_gain * torch.exp(phase)

# channel amplitude on each subcarrier
amplitude = torch.abs(H)

print(f'channel frequency response shape: {H.shape}')
print(f'minimum channel amplitude: {amplitude.min().item()}')
print(f'maximum channel amplitude: {amplitude.max().item()}')
print(f'Amplitude at center subcarrier: {amplitude[32].item()}')

assert H.shape == (64,)
assert amplitude.max() > amplitude.min()

print("TWO-PATH CHANNEL VERIFIED.")


# Generate transmitted QPSK symbols

source = BinarySource(device="cpu")

mapper = Mapper(constellation_type = "qam",
    num_bits_per_symbol=2,
    device="cpu",
)

num_bits = fft_size * 2

bits = source([1, num_bits])

x = mapper(bits).reshape(fft_size)

print("Bits shape:", bits.shape)
print("QPSK shape:", x.shape)
print("First five symbols:", x[:5])


# Apply the multipath channel

assert H.shape == x.shape

y = H * x

distortion = torch.abs(y - x)

print("Received shape:", y.shape)
print("Maximum channel distortion:", distortion.max().item())


# Zero-forcing equalization

assert torch.all(torch.abs(H) > 1e-6)

x_hat = y / H

error = torch.abs(x_hat - x)

max_error = error.max().item()

print(f'Recovered shape: {x_hat.shape}')
print(f'Maximum recovery error: {max_error}')

assert torch.allclose(x_hat, x, atol=1e-5, rtol=1e-5)

print("MULTIPATH EQUALIZATION VERIFIED")
















































