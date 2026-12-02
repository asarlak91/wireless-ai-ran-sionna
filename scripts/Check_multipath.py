import torch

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