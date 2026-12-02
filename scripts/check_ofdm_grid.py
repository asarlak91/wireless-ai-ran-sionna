from sionna.phy.ofdm import  (
    ResourceGrid,
    ResourceGridMapper,
    OFDMModulator,
    OFDMDemodulator,
)
from sionna.phy.mapping import BinarySource, Mapper
import torch

# Defining a single transmission OFDM resource grid

grid = ResourceGrid(
    num_ofdm_symbols = 14,
    fft_size = 64,
    subcarrier_spacing = 30_000,
    num_tx = 1,
    num_streams_per_tx = 1,
    cyclic_prefix_length = 16,
    num_guard_carriers = (5, 6),
    dc_null = True,
    pilot_pattern = "kronecker",
    pilot_ofdm_symbol_indices = [2,11],
    device = "cpu"
)

# evaluate the constructed resource grid
grid_types = grid.build_type_grid()

print(f'Grid Shape: {grid_types.shape}')
print(f'Total elements: {grid_types.numel()}')
print(f'Data elements: {grid.num_data_symbols}')

# Mapping QPSK data to the OFDM grid
batch_size = 1
bits_per_symbol = 2

source = BinarySource(device="cpu")
qam_mapper = Mapper("qam", bits_per_symbol, device="cpu")
rg_mapper = ResourceGridMapper(grid, device="cpu")

num_bits = grid.num_data_symbols * bits_per_symbol

bits = source([batch_size, 1, 1, num_bits])
symbols = qam_mapper(bits)
ofdm_grid = rg_mapper(symbols)

print(f'Bits shape: {bits.shape}')
print(f'QPSK symbols shape: {symbols.shape}')
print(f'Mapped OFDM grid shape: {ofdm_grid.shape}')

# Check the mapped resource elements

types = grid_types[0, 0]
values = ofdm_grid[0, 0, 0]

data_mask = types == 0
pilot_mask = types == 1
guard_mask = types == 2
dc_mask = types == 3

print("\n Resource element counts")
print(f'data: {data_mask.sum().item()}')
print(f'Pilot: {pilot_mask.sum().item()}')
print(f'Guard: {guard_mask.sum().item()}')
print(f'DC: {dc_mask.sum().item()}')

# verify data symbols

mapped_data = values[data_mask]
original_data = symbols.reshape(-1)

assert torch.allclose(mapped_data, original_data)

# verify known pilot symbols

mapped_pilots = values[pilot_mask]
expected_pilots = grid.pilot_pattern.pilots.reshape(-1)

assert torch.allclose(mapped_pilots, expected_pilots)

# verify that guard and DC positions are unused

unused_mask = guard_mask | dc_mask

assert torch.all(values[unused_mask] == 0)

print(f'\n first five mapped QPSK symbols: {mapped_data[:5]}')
print(f'\n first five pilot symbols: {mapped_pilots[:5]}')
print(f'Resource mapped verified')

# OFDM modulation and demodulation

modulator = OFDMModulator(
    cyclic_prefix_length=16,
    device = "cpu"
)

demodulator = OFDMDemodulator(
    fft_size = 64,
    l_min = 0,
    cyclic_prefix_length=16,
    device="cpu"
)

# Convert frequency-domain symbols to time-domain samples
tx_waveform = modulator(ofdm_grid)

# Recover the frequency domain resource grid
recovered_grid = demodulator(tx_waveform)

print(f'\nOFDM modulation results')
print(f'Original grid: {ofdm_grid.shape}')
print(f'Time waveform: {tx_waveform.shape}')
print(f'Recovered grid: {recovered_grid.shape}')

# Verify numerical reconstruction
max_error = torch.max(
    torch.abs(ofdm_grid - recovered_grid)
).item()

print(f'Maximum reconstruction error: {max_error}')

assert torch.allclose(
    ofdm_grid,
    recovered_grid,
    atol = 1e-5,
)

print(f'OFDM MDULATION/DEMODULATION PASSED')

fft_size = 64
cp_length = 16
num_ofdm_symbols = 14

samples_per_symbol = fft_size + cp_length

# separate the waveform into 14 OFDM symbols
waveform_blocks = tx_waveform.reshape(
    1, 1, 1,
    num_ofdm_symbols,
    samples_per_symbol,
)

#First 16 samples of each transmitted symbol
prefix = waveform_blocks[..., :cp_length]

# Last 16 samples of each transmitted symbol
tail = waveform_blocks[..., -cp_length:]

# Compare the cyclic prefix with the copied tail
cp_error = torch.max(
    torch.abs(prefix - tail)
).item()

print(f'\nCyclic Prefix verification')
print(f'Waveform block shape: {waveform_blocks.shape}')
print(f'CP shape: {prefix.shape}')
print(f'Tail shape: {tail.shape}')
print(f'Maximum CP error: {cp_error}')

assert torch.allclose(prefix, tail, atol=1e-7)

print("Cyclic Prefix Verified")