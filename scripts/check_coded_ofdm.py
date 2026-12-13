import argparse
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
)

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
    default=64,
)

parser.add_argument(
    "--ebno",
    type=float,
    default=5.0,
)

parser.add_argument(
    "--mode",
    choices=["identity", "noiseless", "tdl"],
    default="identity",
)

args = parser.parse_args()

device = "cuda:0" if args.device == "cuda" else "cpu"

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

assert args.batch_size > 0

config.seed = 42
torch.manual_seed(42)

batch_size = args.batch_size
fft_size = 64
num_ofdm_symbols = 14
subcarrier_spacing = 30e3
cp_length = 16

num_bits_per_symbol = 2
code_rate = 0.5

print("Device:", device)
print("Batch size:", batch_size)
print("Channel mode:", args.mode)
print("Reference Eb/N0 (dB):", args.ebno)

#----------- Construct the OFDM resource grid --------------

rg = ResourceGrid(
    num_ofdm_symbols=num_ofdm_symbols,
    fft_size=fft_size,
    subcarrier_spacing=subcarrier_spacing,
    num_tx=1,
    num_streams_per_tx=1,
    cyclic_prefix_length=cp_length,
    num_guard_carriers=(5,6),
    dc_null=True,
    pilot_pattern="kronecker",
    pilot_ofdm_symbol_indices=[2,11],
    device=device,
)

num_data_symbols = int(rg.num_data_symbols)

n = num_data_symbols * num_bits_per_symbol

k = int(n * code_rate)

print("\nResource grid")
print("Data symbols:", num_data_symbols)
print("Information bits:", k)
print("Coded bits:", n)

assert num_data_symbols == 624
assert n == 1248
assert k == 624

#--------- Initialize transmitter components --------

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

# Generate information bits

b = source([batch_size, 1, 1, k])

# LDPC encoding

c = encoder(b)

# QPSK modulation

x = mapper(c)

# Map symbols onto OFDM resources

x_grid = rg_mapper(x)

print("\nTransmitter")
print("Information bits shape:", b.shape)
print("Coded bits shape:", c.shape)
print("QPSK symbols shape:", x.shape)
print("OFDM grid shape:", x_grid.shape)

assert b.shape == (batch_size, 1, 1, k)

assert c.shape == (batch_size, 1, 1, n)

assert x.shape == (
    batch_size, 1, 1, num_data_symbols
)

assert x_grid.shape == (
    batch_size, 1, 1,
    num_ofdm_symbols, fft_size
)

print("TRANSMITTER VERIFIED")

#----------- Initialize the statistical TDL channel ------------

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

# Calculate noise variance including OFDM overhead

no = ebnodb2no(
    ebno_db=args.ebno,
    num_bits_per_symbol=num_bits_per_symbol,
    coderate=code_rate,
    resource_grid=rg,
    device=device,
)

# Select the channel experiment

if args.mode == "identity":
    y = x_grid.clone()
    H = torch.ones_like(x_grid)

else:
    if args.mode == "noiseless":
        y, h_freq = channel(x_grid)
    else:
        y, h_freq = channel(x_grid, no)

    # Remove the singleton TX and TX antenna dimensions

    H = h_freq[:, :, :, 0, 0, :, :]

    print("Full channel shape:", h_freq.shape)

print("\nWireless channel")
print("Reference noise variance:", no.item())
print("Received grid shape:", y.shape)
print("SISO channel shape:", H.shape)

assert y.shape == x_grid.shape
assert H.shape == x_grid.shape

assert torch.isfinite(H).all()
assert torch.isfinite(y).all()

print("CHANNEL APPLICATION VERIFIED")

#----------- Identify the data resource elements -----------

grid_types = rg.build_type_grid()

data_mask = grid_types[0,0] == 0

print("\nData extraction")
print("Data mask shape:", data_mask.shape)
print("Number of data elements:", data_mask.sum().item())

assert data_mask.sum().item() == num_data_symbols

# Extract data symbols and corresponding channels

x_data = x_grid[:,0,0,:,:][:,data_mask]

y_data = y[:, 0, 0, :, :][:, data_mask]

h_data = H[:, 0, 0, :, :][:, data_mask]

# Verify data ordering against the original symbols

torch.testing.assert_close(x_data, x[:,0,0,:],)

print("Transmitted data shape:", x_data.shape)
print("Received data shape:", y_data.shape)
print("Data channel shape:", h_data.shape)

print("DATA EXTRACTION VERIFIED")

# Calculate channel power

channel_power = h_data.abs().square()

assert (channel_power > 0).all()

# Zero-forcing equalization

x_hat = y_data / h_data

# Calculate effective noise variance

if args.mode == "tdl":

    no_eff = no / channel_power

else:

    # Positive reference variance for noiseless demapping
    no_eff = torch.full_like(
        channel_power,
        0.01,
    )

# Verify receiver values

assert torch.isfinite(x_hat).all()
assert torch.isfinite(no_eff).all()

symbol_mse = (
    x_hat - x_data
).abs().square().mean()

print("\nEqualization")
print("Equalized symbols shape:", x_hat.shape)
print("Effective noise shape:", no_eff.shape)
print("Symbol MSE:", symbol_mse.item())

if args.mode != "tdl":

    torch.testing.assert_close(
        x_hat,
        x_data,
        rtol=1e-4,
        atol=1e-5,
    )

    print("NOISELESS SYMBOL RECOVERY VERIFIED")

print("EQUALIZATION VERIFIED")

#---------- Initialize soft demapper -----------

demapper = Demapper(
    demapping_method="app",
    constellation_type="qam",
    num_bits_per_symbol=num_bits_per_symbol,
    hard_out=False,
    device=device,
)

# Initialize LDPC decoder

decoder = LDPC5GDecoder(
    encoder,
    num_iter=20,
    return_infobits=True,
    hard_out=True,
    device=device,
)

# Convert equalized symbols into bit LLRs

llr = demapper(x_hat, no_eff)

# Restore transmitter and stream dimensions

llr = llr.reshape(batch_size, 1, 1, n)

# Recover the original information bits

b_hat = decoder(llr)

print("\nReceiver")
print("LLR shape:", llr.shape)
print("Decoded bits shape:", b_hat.shape)

assert torch.isfinite(llr).all()

assert llr.shape == c.shape
assert b_hat.shape == b.shape

print("RECEIVER VERIFIED")

#------------ Identify incorrect information bits ----------

bit_errors = b_hat != b

num_bit_errors = bit_errors.sum().item()

num_total_bits = b.numel()

ber = num_bit_errors / num_total_bits

# Identify unsuccessful blocks

block_errors = bit_errors.any(dim=-1)

num_block_errors = block_errors.sum().item()

num_blocks = block_errors.numel()

bler = num_block_errors / num_blocks

print("\nCommunication performance")
print("Total information bits:", num_total_bits)
print("Bit errors:", num_bit_errors)
print("Total blocks:", num_blocks)
print("Block errors:", num_block_errors)

print(f"BER: {ber:.8f}")
print(f"BLER: {bler:.8f}")

assert 0.0 <= ber <= 1.0
assert 0.0 <= bler <= 1.0

# Noiseless experiments must recover all bits

if args.mode != "tdl":

    assert num_bit_errors == 0
    assert num_block_errors == 0

# Check device placement

assert b.device == torch.device(device)
assert H.device == b.device
assert llr.device == b.device
assert b_hat.device == b.device

print("\nCODED OFDM LINK VERIFIED")