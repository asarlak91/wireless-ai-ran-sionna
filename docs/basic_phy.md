# Basic coded PHY — Step 2

This milestone implements a coded SISO AWGN link using
Sionna 2.2 and PyTorch.

## Communication chain

Information bits
-> 5G LDPC encoding
-> QPSK modulation
-> AWGN channel
-> soft demapping
-> LDPC decoding
-> BER and BLER

## Baseline configuration

- Information bits per block: 512
- Coded bits per block: 1024
- Code rate: 0.5
- Modulation: QPSK
- Decoder iterations: 20
- Channel: AWGN
- Devices: CPU and CUDA

## Reproduce

From the repository root:

PYTHONPATH=src python scripts/run_basic_phy.py --device cpu --ebno-db 0

PYTHONPATH=src python scripts/run_basic_phy.py --device cuda --ebno-db 5

## Automated tests

PYTHONPATH=src python -m pytest -v tests/test_basic_link.py

## Results

Representative results are saved in results/step2/.

These are finite Monte Carlo examples. Zero observed errors do
not establish zero underlying error probability.

Formal BLER-versus-SNR validation is planned for Step 4.
