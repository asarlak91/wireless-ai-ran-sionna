import math
from dataclasses import dataclass

import numpy as np
import torch

from sionna.phy import config
from sionna.phy.mapping import BinarySource, Mapper, Demapper
from sionna.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder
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


# 1. Simulation configuration

@dataclass(frozen=True)
class PHYConfig:
    antennas: int = 1
    speed_kmh: float = 0.0
    device: str = "cpu"
    seed: int = 42
    fft_size: int = 64
    num_symbols: int = 14
    subcarrier_spacing: float = 30e3
    carrier_frequency: float = 3.5e9
    delay_spread: float = 300e-9
    cp_length: int = 16
    bits_per_symbol: int = 2
    code_rate: float = 0.5


# 2. Initialize the reusable PHY

class WirelessPHY:

    def __init__(
        self,
        antennas=1,
        speed_kmh=0.0,
        device="cpu",
        seed=42,
    ):
        if antennas not in (1, 2):
            raise ValueError("Use 1 or 2 antennas")

        if not math.isfinite(speed_kmh) or speed_kmh < 0:
            raise ValueError("Invalid vehicle speed")

        if device == "cuda":
            device = "cuda:0"

        if device not in ("cpu", "cuda:0"):
            raise ValueError("Use cpu or cuda")

        if device == "cuda:0" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        self.cfg = PHYConfig(
            antennas=antennas,
            speed_kmh=speed_kmh,
            device=device,
            seed=seed,
        )

        self.device = device
        self.streams = antennas
        self.power_scale = 1 / math.sqrt(antennas)

        config.seed = seed
        torch.manual_seed(seed)

        # OFDM grid

        self.rg = self.make_grid(antennas)

        # SISO reference for common noise convention

        self.reference_rg = self.make_grid(1)

        self.num_data_symbols = int(
            self.rg.num_data_symbols
        )

        self.n = self.num_data_symbols * 2
        self.k = int(self.n * 0.5)

        # Transmitter

        self.source = BinarySource(device=device)

        self.encoder = LDPC5GEncoder(
            k=self.k,
            n=self.n,
            num_bits_per_symbol=2,
            device=device,
        )

        self.mapper = Mapper(
            constellation_type="qam",
            num_bits_per_symbol=2,
            device=device,
        )

        self.rg_mapper = ResourceGridMapper(
            self.rg,
            device=device,
        )

        # Mobile TDL-A channel

        speed_ms = speed_kmh / 3.6

        tdl = TDL(
            model="A",
            delay_spread=self.cfg.delay_spread,
            carrier_frequency=self.cfg.carrier_frequency,
            min_speed=speed_ms,
            max_speed=speed_ms,
            num_rx_ant=antennas,
            num_tx_ant=antennas,
            device=device,
        )

        self.channel = OFDMChannel(
            channel_model=tdl,
            resource_grid=self.rg,
            normalize_channel=False,
            return_channel=True,
            device=device,
        )

        # Channel estimation

        self.estimator = LSChannelEstimator(
            resource_grid=self.rg,
            interpolation_type="lin",
            device=device,
        )

        self.active_indices = torch.as_tensor(
            self.rg.effective_subcarrier_ind,
            dtype=torch.long,
            device=device,
        )

        # Receiver

        sm = StreamManagement(
            np.array([[1]]),
            num_streams_per_tx=antennas,
        )

        self.equalizer = LMMSEEqualizer(
            resource_grid=self.rg,
            stream_management=sm,
            device=device,
        )

        self.demapper = Demapper(
            demapping_method="app",
            constellation_type="qam",
            num_bits_per_symbol=2,
            hard_out=False,
            device=device,
        )

        self.decoder = LDPC5GDecoder(
            self.encoder,
            num_iter=20,
            return_infobits=True,
            hard_out=True,
            device=device,
        )

    # 3. Reusable resource-grid function

    def make_grid(self, streams):

        return ResourceGrid(
            num_ofdm_symbols=self.cfg.num_symbols,
            fft_size=self.cfg.fft_size,
            subcarrier_spacing=self.cfg.subcarrier_spacing,
            num_tx=1,
            num_streams_per_tx=streams,
            cyclic_prefix_length=self.cfg.cp_length,
            num_guard_carriers=(5, 6),
            dc_null=True,
            pilot_pattern="kronecker",
            pilot_ofdm_symbol_indices=[2, 11],
            device=self.device,
        )

    # 4. Deterministic channel for correctness tests

    def sanity_channel(self, x_tx):

        if self.streams == 1:
            matrix = [[1.0]]
        else:
            matrix = [
                [1.0, 0.5],
                [0.2, 1.0],
            ]

        H = torch.tensor(
            matrix,
            dtype=torch.complex64,
            device=self.device,
        )

        y = torch.einsum(
            "rt,btsk->brsk",
            H,
            x_tx[:, 0],
        ).unsqueeze(1)

        h_freq = H.reshape(
            1, 1, self.streams,
            1, self.streams, 1, 1,
        ).expand(
            x_tx.shape[0],
            1,
            self.streams,
            1,
            self.streams,
            self.cfg.num_symbols,
            self.cfg.fft_size,
        )

        return y, h_freq

    # 5. Evaluate decoded information

    def evaluate(self, b, x, symbols, noise, raw):

        assert torch.isfinite(symbols).all()
        assert torch.isfinite(noise).all()
        assert (noise > 0).all()

        llr = self.demapper(symbols, noise)

        assert torch.isfinite(llr).all()

        b_hat = self.decoder(llr)

        assert b_hat.shape == b.shape

        errors = b_hat != b
        failed_blocks = errors.any(dim=-1)

        bit_errors = errors.sum().item()
        block_errors = failed_blocks.sum().item()

        # Unit-energy QPSK:
        # SINR = symbol energy / effective noise

        sinr = noise.reciprocal()

        metrics = {
            "ber": bit_errors / b.numel(),
            "bler": block_errors / failed_blocks.numel(),
            "bit_errors": bit_errors,
            "block_errors": block_errors,
            "total_bits": b.numel(),
            "total_blocks": failed_blocks.numel(),
            "symbol_mse": (
                symbols - x
            ).abs().square().mean().item(),
            "mean_sinr_db": (
                10 * torch.log10(sinr.mean())
            ).item(),
            "delivered_bits_per_grid": (
                (failed_blocks.numel() - block_errors)
                * self.k / b.shape[0]
            ),
        }

        if raw:
            metrics["block_failures"] = failed_blocks
            metrics["sinr_linear"] = sinr

        return metrics

    # 6. Execute a complete wireless experiment

    @torch.no_grad()
    def run(
        self,
        batch_size=128,
        ebno_db=5.0,
        mode="tdl",
        return_tensors=False,
    ):
        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        if not math.isfinite(ebno_db):
            raise ValueError("Invalid Eb/N0")

        if mode not in ("sanity", "tdl"):
            raise ValueError("Invalid channel mode")

        # Generate and encode information

        b = self.source(
            [batch_size, 1, self.streams, self.k]
        )

        c = self.encoder(b)
        x = self.mapper(c)
        x_grid = self.rg_mapper(x)

        # Equal total transmit power

        x_tx = x_grid * self.power_scale

        tx_power = (
            x_tx.abs().square().sum(dim=2).mean()
        )

        no = ebnodb2no(
            ebno_db=ebno_db,
            num_bits_per_symbol=2,
            coderate=0.5,
            resource_grid=self.reference_rg,
            device=self.device,
        )

        # Apply channel

        if mode == "sanity":
            y, h_freq = self.sanity_channel(x_tx)
            no = torch.zeros_like(no)
            no_receiver = torch.full_like(no, 1e-4)
        else:
            y, h_freq = self.channel(x_tx, no)
            no_receiver = no

        h_true = (
            h_freq * self.power_scale
        ).index_select(-1, self.active_indices)

        # Practical CSI estimation

        h_ls, err_var = self.estimator(y, no)

        assert h_ls.shape == h_true.shape
        assert y.device == torch.device(self.device)
        assert h_ls.device == y.device

        channel_mse = (
            h_ls - h_true
        ).abs().square().mean()

        # Perfect CSI receiver

        x_perfect, noise_perfect = self.equalizer(
            y,
            h_true,
            torch.zeros_like(h_true.real),
            no_receiver,
        )

        # Estimated CSI receiver

        x_estimated, noise_estimated = self.equalizer(
            y,
            h_ls,
            err_var,
            no_receiver,
        )

        assert x_perfect.shape == x.shape
        assert x_estimated.shape == x.shape

        # Deterministic correctness

        if mode == "sanity":

            torch.testing.assert_close(
                h_ls,
                h_true,
                rtol=1e-4,
                atol=1e-5,
            )

            for recovered in (x_perfect, x_estimated):

                torch.testing.assert_close(
                    recovered,
                    x,
                    rtol=1e-3,
                    atol=1e-3,
                )

        # Communication metrics

        perfect = self.evaluate(
            b, x, x_perfect, noise_perfect,
            return_tensors,
        )

        estimated = self.evaluate(
            b, x, x_estimated, noise_estimated,
            return_tensors,
        )

        return {
            "device": self.device,
            "antennas": self.streams,
            "speed_kmh": self.cfg.speed_kmh,
            "reference_ebno_db": ebno_db,
            "mode": mode,
            "batch_size": batch_size,
            "information_bits_per_stream": self.k,
            "information_bits_per_grid":
                self.k * self.streams,
            "coded_bits_per_stream": self.n,
            "noise_variance": no.item(),
            "tx_power": tx_power.item(),
            "channel_mse": channel_mse.item(),
            "perfect": perfect,
            "estimated": estimated,
        }