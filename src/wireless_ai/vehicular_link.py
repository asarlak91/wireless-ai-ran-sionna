import json
import math
import random
from pathlib import Path

from wireless_ai.vehicular_env import VehicularEnv
from wireless_ai.phy_abstraction import predict_bler
from wireless_ai.link_adaptation import (
    LinkFeedback,
    select_mcs,
)


class VehicularLink:

    def __init__(
        self,
        seed=42,
        arrival_prob=0.15,
        csi_delay=2,
        target_bler=0.1,
        table_path="results/step5/extended/bler_tables.json",
    ):

        self.env = VehicularEnv(
            seed=seed,
            arrival_prob=arrival_prob,
        )

        self.channel_rng = random.Random(seed + 1)
        self.rx_rng = random.Random(seed + 2)

        data = json.loads(Path(table_path).read_text())

        self.table = data["tables"]["1_estimated"]
        self.mcs = "1_estimated"

        self.payload_bits = {
            self.mcs: self.table["information_bits"]
        }

        self.block_bytes = (
            self.payload_bits[self.mcs] // 8
        )

        self.target_bler = target_bler

        self.feedback = [
            LinkFeedback(csi_delay, target_bler)
            for _ in range(self.env.n)
        ]

        self.fading = [0.0] * self.env.n

    def bler(self, mcs, sinr_db):

        if mcs != self.mcs:
            raise ValueError("Uncalibrated MCS")

        probability, _ = predict_bler(
            sinr_db, self.table
        )

        return float(probability)

    def _channel(self):

        sinr = []

        for v, position in enumerate(
            self.env.positions
        ):

            distance = math.hypot(
                position - 100.0, 25.0
            )

            mean_db = 8.0 - 10.0 * math.log10(
                1.0 + (distance / 50.0) ** 2
            )

            self.fading[v] = (
                0.85 * self.fading[v]
                + self.channel_rng.gauss(0, 2)
            )

            value = mean_db + self.fading[v]

            # Remain within calibration coverage
            value = max(
                self.table["sinr_db"][0],
                min(self.table["sinr_db"][-1], value)
            )

            sinr.append(value)

        return sinr

    def step(self, policy):

        env = self.env
        t = env.time_ms

        env.generate_arrivals()

        actual_sinr = self._channel()

        draws = [
            self.rx_rng.random()
            for _ in range(env.n)
        ]

        observations = []

        for v in range(env.n):

            link = self.feedback[v]

            link.report_csi(t, actual_sinr[v])
            link.advance(t)

            observations.append({
                "vehicle": v,
                **link.observe(t),
            })

        # Construct scheduler-visible candidates
        candidates = []

        for v in env.eligible():

            obs = observations[v]
            packet = env.queues[v][0]

            mcs = select_mcs(
                obs,
                self.payload_bits,
                self.bler,
                self.target_bler,
            )

            if mcs is None:
                continue

            adjusted = (
                obs["csi_db"]
                + obs["olla_offset_db"]
            )

            predicted_bler = self.bler(
                mcs, adjusted
            )

            remaining = (
                packet.size_bytes
                - packet.received_bytes
            )

            block_bytes = min(
                remaining, self.block_bytes
            )

            candidates.append({
                **obs,
                "mcs": mcs,
                "remaining_bytes": remaining,
                "block_bytes": block_bytes,
                "deadline_slack_ms":
                    packet.deadline_ms - t,
                "queue_length": len(env.queues[v]),
                "predicted_bler": predicted_bler,
                "predicted_goodput_bits":
                    8 * block_bytes * (1 - predicted_bler),
            })

        # Policy sees available information only
        allowed = {
            c["vehicle"]: c.copy()
            for c in candidates
        }

        selected = list(policy(
            [c.copy() for c in candidates],
            env.n_groups,
        ))

        if not set(selected).issubset(allowed):
            raise ValueError("Ineligible vehicle")

        transmissions = []

        def receive(v, group, packet):

            candidate = allowed[v]

            actual_bler = self.bler(
                candidate["mcs"],
                actual_sinr[v],
            )

            success = draws[v] >= actual_bler

            self.feedback[v].report_ack(
                t, success
            )

            transmissions.append({
                "vehicle": v,
                "group": group,
                "mcs": candidate["mcs"],
                "actual_bler": actual_bler,
                "predicted_bler":
                    candidate["predicted_bler"],
                "success": success,
            })

            return (
                candidate["block_bytes"]
                if success else 0
            )

        result = env.step(selected, receive)

        result.update({
            "slot": t,
            "observations": observations,
            "candidates": candidates,
            "actual_sinr_db": actual_sinr,
            "transmissions": transmissions,
        })

        return result