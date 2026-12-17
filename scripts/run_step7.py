import csv
import hashlib
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from wireless_ai.vehicular_link import VehicularLink
from wireless_ai.schedulers import (
    RoundRobin,
    MaxGoodput,
    ProportionalFair,
)


SEEDS = [42, 43, 44, 45, 46]
LOADS = [0.15, 0.35]
NUM_SLOTS = 1000
TX_POWER_W = 0.2

TABLE_PATH = Path(
    "results/step5/extended/bler_tables.json"
)

POLICIES = [
    RoundRobin,
    MaxGoodput,
    ProportionalFair,
]


def run_policy(policy_class, seed, arrival_prob):

    sim = VehicularLink(
        seed=seed,
        arrival_prob=arrival_prob,
        csi_delay=2,
        target_bler=0.1,
        table_path=TABLE_PATH,
    )

    n = sim.env.n

    scheduler = policy_class(
        n, k=sim.env.n_groups
    )

    total_bits = np.zeros(n)

    attempts = 0
    failures = 0

    channel_hash = hashlib.sha256()

    # Convert candidates to scheduler inputs
    def select(candidates, k):

        eligible = np.zeros(n, dtype=bool)
        predicted = np.zeros(n)

        for c in candidates:
            v = c["vehicle"]

            eligible[v] = True

            predicted[v] = c[
                "predicted_goodput_bits"
            ]

        selected = scheduler.select(
            eligible, predicted
        )

        assert len(selected) <= k
        assert len(selected) == len(set(selected))
        assert all(eligible[v] for v in selected)

        return selected

    # Run the vehicular simulation
    for _ in range(NUM_SLOTS):

        result = sim.step(select)

        channel_hash.update(
            np.asarray(
                result["actual_sinr_db"],
                dtype="<f8",
            ).tobytes()
        )

        transmissions = result["transmissions"]

        attempts += len(transmissions)

        failures += sum(
            not tx["success"]
            for tx in transmissions
        )

        delivered = np.zeros(n)

        for event in result["events"]:

            if event["outcome"] == "delivered":

                v = event["vehicle"]

                delivered[v] += (
                    8 * event["received_bytes"]
                )

        total_bits += delivered

        # Delivery feedback for the next decision
        if isinstance(scheduler, ProportionalFair):
            scheduler.update(delivered)

    # Calculate performance metrics
    summary = sim.env.summary()

    duration_s = (
        NUM_SLOTS * sim.env.slot_ms / 1000
    )

    bits = float(total_bits.sum())

    fairness = (
        bits ** 2
        / (n * np.square(total_bits).sum())
        if bits > 0 else 0.0
    )

    energy_j = (
        attempts
        * TX_POWER_W
        * sim.env.slot_ms / 1000
    )

    # Verify packet and payload accounting
    assert summary["generated"] == sum(
        summary[key]
        for key in [
            "delivered",
            "expired",
            "retry_dropped",
            "pending",
        ]
    )

    assert bits == summary["delivered_bytes"] * 8

    return {
        "policy": policy_class.__name__,
        "seed": seed,
        "arrival_prob": arrival_prob,
        "num_vehicles": n,
        "num_slots": NUM_SLOTS,
        "csi_delay_slots": 2,
        "target_bler": 0.1,
        "mcs": sim.mcs,
        "phy_block_bytes": sim.block_bytes,
        "tx_power_w": TX_POWER_W,
        **summary,
        "attempted_blocks": attempts,
        "failed_blocks": failures,
        "observed_bler": failures / max(attempts, 1),
        "timely_goodput_kbps": bits / duration_s / 1000,
        "deadline_delivery_ratio":
            summary["delivered"]
            / max(summary["generated"], 1),
        "jain_fairness": float(fairness),
        "radiated_energy_j": energy_j,
        "energy_per_bit_uj":
            energy_j * 1e6 / bits if bits > 0 else None,
        "channel_hash": channel_hash.hexdigest(),
        "table_hash": hashlib.sha256(
            TABLE_PATH.read_bytes()
        ).hexdigest(),
    }


def save_csv(path, rows):

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    rows = []

    for load in LOADS:

        for seed in SEEDS:

            paired = [
                run_policy(policy, seed, load)
                for policy in POLICIES
            ]

            # Verify paired experimental conditions
            assert len({
                r["generated"] for r in paired
            }) == 1

            assert len({
                r["channel_hash"] for r in paired
            }) == 1

            rows.extend(paired)

            print(
                f"Completed: load={load}, seed={seed}"
            )

    out = Path("results/step7")
    out.mkdir(parents=True, exist_ok=True)

    save_csv(out / "runs.csv", rows)

    metrics = [
        "timely_goodput_kbps",
        "deadline_delivery_ratio",
        "jain_fairness",
        "observed_bler",
        "radiated_energy_j",
        "energy_per_bit_uj",
    ]

    summaries = []

    for load in LOADS:

        for policy in POLICIES:

            group = [
                r for r in rows
                if r["arrival_prob"] == load
                and r["policy"] == policy.__name__
            ]

            result = {
                "policy": policy.__name__,
                "arrival_prob": load,
                "num_runs": len(group),
            }

            for metric in metrics:

                values = [
                    r[metric] for r in group
                    if r[metric] is not None
                ]

                result[metric + "_mean"] = (
                    mean(values) if values else None
                )

                result[metric + "_std"] = (
                    stdev(values)
                    if len(values) > 1 else None
                )

            summaries.append(result)

    save_csv(out / "summary.csv", summaries)

    print("\nBASELINE COMPARISON\n")

    for r in summaries:

        print(
            f"{r['policy']:18s} "
            f"Load={r['arrival_prob']:.2f} | "
            f"Goodput={r['timely_goodput_kbps_mean']:.2f} kbps | "
            f"Delivery={r['deadline_delivery_ratio_mean']:.2%} | "
            f"Fairness={r['jain_fairness_mean']:.4f}"
        )

    print("\nAll paired scenario checks passed.")
    print("Results saved to:", out)


if __name__ == "__main__":
    main()