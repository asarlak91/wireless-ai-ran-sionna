import argparse
import csv
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wireless_ai.ofdm_link import WirelessPHY

from wireless_ai.phy_abstraction import (
    effective_sinr_db,
    fit_bler_table,
    predict_bler,
)


TRAIN_EBNO = [-5, 0, 5, 10, 15, 20, 25]
TEST_EBNO = [-2.5, 2.5, 7.5, 12.5, 17.5, 22.5]

TRAIN_SPEEDS = [0, 60]
TEST_SPEEDS = [0, 30, 60, 120]

RECEIVERS = ["perfect", "estimated"]
BETA = 1.0


# 1. Collect actual PHY observations

def collect_data(args, antennas, validation):

    speeds = TEST_SPEEDS if validation else TRAIN_SPEEDS
    ebnos = TEST_EBNO if validation else TRAIN_EBNO

    data = {receiver: [] for receiver in RECEIVERS}

    offset = 1000 if validation else 0

    for speed in speeds:

        seed = args.seed + offset + antennas * 100 + speed

        phy = WirelessPHY(
            antennas=antennas,
            speed_kmh=speed,
            device=args.device,
            seed=seed,
        )

        for ebno in ebnos:

            point = {
                r: {"x": [], "y": []}
                for r in RECEIVERS
            }

            for _ in range(args.batches):

                result = phy.run(
                    batch_size=args.batch_size,
                    ebno_db=ebno,
                    mode="tdl",
                    return_tensors=True,
                )

                for receiver in RECEIVERS:

                    metrics = result[receiver]

                    sinr = metrics["sinr_linear"]
                    failures = metrics["block_failures"]

                    effective = effective_sinr_db(
                        sinr, beta=BETA
                    )

                    assert effective.shape == failures.shape

                    point[receiver]["x"].append(
                        effective.cpu().numpy().ravel()
                    )

                    point[receiver]["y"].append(
                        failures.cpu().numpy().ravel()
                    )

            for receiver in RECEIVERS:

                data[receiver].append({
                    "speed": speed,
                    "ebno": ebno,
                    "seed": seed,
                    "x": np.concatenate(point[receiver]["x"]),
                    "y": np.concatenate(point[receiver]["y"]),
                })

            phase = "Validation" if validation else "Calibration"

            print(
                f"{phase} | {antennas}x{antennas} | "
                f"{speed} km/h | {ebno} dB",
                flush=True,
            )

    return data, asdict(phy.cfg)


# 2. Measure calibration error

def calibration_metrics(probabilities, outcomes):

    p = np.asarray(probabilities)
    y = np.asarray(outcomes, dtype=float)

    brier = np.mean((p - y)**2)

    # Expected calibration error: 10 probability bins
    bins = np.minimum((p * 10).astype(int), 9)

    ece = 0.0

    for i in range(10):

        mask = bins == i

        if mask.any():

            ece += (
                mask.mean()
                * abs(p[mask].mean() - y[mask].mean())
            )

    return {
        "brier_score": float(brier),
        "ece": float(ece),
        "observed_bler": float(y.mean()),
        "predicted_bler": float(p.mean()),
        "num_blocks": len(y),
    }


# 3. Evaluate on independent transmissions

def validate_table(table, points, antennas, receiver):

    rows = []
    predictions = []
    outcomes = []
    outside_masks = []

    for point in points:

        p, outside = predict_bler(point["x"], table)
        y = point["y"]

        split = (
            "seen_speed" if point["speed"] in TRAIN_SPEEDS
            else "unseen_speed"
        )

        rows.append({
            "antennas": antennas,
            "receiver": receiver,
            "split": split,
            "speed_kmh": point["speed"],
            "reference_ebno_db": point["ebno"],
            "seed": point["seed"],
            "blocks": len(y),
            "block_errors": int(y.sum()),
            "observed_bler": float(y.mean()),
            "predicted_bler": float(p.mean()),
            "absolute_error": float(
                abs(p.mean() - y.mean())
            ),
            "outside_rate": float(outside.mean()),
        })

        predictions.append(p)
        outcomes.append(y)
        outside_masks.append(outside)

    summaries = {}

    for split in ("seen_speed", "unseen_speed"):

        selected = [
            i for i, row in enumerate(rows)
            if row["split"] == split
        ]

        p = np.concatenate([predictions[i] for i in selected])
        y = np.concatenate([outcomes[i] for i in selected])

        summary = calibration_metrics(p, y)

        summary["point_mae"] = float(np.mean([
            rows[i]["absolute_error"]
            for i in selected
        ]))

        summary["outside_rate"] = float(np.concatenate([
            outside_masks[i] for i in selected
        ]).mean())

        summaries[split] = summary

    return rows, summaries


# 4. Save calibration and validation figures

def plot_results(tables, rows, output):

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for ax, (key, table) in zip(axes.flat, tables.items()):

        ax.scatter(
            table["sinr_db"],
            table["raw_bler"],
            label="Measured BLER",
            alpha=0.6,
        )

        ax.plot(
            table["sinr_db"],
            table["bler"],
            marker="o",
            label="Calibrated mapping",
        )

        ax.set_title(key)
        ax.set_xlabel("Effective SINR (dB)")
        ax.set_ylabel("BLER")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output / "sinr_bler_tables.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    for ax, key in zip(axes.flat, tables):

        antennas, receiver = key.split("_")

        for split in ("seen_speed", "unseen_speed"):

            selected = [
                r for r in rows
                if str(r["antennas"]) == antennas
                and r["receiver"] == receiver
                and r["split"] == split
            ]

            ax.scatter(
                [r["observed_bler"] for r in selected],
                [r["predicted_bler"] for r in selected],
                label=split,
                alpha=0.75,
            )

        ax.plot([0, 1], [0, 1], "k--", label="Ideal")

        ax.set_title(key)
        ax.set_xlabel("Observed BLER")
        ax.set_ylabel("Predicted BLER")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(output / "predicted_vs_observed.png", dpi=200)
    plt.close(fig)


# 5. Main calibration experiment

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda"
    )

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--output", default="results/step5")

    args = parser.parse_args()

    if args.batch_size <= 0 or args.batches <= 0:
        raise ValueError("Invalid simulation workload")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    tables = {}
    all_rows = []
    summaries = {}
    configurations = {}

    for antennas in (1, 2):

        # Calibration dataset
        train, cfg = collect_data(
            args, antennas, validation=False
        )

        configurations[str(antennas)] = cfg

        for receiver in RECEIVERS:

            key = f"{antennas}_{receiver}"

            x = np.concatenate([
                p["x"] for p in train[receiver]
            ])

            y = np.concatenate([
                p["y"] for p in train[receiver]
            ])

            tables[key] = fit_bler_table(x, y)

            tables[key].update({
                "antennas": antennas,
                "receiver": receiver,
                "beta": BETA,
                "modulation": "QPSK",
                "code_rate": 0.5,
                "information_bits": 624,
                "coded_bits": 1248,
                "channel": "TDL-A",
            })

        # Independent validation dataset
        test, _ = collect_data(
            args, antennas, validation=True
        )

        for receiver in RECEIVERS:

            key = f"{antennas}_{receiver}"

            rows, summary = validate_table(
                tables[key],
                test[receiver],
                antennas,
                receiver,
            )

            all_rows.extend(rows)
            summaries[key] = summary

    metadata = {
        "beta": BETA,
        "device": args.device,
        "torch_version": str(torch.__version__),
        "batch_size": args.batch_size,
        "batches": args.batches,
        "base_seed": args.seed,
        "validation_seed_offset": 1000,
        "train_ebno": TRAIN_EBNO,
        "test_ebno": TEST_EBNO,
        "train_speeds": TRAIN_SPEEDS,
        "test_speeds": TEST_SPEEDS,
        "configurations": configurations,
    }

    with (output / "bler_tables.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump({
            "metadata": metadata,
            "tables": tables,
        }, f, indent=4)

    with (output / "calibration_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(summaries, f, indent=4)

    with (output / "validation_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(all_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_rows)

    plot_results(tables, all_rows, output)

    print("\nCALIBRATION RESULTS")
    print(json.dumps(summaries, indent=4))

    print("\nResults saved:", output.resolve())
    print("STEP 5 EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()