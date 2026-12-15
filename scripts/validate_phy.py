import argparse
import csv
import json
import math
import platform
import time

from pathlib import Path
from dataclasses import asdict
from statistics import NormalDist, median
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import torch
import sionna
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wireless_ai.ofdm_link import WirelessPHY


# ==================================================
# 1. Configuration
# ==================================================

EBNO_VALUES = [0, 5, 10, 15, 20]

CPU_EBNO_VALUES = [5, 15]

SCENARIOS = [
    ("Stationary SISO", 1, 0),
    ("Mobile SISO", 1, 60),
    ("Stationary MIMO", 2, 0),
    ("Mobile MIMO", 2, 60),
]

RECEIVERS = ["perfect", "estimated"]

OUTPUT = Path("results/step4")


def save_csv(path, rows):

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path.resolve())


# ==================================================
# 2. Statistical confidence intervals
# ==================================================

def wilson_interval(errors, trials, z):

    p = errors / trials

    denominator = 1 + z**2 / trials

    center = (
        p + z**2 / (2 * trials)
    ) / denominator

    margin = (
        z * math.sqrt(
            p * (1 - p) / trials
            + z**2 / (4 * trials**2)
        )
        / denominator
    )

    return (
        max(0.0, center - margin),
        min(1.0, center + margin),
    )


def bler_interval(stream_errors, num_grids):

    num_streams = len(stream_errors)

    # Bonferroni-adjusted intervals across streams.
    # Does not require independent MIMO streams.

    z = NormalDist().inv_cdf(
        1 - 0.05 / (2 * num_streams)
    )

    intervals = [
        wilson_interval(
            errors, num_grids, z
        )
        for errors in stream_errors
    ]

    lower = np.mean([v[0] for v in intervals])
    upper = np.mean([v[1] for v in intervals])

    return float(lower), float(upper)


# ==================================================
# 3. Evaluate one wireless configuration
# ==================================================

def evaluate_point(
    phy, name, device, ebno, batch_size, batches
):

    streams = phy.streams

    totals = {
        receiver: {
            "bit_errors": 0,
            "total_bits": 0,
            "block_errors": 0,
            "total_blocks": 0,
            "stream_errors": np.zeros(
                streams, dtype=np.int64
            ),
        }
        for receiver in RECEIVERS
    }

    channel_mse = []

    # Repeated independent channel batches

    for _ in range(batches):

        result = phy.run(
            batch_size=batch_size,
            ebno_db=ebno,
            mode="tdl",
            return_tensors=True,
        )

        channel_mse.append(
            result["channel_mse"]
        )

        for receiver in RECEIVERS:

            metrics = result[receiver]
            total = totals[receiver]

            for key in (
                "bit_errors",
                "total_bits",
                "block_errors",
                "total_blocks",
            ):
                total[key] += metrics[key]

            failures = metrics["block_failures"]

            stream_errors = (
                failures.sum(dim=(0, 1))
                .cpu().numpy()
            )

            total["stream_errors"] += stream_errors

    rows = []

    num_grids = batch_size * batches

    for receiver in RECEIVERS:

        total = totals[receiver]

        assert total["total_blocks"] == (
            num_grids * streams
        )

        assert total["block_errors"] == int(
            total["stream_errors"].sum()
        )

        ber = (
            total["bit_errors"]
            / total["total_bits"]
        )

        bler = (
            total["block_errors"]
            / total["total_blocks"]
        )

        lower, upper = bler_interval(
            total["stream_errors"],
            num_grids,
        )

        assert 0 <= ber <= bler <= 1
        assert lower <= bler <= upper

        rows.append({
            "scenario": name,
            "device": device,
            "antennas": streams,
            "speed_kmh": phy.cfg.speed_kmh,
            "reference_ebno_db": ebno,
            "receiver": receiver,
            "seed": phy.cfg.seed,
            "batch_size": batch_size,
            "batches": batches,
            "independent_grids": num_grids,
            "total_bits": total["total_bits"],
            "bit_errors": total["bit_errors"],
            "total_blocks": total["total_blocks"],
            "block_errors": total["block_errors"],
            "ber": ber,
            "bler": bler,
            "bler_ci_lower": lower,
            "bler_ci_upper": upper,
            "channel_mse": float(
                np.mean(channel_mse)
            ),
        })

        print(
            f"{device:4s} | {name:16s} | "
            f"{ebno:2g} dB | {receiver:9s} | "
            f"BER={ber:.6f} | BLER={bler:.6f} | "
            f"errors={total['block_errors']}/"
            f"{total['total_blocks']}"
        )

    return rows


# ==================================================
# 4. CPU/GPU performance benchmarking
# ==================================================

def synchronize(device):

    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_device(device, batch_sizes, seed):

    phy = WirelessPHY(
        antennas=2,
        speed_kmh=60,
        device=device,
        seed=seed,
    )

    rows = []

    warmups = 2
    repetitions = 5

    for batch_size in batch_sizes:

        # Warm up the simulator

        for _ in range(warmups):

            phy.run(
                batch_size=batch_size,
                ebno_db=5,
                mode="tdl",
            )

        synchronize(device)

        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        times = []

        # Measure completed executions

        for _ in range(repetitions):

            synchronize(device)

            start = time.perf_counter()

            phy.run(
                batch_size=batch_size,
                ebno_db=5,
                mode="tdl",
            )

            synchronize(device)

            elapsed = time.perf_counter() - start

            times.append(elapsed)

        latency = median(times)

        peak_allocated = None
        peak_reserved = None

        if device == "cuda":

            peak_allocated = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved()
                / 1024**2
            )

        rows.append({
            "device": device,
            "antennas": 2,
            "speed_kmh": 60,
            "reference_ebno_db": 5,
            "batch_size": batch_size,
            "warmups": warmups,
            "repetitions": repetitions,
            "median_latency_ms": latency * 1000,
            "min_latency_ms": min(times) * 1000,
            "max_latency_ms": max(times) * 1000,
            "grids_per_second": batch_size / latency,
            "peak_allocated_mib": peak_allocated,
            "peak_reserved_mib": peak_reserved,
            "timing_samples_ms": json.dumps(
                [t * 1000 for t in times]
            ),
        })

        print(
            f"Benchmark {device} | "
            f"B={batch_size} | "
            f"{latency * 1000:.2f} ms | "
            f"{batch_size / latency:.2f} grids/s"
        )

    return rows


# ==================================================
# 5. Generate scientific figures
# ==================================================

def plot_curves(rows, metric):

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 8)
    )

    for ax, (name, _, _) in zip(
        axes.flat, SCENARIOS
    ):

        for receiver in RECEIVERS:

            selected = [
                row for row in rows
                if row["scenario"] == name
                and row["receiver"] == receiver
                and row["device"] == "cuda"
            ]

            selected.sort(
                key=lambda row:
                    row["reference_ebno_db"]
            )

            x = np.array([
                r["reference_ebno_db"]
                for r in selected
            ])

            y = np.array([
                r[metric] for r in selected
            ])

            line, = ax.plot(
                x, y,
                marker="o",
                label=f"{receiver.capitalize()} CSI",
            )

            if metric == "bler":

                lower = [
                    r["bler_ci_lower"]
                    for r in selected
                ]

                upper = [
                    r["bler_ci_upper"]
                    for r in selected
                ]

                ax.fill_between(
                    x, lower, upper,
                    alpha=0.16,
                    color=line.get_color(),
                )

        ax.set_title(name)
        ax.set_xlabel("Reference Eb/N0 (dB)")
        ax.set_ylabel(metric.upper())

        # Log-like scale that also displays zero

        ax.set_yscale(
            "symlog", linthresh=1e-4
        )

        ax.set_ylim(0, 1.05)
        ax.set_xticks(EBNO_VALUES)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"WirelessAI-RAN: {metric.upper()} Validation"
    )

    fig.tight_layout()

    path = OUTPUT / f"phy_{metric}_curves.png"

    fig.savefig(path, dpi=200)
    plt.close(fig)

    print("Figure saved:", path.resolve())


def plot_benchmark(rows):

    cpu = {
        r["batch_size"]: r
        for r in rows if r["device"] == "cpu"
    }

    gpu = {
        r["batch_size"]: r
        for r in rows if r["device"] == "cuda"
    }

    sizes = sorted(cpu)

    speedups = [
        cpu[b]["median_latency_ms"]
        / gpu[b]["median_latency_ms"]
        for b in sizes
    ]

    plt.figure(figsize=(8, 4.5))

    plt.plot(sizes, speedups, marker="o")

    plt.axhline(
        1, linestyle="--",
        label="Equal performance",
    )

    plt.xlabel("Batch size")
    plt.ylabel("CPU time / GPU time")
    plt.title("Mobile 2x2 MIMO PHY Speedup")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = OUTPUT / "phy_gpu_speedup.png"

    plt.savefig(path, dpi=200)
    plt.close()

    print("Figure saved:", path.resolve())

    for b, speedup in zip(sizes, speedups):

        print(
            f"Batch {b}: {speedup:.2f}x speedup"
        )


# ==================================================
# 6. Main experiment
# ==================================================

def main():

    global OUTPUT

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size", type=int, default=128
    )

    parser.add_argument(
        "--batches", type=int, default=4
    )

    parser.add_argument(
        "--seed", type=int, default=1000
    )

    parser.add_argument(
        "--cpu-threads", type=int, default=4
    )

    parser.add_argument(
        "--output", default="results/step4"
    )

    args = parser.parse_args()

    assert args.batch_size > 0
    assert args.batches > 0
    assert args.cpu_threads > 0

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA required for CPU/GPU comparison"
        )

    torch.set_num_threads(args.cpu_threads)

    OUTPUT = Path(args.output)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    sionna_version = getattr(
        sionna, "__version__", None
    )

    if sionna_version is None:

        for package in ("sionna", "sionna-phy"):

            try:
                sionna_version = version(package)
                break
            except PackageNotFoundError:
                continue

    metadata = {
        "torch": str(torch.__version__),
        "sionna": sionna_version or "unknown",
        "python": platform.python_version(),
        "platform": platform.system(),
        "cpu": platform.processor(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "base_seed": args.seed,
        "batch_size": args.batch_size,
        "batches": args.batches,
        "gpu_ebno_values": EBNO_VALUES,
        "cpu_ebno_values": CPU_EBNO_VALUES,
        "stopping_rule": "Fixed number of grids",
        "configurations": [],
    }

    rows = []

    # Full CUDA sweep and selected CPU comparisons

    for device_index, device in enumerate(
        ("cuda", "cpu")
    ):

        ebno_values = (
            EBNO_VALUES if device == "cuda"
            else CPU_EBNO_VALUES
        )

        for index, (name, antennas, speed) in enumerate(
            SCENARIOS
        ):

            phy = WirelessPHY(
                antennas=antennas,
                speed_kmh=speed,
                device=device,
                seed=args.seed + 100 * device_index + index,
            )

            metadata["configurations"].append(
                asdict(phy.cfg)
            )

            for ebno in ebno_values:

                rows.extend(
                    evaluate_point(
                        phy,
                        name,
                        device,
                        ebno,
                        args.batch_size,
                        args.batches,
                    )
                )

            # Save progress after each scenario

            save_csv(
                OUTPUT / "phy_metrics.csv",
                rows,
            )

            del phy

    # Compare CPU and GPU BLER uncertainty

    comparisons = []

    for row in rows:

        if row["device"] != "cpu":
            continue

        gpu_row = next(
            r for r in rows
            if r["device"] == "cuda"
            and r["scenario"] == row["scenario"]
            and r["receiver"] == row["receiver"]
            and r["reference_ebno_db"]
                == row["reference_ebno_db"]
        )

        overlap = (
            max(
                row["bler_ci_lower"],
                gpu_row["bler_ci_lower"],
            )
            <= min(
                row["bler_ci_upper"],
                gpu_row["bler_ci_upper"],
            )
        )

        comparisons.append({
            "scenario": row["scenario"],
            "receiver": row["receiver"],
            "reference_ebno_db":
                row["reference_ebno_db"],
            "cpu_bler": row["bler"],
            "gpu_bler": gpu_row["bler"],
            "absolute_difference": abs(
                row["bler"] - gpu_row["bler"]
            ),
            "intervals_overlap": overlap,
        })

    save_csv(
        OUTPUT / "cpu_gpu_correctness.csv",
        comparisons,
    )

    plot_curves(rows, "ber")
    plot_curves(rows, "bler")

    # Benchmark actual wireless computations

    benchmark_rows = []

    for device in ("cpu", "cuda"):

        benchmark_rows.extend(
            benchmark_device(
                device,
                batch_sizes=[16, 64, 256],
                seed=args.seed + 500,
            )
        )

    save_csv(
        OUTPUT / "phy_benchmark.csv",
        benchmark_rows,
    )

    plot_benchmark(benchmark_rows)

    metadata_path = OUTPUT / "configuration.json"

    with metadata_path.open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("Configuration saved:",
          metadata_path.resolve())

    print("\nSTEP 4 EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()