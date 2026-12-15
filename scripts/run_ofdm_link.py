import argparse
import json
from pathlib import Path
from dataclasses import asdict
from importlib.metadata import version, PackageNotFoundError

import torch
import sionna

from wireless_ai.ofdm_link import WirelessPHY


def main():

    # 1. Experiment configuration

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--antennas",
        choices=[1, 2],
        type=int,
        default=1,
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=0,
    )

    parser.add_argument(
        "--ebno",
        type=float,
        default=5,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--mode",
        choices=["sanity", "tdl"],
        default="tdl",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    # 2. Initialize wireless simulator

    phy = WirelessPHY(
        antennas=args.antennas,
        speed_kmh=args.speed,
        device=args.device,
        seed=args.seed,
    )

    # 3. Run experiment

    results = phy.run(
        batch_size=args.batch_size,
        ebno_db=args.ebno,
        mode=args.mode,
    )

    # Verify deterministic noiseless decoding

    if args.mode == "sanity":
        assert results["perfect"]["block_errors"] == 0
        assert results["estimated"]["block_errors"] == 0

    # 4. Record experiment configuration

    results["configuration"] = asdict(phy.cfg)

    # Safely retrieve Sionna version

    sionna_version = getattr(sionna, "__version__", None)

    if sionna_version is None:
        for package in ("sionna", "sionna-phy"):
            try:
                sionna_version = version(package)
                break
            except PackageNotFoundError:
                continue

    results["versions"] = {
        "torch": torch.__version__,
        "sionna": sionna_version or "unknown",
    }

    # 5. Display results

    print(json.dumps(results, indent=4))

    # 6. Save results

    output_dir = Path("results/step3")
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = (
        f"{args.antennas}x{args.antennas}_"
        f"{args.mode}_{args.device}_"
        f"{args.speed:g}kmh_"
        f"{args.ebno:g}dB_"
        f"B{args.batch_size}_seed{args.seed}"
    )

    path = output_dir / f"integrated_phy_{tag}.json"

    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nResults saved:", path.resolve())
    print("INTEGRATED PHY VERIFIED")


if __name__ == "__main__":
    main()