"""Command-line runner for the WirelessAI-RAN basic PHY."""

import argparse

from wireless_ai.basic_link import simulate_basic_link


def main():
    parser = argparse.ArgumentParser(
        description="Run a coded SISO AWGN link."
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--ebno-db",
        type=float,
        default=5.0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    results = simulate_basic_link(
        device_name=args.device,
        ebno_db=args.ebno_db,
        batch_size=args.batch_size,
    )

    print("=" * 60)
    print("WirelessAI-RAN: Coded SISO AWGN Link")
    print("=" * 60)

    print(f"Device              : {results['device']}")
    print(f"Eb/N0               : {results['ebno_db']:.1f} dB")
    print(f"Batch size          : {results['batch_size']}")
    print(f"Information bits    : {results['k']}")
    print(f"Coded bits          : {results['n']}")
    print(f"Code rate           : {results['code_rate']:.3f}")

    print()
    print("Results")
    print("-" * 60)

    print(f"Total bits          : {results['total_bits']}")
    print(f"Bit errors          : {results['bit_errors']}")
    print(f"BER                 : {results['ber']:.6e}")
    print(f"Total blocks        : {results['total_blocks']}")
    print(f"Block errors        : {results['block_errors']}")
    print(f"BLER                : {results['bler']:.6e}")

    print()
    print("Simulation completed successfully.")


if __name__ == "__main__":
    main()
