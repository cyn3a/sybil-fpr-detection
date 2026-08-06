"""Command line entry point.

    sybilfpr synth                     # generate fixtures, no API key needed
    sybilfpr benign
    sybilfpr analyze
    sybilfpr features
    sybilfpr figures
    sybilfpr offline                   # benign -> analyze -> features -> figures

Collection stages (``registry``, ``funding``, ``hop``, ``hop-funding``) need
credentials; see config.example.yaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .config import Config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sybilfpr",
        description="False-positive audit of Sybil detectors on legitimate agent fleets",
    )
    parser.add_argument("--config", help="path to config.yaml", default=None)
    parser.add_argument("--base", help="data directory", default=None)
    parser.add_argument("--chain-id", type=int, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("synth", help="write synthetic fixtures (no network)")
    p.add_argument("--dormant-big-fleet", action="store_true",
                   help="make the largest fleet dormant, to exercise the "
                        "reward-farming branch of the Change 3 audit")
    p.add_argument("--seed", type=int, default=42)

    p = sub.add_parser("registry", help="collect Olas services and operators")
    p.add_argument("--limit", type=int, default=None, help="stop after N services")

    sub.add_parser("benign", help="build the benign set and fleet split")

    p = sub.add_parser("funding", help="first funder + activity for benign addresses")
    p.add_argument("--no-activity", action="store_true")

    sub.add_parser("hop", help="extract the adjudicated malicious set from GitHub")

    p = sub.add_parser("hop-funding", help="first funder for the malicious set")
    p.add_argument("--no-activity", action="store_true")

    p = sub.add_parser("analyze", help="taxonomy, heuristics, FPR, controls")
    p.add_argument("-k", type=int, default=5, help="cluster-size threshold")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--size-basis", choices=("component", "funded"), default="component")

    p = sub.add_parser("features", help="legitimacy features and grouped CV")
    p.add_argument("-k", type=int, default=5)

    sub.add_parser("figures", help="render the five figures")

    p = sub.add_parser("offline", help="benign -> analyze -> features -> figures")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=10000)

    sub.add_parser("doctor", help="print resolved configuration and data status")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = Config.load(args.config, base=args.base, chain_id=args.chain_id)
    config.ensure_dirs()

    # Imported here so `sybilfpr doctor` still works if an optional dep is absent.
    from . import figures as figures_mod
    from . import pipeline, synthetic

    command = args.command
    if command == "synth":
        spec = synthetic.SyntheticSpec(
            large_fleet_dormant=args.dormant_big_fleet, seed=args.seed
        )
        result: Any = synthetic.write(config, spec)
        print(json.dumps(result, indent=2))
    elif command == "registry":
        pipeline.stage_registry(config, limit=args.limit)
    elif command == "benign":
        pipeline.stage_benign(config)
    elif command == "funding":
        pipeline.stage_funding(config, include_activity=not args.no_activity)
    elif command == "hop":
        pipeline.stage_hop(config)
    elif command == "hop-funding":
        pipeline.stage_hop_funding(config, include_activity=not args.no_activity)
    elif command == "analyze":
        pipeline.stage_analyze(
            config, k=args.k, n_boot=args.n_boot, size_basis=args.size_basis
        )
    elif command == "features":
        pipeline.stage_features(config, k=args.k)
    elif command == "figures":
        print(json.dumps(figures_mod.build_all(config), indent=2))
    elif command == "offline":
        pipeline.stage_benign(config)
        pipeline.stage_analyze(config, k=args.k, n_boot=args.n_boot)
        pipeline.stage_features(config, k=args.k)
        print(json.dumps(figures_mod.build_all(config), indent=2))
    elif command == "doctor":
        _doctor(config)
    return 0


def _doctor(config: Config) -> None:
    print("configuration:")
    print(json.dumps(config.redacted(), indent=2))
    print("\ndata files:")
    expected = [
        ("raw", "olas_services.parquet", "registry"),
        ("raw", "operators.parquet", "registry"),
        ("raw", "service_owners.parquet", "registry"),
        ("raw", "first_funders.parquet", "funding"),
        ("raw", "activity.parquet", "funding"),
        ("raw", "hop_first_funders.parquet", "hop-funding"),
        ("processed", "benign_set.parquet", "benign"),
        ("processed", "malicious_set.parquet", "hop"),
    ]
    for subdir, name, stage in expected:
        path = config.base / subdir / name
        if path.exists():
            try:
                import pandas as pd

                n = len(pd.read_parquet(path))
                print(f"  [ok]   {subdir}/{name:32s} {n:>8,} rows")
            except Exception as exc:  # noqa: BLE001
                print(f"  [bad]  {subdir}/{name:32s} unreadable: {exc}")
        else:
            print(f"  [--]   {subdir}/{name:32s} missing (run `sybilfpr {stage}`)")


if __name__ == "__main__":
    sys.exit(main())
