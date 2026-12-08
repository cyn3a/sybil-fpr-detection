"""Command line entry point.

    sybilfpr synth                     # generate fixtures, no API key needed
    sybilfpr hop --offline             # re-extract the malicious set from saved text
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
from pathlib import Path
from typing import Any

from .config import Config

# Enough to overlap network latency, few enough that the shared rate limiter
# stays the binding constraint rather than the API's concurrency tolerance.
DEFAULT_WORKERS = 8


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
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help="concurrent fetches; collection is latency-bound, so "
                        "this is the main speed lever")

    p = sub.add_parser("hop", help="extract the adjudicated malicious set from GitHub")
    p.add_argument("--offline", action="store_true",
                   help="re-extract from the saved issues and comments instead "
                        "of fetching; can only shrink the set (no network)")

    p = sub.add_parser("hop-funding", help="first funder for the malicious set")
    p.add_argument("--no-activity", action="store_true")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                   help="concurrent fetches; collection is latency-bound, so "
                        "this is the main speed lever")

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

    p = sub.add_parser(
        "chains", help="check which chains this API key can actually read"
    )
    p.add_argument(
        "--chains",
        type=int,
        nargs="+",
        default=None,
        help="chain ids to probe (default: the primary chain plus hop_chains)",
    )

    p = sub.add_parser(
        "diagnose", help="show why a collection stage produced unusable data"
    )
    p.add_argument(
        "file",
        nargs="?",
        help="parquet to inspect; omit to scan every raw checkpoint",
    )
    p.add_argument("--limit", type=int, default=5, help="distinct errors to show")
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
        pipeline.stage_funding(
            config, include_activity=not args.no_activity, workers=args.workers
        )
    elif command == "hop":
        if args.offline:
            pipeline.stage_hop_offline(config)
        else:
            pipeline.stage_hop(config)
    elif command == "hop-funding":
        pipeline.stage_hop_funding(
            config, include_activity=not args.no_activity, workers=args.workers
        )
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
    elif command == "diagnose":
        _diagnose(config, args.file, args.limit)
    elif command == "chains":
        return _chains(config, args.chains)
    return 0


def _chains(config: Config, chain_ids: list[int] | None) -> int:
    """Probe each chain once and report whether the key can read it."""
    from .config import CHAIN_NAMES
    from .explorer import Explorer

    config.require("etherscan_key")
    explorer = Explorer(config)

    if chain_ids is None:
        chain_ids = list(dict.fromkeys([config.chain_id, *config.hop_chains]))

    print(f"probing {len(chain_ids)} chains with the configured key\n")
    available, blocked = [], []
    for chain_id in chain_ids:
        result = explorer.check_chain(chain_id)
        name = CHAIN_NAMES.get(chain_id, str(chain_id))
        if result["available"]:
            available.append(chain_id)
            print(f"  [ok]      {chain_id:>6}  {name}")
        else:
            blocked.append(chain_id)
            print(f"  [BLOCKED] {chain_id:>6}  {name}\n            {result['reason']}")

    print(f"\navailable: {available or 'none'}")
    if blocked:
        print(f"blocked:   {blocked}")
        print(
            "\nSet `hop_chains` in config.yaml to the available list before running "
            "`sybilfpr hop-funding`, and record in the datasheet which chains were "
            "queried — coverage is per-chain and has to be reported as such."
        )
    if not available:
        print("\nNo chain is readable. Check the API key itself before going further.")
        return 1
    return 0


def _diagnose(config: Config, file: str | None, limit: int) -> None:
    """Print the recorded errors from collection checkpoints."""
    import pandas as pd

    from .storage import collection_errors

    if file:
        # Accept an absolute path, one relative to cwd, or one relative to the
        # data directory ("raw/hop_first_funders.parquet") - all three are what
        # someone naturally types after reading a stage's output.
        candidates = [Path(file), config.base / file]
        paths = [p for p in candidates if p.exists()] or [Path(file)]
    else:
        paths = sorted((config.base / "raw").glob("*.parquet")) + sorted(
            (config.base / "processed").glob("*.parquet")
        )
    if not paths:
        print(f"no parquet files under {config.base}")
        return

    for path in paths:
        if not path.exists():
            print(f"{path}: missing")
            continue
        try:
            frame = pd.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.name}: unreadable ({exc})")
            continue

        key = "service_id" if "service_id" in frame.columns else "address"
        errors = collection_errors(frame, key=key)
        status = "ok" if not len(errors) else f"{len(errors)}/{len(frame)} FAILED"
        print(f"\n{path.name}: {len(frame)} rows, {status}")
        print(f"  columns: {list(frame.columns)}")

        if len(errors):
            counts = errors.error.value_counts().head(limit)
            for message, count in counts.items():
                print(f"  {count:>6} x  {message}")
            print(
                "  -> fix the cause, then re-run that stage; failed rows retry "
                "automatically."
            )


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
