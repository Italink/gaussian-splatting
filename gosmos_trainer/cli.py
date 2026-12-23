import argparse
import json
import sys
from pathlib import Path

from .asset_v1.train_asset import (
    AssetEventEmitter,
    EXIT_CODE_CANCELLED,
    EXIT_CODE_FAILED,
    EXIT_CODE_OK,
    train_asset,
)
from .probe import build_capabilities
from .urban_v3.train_tile import train_tile


def _repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gosmos 3DGS Trainer CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("probe", help="Print side-effect-free Trainer capabilities")

    train_parser = subparsers.add_parser("train-tile", help="Train a single gosmos-urban-capture/v3 tile")
    train_parser.add_argument("--dataset", required=True, type=Path)
    train_parser.add_argument("--output", required=True, type=Path)
    train_parser.add_argument("--steps", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-gaussians", type=int, default=2_400_000)
    train_parser.add_argument("--eval-interval", type=int, default=1000)
    train_parser.add_argument("--save-halo-ply", action="store_true")

    asset_parser = subparsers.add_parser(
        "train-asset",
        help="Train a universal single-asset gosmos-asset-capture/v1 model",
    )
    asset_parser.add_argument("--dataset", required=True, type=Path)
    asset_parser.add_argument("--output", type=Path, default=None)
    asset_parser.add_argument(
        "--quality-preset",
        default="Balanced",
        help="Fast | Balanced | High (default: Balanced)",
    )
    asset_parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 = auto-scaled by view count with convergence early stop; >0 = fixed step count",
    )
    asset_parser.add_argument(
        "--max-gaussians",
        type=int,
        default=0,
        help="0 = use QualityPreset default (Fast=300K, Balanced=800K, High=2M)",
    )
    asset_parser.add_argument("--seed", type=int, default=42)

    return parser


def main(arguments: list[str] | None = None) -> int:
    options = build_parser().parse_args(arguments)
    if options.command == "probe":
        try:
            print(
                json.dumps(
                    build_capabilities(_repository_root()),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            return EXIT_CODE_OK
        except Exception as error:  # noqa: BLE001
            print(json.dumps({"error": str(error)}, ensure_ascii=False, separators=(",", ":")))
            return 3

    if options.command == "train-tile":
        summary = train_tile(
            dataset_dir=options.dataset,
            output_dir=options.output,
            total_steps=options.steps,
            seed=options.seed,
            max_gaussians=options.max_gaussians,
            eval_interval=options.eval_interval,
            save_unclipped_halo_ply=options.save_halo_ply,
        )
        print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        return EXIT_CODE_OK

    if options.command == "train-asset":
        try:
            summary = train_asset(
                dataset_dir=options.dataset,
                output_dir=options.output,
                quality_preset=options.quality_preset,
                max_steps=options.max_steps,
                max_gaussians=options.max_gaussians,
                seed=options.seed,
            )
            if summary.get("status") == "cancelled":
                return EXIT_CODE_CANCELLED
            return EXIT_CODE_OK
        except Exception as error:  # noqa: BLE001
            AssetEventEmitter().emit("error", "failed", extra={"message": str(error)})
            return EXIT_CODE_FAILED

    return 2


if __name__ == "__main__":
    sys.exit(main())
