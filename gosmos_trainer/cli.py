import argparse
import json
import sys
from pathlib import Path

from .probe import build_capabilities
from .urban_v3.train_tile import train_tile


def _repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gosmos Urban 3DGS Trainer v3 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("probe", help="Print side-effect-free v3 Trainer capabilities")

    train_parser = subparsers.add_parser("train-tile", help="Train a single gosmos-urban-capture/v3 tile")
    train_parser.add_argument("--dataset", required=True, type=Path)
    train_parser.add_argument("--output", required=True, type=Path)
    train_parser.add_argument("--steps", type=int, default=0)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-gaussians", type=int, default=2_400_000)
    train_parser.add_argument("--eval-interval", type=int, default=1000)
    train_parser.add_argument("--save-halo-ply", action="store_true")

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
            return 0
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
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
