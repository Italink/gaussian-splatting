import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from gosmos_trainer.contract import (
    SEED_SET_REFERENCE_SCHEMA,
    SEED_SET_SCHEMA,
    canonical_json,
    sha256_json,
)
from gosmos_trainer.dataset import CANDIDATE_SCHEMA, load_dataset
from gosmos_trainer.initialization import SeedSetError, load_seed_set

FIXTURE = Path(__file__).parent / "fixtures" / "gosmos_model_to_gs_v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


class SeedSetInitializationTests(unittest.TestCase):
    def _write_seed_set(self, root: Path, dataset_sha256: str, count: int) -> Path:
        payload = root / "Candidates.ply"
        shutil.copy2(FIXTURE / "initial_points.ply", payload)
        document = {
            "schema": SEED_SET_SCHEMA,
            "dataset_sha256": dataset_sha256,
            "strategy": "RandomSurface",
            "target_count": count,
            "payload": {
                "profile": CANDIDATE_SCHEMA,
                "path": payload.name,
                "sha256": sha256_file(payload),
            },
            "provenance": {
                "builder": "test",
                "source_sha256": "A" * 64,
                "parameters": {"seed": 7},
            },
        }
        document["seed_set_sha256"] = sha256_json(document)
        manifest = root / "SeedSet.json"
        manifest.write_text(canonical_json(document) + "\n", encoding="utf-8")
        return manifest

    def test_candidate_seed_set_is_bound_to_exact_dataset_and_budget(self) -> None:
        dataset = load_dataset(FIXTURE)
        count = len(dataset.candidates.positions)
        with tempfile.TemporaryDirectory() as temporary:
            manifest = self._write_seed_set(
                Path(temporary), dataset.dataset_sha256, count
            )
            loaded = load_seed_set(
                {
                    "initialization": {
                        "schema": SEED_SET_REFERENCE_SCHEMA,
                        "path": str(manifest),
                        "sha256": sha256_file(manifest),
                    }
                },
                dataset,
                count,
            )
        self.assertIsNotNone(loaded)
        self.assertEqual("RandomSurface", loaded.strategy)
        self.assertEqual(count, len(loaded.candidates.positions))

    def test_seed_set_dataset_mismatch_fails_closed(self) -> None:
        dataset = load_dataset(FIXTURE)
        count = len(dataset.candidates.positions)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = self._write_seed_set(root, "F" * 64, count)
            with self.assertRaises(SeedSetError) as raised:
                load_seed_set(
                    {
                        "initialization": {
                            "schema": SEED_SET_REFERENCE_SCHEMA,
                            "path": str(manifest),
                            "sha256": sha256_file(manifest),
                        }
                    },
                    dataset,
                    count,
                )
        self.assertEqual("seed_set_dataset_mismatch", raised.exception.code)


if __name__ == "__main__":
    unittest.main()
