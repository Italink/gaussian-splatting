import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gosmos_trainer.contract import (
    ContractError,
    SCENE_DATASET_SCHEMA,
    SCENE_DENSITY_POLICY,
    SCENE_SUPERVISION_PROFILE,
    request_sha256,
    validate_request,
    sha256_json,
)
from gosmos_trainer.dataset import _dataset_hash_surface, load_dataset
from test_gosmos_dataset_adapter import DATASET_FIXTURE, make_request


def scene_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "scene"
    shutil.copytree(DATASET_FIXTURE, root)
    (root / "surface.ply").unlink()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["schema"] = SCENE_DATASET_SCHEMA
    manifest["capture_plan_identity"] = "controlled-plan-fixture"
    cameras = json.loads((root / "cameras.json").read_text(encoding="utf-8"))
    model = {key: cameras.pop(key) for key in ("width", "height", "fx", "fy", "cx", "cy")}
    cameras["schema"] = "gosmos-capture-cameras/v2"
    cameras["capture_plan_identity"] = manifest["capture_plan_identity"]
    for camera in cameras["cameras"]:
        camera.update(model)
    (root / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
    manifest["capture_pixel_count"] = manifest.pop("width") * manifest.pop("height") * len(cameras["cameras"])
    for item in manifest["files"]:
        if item["path"] == "cameras.json":
            payload = (root / "cameras.json").read_bytes()
            item["sha256"] = hashlib.sha256(payload).hexdigest().upper()
            item["bytes"] = len(payload)
            manifest["camera_sha256"] = item["sha256"]
    manifest["files"] = [item for item in manifest["files"] if item["path"] != "surface.ply"]
    views = load_dataset(DATASET_FIXTURE).views
    hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    manifest["dataset_sha256"] = hashlib.sha256(
        _dataset_hash_surface(manifest, views, hashes).encode("utf-8")
    ).hexdigest().upper()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


class SceneCaptureContractTests(unittest.TestCase):
    def test_hdr_constant_regions_keep_ssim_bounded_and_gradients_finite(self):
        import torch
        from gosmos_trainer.scene_training import capture_loss_components
        target = SimpleNamespace(color=torch.full((3, 8, 8), 10000.0), coverage=torch.ones(1, 8, 8),
                                 inverse_depth=torch.zeros(1, 8, 8), normal=torch.zeros(3, 8, 8))
        for value in (9900.0, 10000.0):
            estimate = torch.full((3, 8, 8), value, requires_grad=True)
            loss, parts = capture_loss_components({"render": estimate, "alpha": target.coverage}, target, torch)
            self.assertGreaterEqual(float(parts["ssim"]), 0.0)
            self.assertLessEqual(float(parts["ssim"]), 0.4)
            if value == 10000.0:
                self.assertEqual(float(loss), 0.0)
            loss.backward()
            self.assertTrue(torch.isfinite(estimate.grad).all())

    def test_correct_foreground_does_not_dilute_a_black_free_space_violation(self):
        import torch
        from gosmos_trainer.scene_training import capture_loss

        losses = []
        for size in (2, 20):
            coverage = torch.ones(1, size, size)
            coverage[0, 0, 0] = 0.0
            target = SimpleNamespace(color=torch.zeros(3, size, size), coverage=coverage,
                inverse_depth=torch.zeros(1, size, size), normal=torch.zeros(3, size, size))
            alpha = coverage.clone()
            alpha[0, 0, 0] = 0.5
            rendered = {"render": target.color.clone(), "alpha": alpha,
                "inverse_depth_moment": target.inverse_depth.clone(), "normal_moment": target.normal.clone()}
            losses.append(float(capture_loss(rendered, target, torch)))
        self.assertGreaterEqual(losses[1], losses[0] * 0.5,
            "Adding correctly fitted black foreground must not suppress the same free-space violation")

    def test_missing_geometry_does_not_add_depth_or_normal_loss(self):
        import torch
        from gosmos_trainer.scene_training import capture_loss
        target = SimpleNamespace(color=torch.zeros(3, 2, 2), coverage=torch.ones(1, 2, 2),
            inverse_depth=torch.zeros(1, 2, 2), normal=torch.zeros(3, 2, 2))
        rendered = {"render": target.color.clone(), "alpha": target.coverage.clone(),
            "inverse_depth_moment": torch.ones(1, 2, 2) * 100,
            "normal_moment": torch.ones(3, 2, 2)}
        self.assertEqual(float(capture_loss(rendered, target, torch)), 0.0)
        target.inverse_depth[0, 0, 0] = 1.0
        self.assertGreater(float(capture_loss(rendered, target, torch)), 0.0)

    def test_capture_checkpoint_rejects_other_supervision(self):
        import torch
        from gosmos_trainer.scene_training import _restore
        from gosmos_trainer.training import TrainingError
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save({"schema": "gosmos-training-checkpoint-payload/v2"}, path)
            with self.assertRaisesRegex(TrainingError, "not a Capture"):
                _restore(path, None, None, {}, torch)

    def test_capture_checkpoint_rejects_changed_dataset_fingerprint(self):
        import torch
        from gosmos_trainer.scene_training import CHECKPOINT_PAYLOAD, _restore
        from gosmos_trainer.training import TrainingError
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            old = {"dataset_sha256": "old"}
            torch.save({"schema": CHECKPOINT_PAYLOAD, "compatibility": old,
                "compatibility_sha256": sha256_json(old)}, path)
            with self.assertRaisesRegex(TrainingError, "fingerprints"):
                _restore(path, None, None, {"dataset_sha256": "refreshed"}, torch)

    def test_scene_dataset_does_not_require_source_triangles(self):
        with tempfile.TemporaryDirectory() as temporary:
            dataset = load_dataset(scene_dataset(Path(temporary)), expected_schema=SCENE_DATASET_SCHEMA)
            self.assertIsNone(dataset.surface)
            self.assertIsNone(dataset.surface_query)
            self.assertGreater(len(dataset.candidates.positions), 0)
            self.assertGreater(dataset.load_view(0).coverage.max(), 0)

    def test_exact_dataset_still_requires_source_surface(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ContractError, "schema"):
                load_dataset(scene_dataset(Path(temporary)))

    def test_request_requires_matching_scene_supervision(self):
        document = make_request(Path("scene"))
        document["dataset"]["schema"] = SCENE_DATASET_SCHEMA
        document["dataset"]["capture_plan_identity"] = "controlled-plan-fixture"
        document["training"]["supervision_profile"] = SCENE_SUPERVISION_PROFILE
        document["training"]["density_policy"] = SCENE_DENSITY_POLICY
        document["request_sha256"] = request_sha256(document)
        validate_request(document)
        document["training"]["supervision_profile"] = "gosmos-exact-geometry/draft-1"
        document["request_sha256"] = request_sha256(document)
        with self.assertRaises(ContractError):
            validate_request(document)
