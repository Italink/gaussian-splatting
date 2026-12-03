import binascii
import copy
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from gosmos_trainer.contract import SCENE_DATASET_SCHEMA, SCENE_DENSITY_POLICY, SCENE_SUPERVISION_PROFILE, request_sha256
from gosmos_trainer.dataset import ViewRecord, _dataset_hash_surface, _decode_png16, load_dataset
from gosmos_trainer.probe import build_capabilities
from test_gosmos_dataset_adapter import make_request
from test_scene_capture_contract import scene_dataset


def write_png(path, pixels):
    height, width, channels = pixels.shape

    def chunk(kind, payload):
        return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', binascii.crc32(kind + payload) & 0xffffffff)

    rows = b''.join(b'\0' + row.astype('>u2').tobytes() for row in pixels)
    header = struct.pack('>IIBBBBB', width, height, 16, {1: 0, 4: 6}[channels], 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


def sampling_dataset(temporary, view_count=4):
    root = scene_dataset(temporary)
    manifest = json.loads((root / 'manifest.json').read_text())
    document = json.loads((root / 'cameras.json').read_text())
    original = document['cameras'][0]
    view = manifest['views'][0]
    pixels = {name: _decode_png16(root / view[name], channels, 2, 2)
        for name, channels in (('color', 4), ('coverage', 1), ('geometry', 4))}
    cameras, views, records = [], [], []
    for index in range(view_count):
        camera = copy.deepcopy(original)
        camera['index'] = index
        if index == 0:
            for key in ('width', 'height', 'fx', 'fy', 'cx', 'cy'):
                camera[key] *= 2
        elif index == 2:
            center = np.asarray(camera['center_training_m']) + np.array([0.0, 0.0, 0.5])
            rotation = np.array([camera[name] for name in ('right_row', 'down_row', 'forward_row')])
            camera['center_training_m'] = center.tolist()
            camera['translation'] = (-rotation @ center).tolist()
        elif index == 3:
            camera['fx'] *= 1.5
            camera['fy'] *= 1.5
        elif index >= 4:
            center = np.asarray(camera['center_training_m']) + np.array([0.0, 0.0, (index - 3) * 0.07])
            rotation = np.array([camera[name] for name in ('right_row', 'down_row', 'forward_row')])
            camera['center_training_m'] = center.tolist()
            camera['translation'] = (-rotation @ center).tolist()
        cameras.append(camera)
        record = dict(view, camera_index=index)
        for name in ('color', 'coverage', 'geometry'):
            record[name] = f'views/{index:06d}/{name}.png'
            values = pixels[name]
            if index == 0:
                values = values.repeat(2, axis=0).repeat(2, axis=1)
            write_png(root / record[name], values)
        views.append(record)
        records.append(ViewRecord(index, record['color'], record['coverage'], record['geometry'],
            record['inverse_depth_scale'], 'train', record['color_decode_scale']))
    document['cameras'] = cameras
    (root / 'cameras.json').write_text(json.dumps(document), encoding='utf-8')
    manifest.update(views=views, capture_pixel_count=sum(c['width'] * c['height'] for c in cameras))
    paths = {'cameras.json', 'initial_points.ply', 'materials.json', 'transform.json'}
    paths.update(record[name] for record in views for name in ('color', 'coverage', 'geometry'))
    manifest['files'] = [{'path': name, 'sha256': hashlib.sha256((root / name).read_bytes()).hexdigest().upper(),
        'bytes': (root / name).stat().st_size} for name in sorted(paths)]
    hashes = {record['path']: record['sha256'] for record in manifest['files']}
    manifest['camera_sha256'] = hashes['cameras.json']
    manifest['dataset_sha256'] = hashlib.sha256(_dataset_hash_surface(manifest, tuple(records), hashes).encode()).hexdigest().upper()
    (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    load_dataset(root, expected_schema=SCENE_DATASET_SCHEMA)
    return root


class CaptureCameraSamplingTests(unittest.TestCase):
    def test_plain_cli_replays_fixed_display_adapter_and_rejects_cross_color_resume(self):
        repository = Path(__file__).resolve().parents[1]
        capabilities = build_capabilities(repository)
        self.assertTrue(capabilities['ready'], 'A real CUDA Trainer is required')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = sampling_dataset(root)
            request = make_request(dataset)
            request['dataset'].update(schema=SCENE_DATASET_SCHEMA, capture_plan_identity='controlled-plan-fixture')
            request['training'].update(supervision_profile=SCENE_SUPERVISION_PROFILE,
                density_policy=SCENE_DENSITY_POLICY, fixed_updates=60, budget=dict(target=1, peak=1))
            request['trainer_fingerprint'] = dict(schema='gosmos-trainer-fingerprint/v1',
                source_id=capabilities['source']['id'], content_sha256=capabilities['source']['content_sha256'],
                capability_sha256=capabilities['capability_sha256'], license_sha256=capabilities['license']['sha256'])
            results = []
            for mode in ('hdr', 'display'):
                request['output']['path'] = str(root / mode)
                request['extensions'] = {} if mode == 'hdr' else dict(capture_color_adapter='gosmos-offline-viewer-adapter/v1')
                request['request_sha256'] = request_sha256(request)
                path = root / 'request.json'
                path.write_text(json.dumps(request), encoding='utf-8')
                process = subprocess.run([sys.executable, str(repository / 'gosmos_trainer.py'), 'run', '--request', str(path)],
                    cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
                self.assertEqual(0, process.returncode, process.stdout[-4000:])
                results.append(json.loads((root / mode / 'trainer-result.json').read_text()))
            self.assertNotEqual(results[0]['supervision_fingerprint'], results[1]['supervision_fingerprint'],
                'A frozen CLI request must select its color supervision and PLY semantics')
            self.assertEqual('gosmos-offline-viewer-adapter/v1', results[1]['capture_color_adapter'])
            request['resume']['checkpoint'] = results[0]['checkpoint']
            request['output']['path'] = str(root / 'wrong-color-resume')
            request['request_sha256'] = request_sha256(request)
            path.write_text(json.dumps(request), encoding='utf-8')
            process = subprocess.run([sys.executable, str(repository / 'gosmos_trainer.py'), 'run', '--request', str(path)],
                cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
            self.assertNotEqual(0, process.returncode)
            events = [json.loads(line) for line in process.stdout.splitlines() if line.startswith('{')]
            self.assertEqual('checkpoint_incompatible', next(event['payload']['code'] for event in events if event['type'] == 'failure'))

    def test_cli_reobserves_surface_demand_in_a_sparse_growth_window(self):
        repository = Path(__file__).resolve().parents[1]
        capabilities = build_capabilities(repository)
        self.assertTrue(capabilities['ready'], 'A real CUDA Trainer is required')
        fingerprints = set()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for count, interval in ((8, 3), (4, 10)):
                with self.subTest(training_views=count):
                    work = root / str(count)
                    work.mkdir()
                    dataset = sampling_dataset(work, view_count=count)
                    request = make_request(dataset)
                    request['output']['path'] = str(work / 'output')
                    request['dataset'].update(schema=SCENE_DATASET_SCHEMA, capture_plan_identity='controlled-plan-fixture')
                    request['training'].update(supervision_profile=SCENE_SUPERVISION_PROFILE,
                        density_policy=SCENE_DENSITY_POLICY, fixed_updates=260, budget={'target': 1, 'peak': 1})
                    request['trainer_fingerprint'] = dict(schema='gosmos-trainer-fingerprint/v1',
                        source_id=capabilities['source']['id'], content_sha256=capabilities['source']['content_sha256'],
                        capability_sha256=capabilities['capability_sha256'], license_sha256=capabilities['license']['sha256'])
                    request['request_sha256'] = request_sha256(request)
                    path = work / 'request.json'
                    path.write_text(json.dumps(request), encoding='utf-8')
                    process = subprocess.run([sys.executable, str(repository / 'gosmos_trainer.py'), 'run', '--request', str(path)],
                        cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
                    self.assertEqual(0, process.returncode, process.stdout[-4000:])
                    events = [json.loads(line) for line in process.stdout.splitlines() if line.startswith('{')]
                    self.assertTrue(any(e['type'] == 'density' and e['payload']['phase'] == 'allocation' for e in events))
                    result = json.loads((work / 'output' / 'trainer-result.json').read_text())
                    self.assertEqual('succeeded', result['status'])
                    self.assertTrue(Path(result['ply']).is_file())
                    usage = [v['updates'] for v in result['camera_usage']]
                    self.assertEqual(count, len(usage))
                    self.assertEqual(260, sum(usage))
                    self.assertTrue(all(v >= 4 for v in usage))
                    expected = sum(len(range(1, visits + 1, interval)) for visits in usage)
                    self.assertEqual(expected, result['allocation_evidence']['surface_sampling_draws'],
                        f'The CLI reported the wrong repeat cadence for {count} views and 260 CUDA updates')
                    fingerprints.add(result['density_fingerprint'])
            self.assertEqual(2, len(fingerprints), 'Changing cadence must change the checkpoint density fingerprint')

    def test_real_entrypoint_cancellation_keeps_checkpoint_and_output_failure_is_typed(self):
        import io
        from unittest.mock import patch
        from gosmos_trainer.cli import main
        from gosmos_trainer.events import EventWriter
        repository = Path(__file__).resolve().parents[1]
        capabilities = build_capabilities(repository)
        self.assertTrue(capabilities['ready'], 'A real CUDA Trainer is required')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = sampling_dataset(root)
            for interruption, expected in ((KeyboardInterrupt, 130), (RuntimeError, 4)):
                with self.subTest(interruption=interruption.__name__):
                    request = make_request(dataset)
                    output = root / interruption.__name__
                    request['output']['path'] = str(output)
                    request['dataset'].update(schema=SCENE_DATASET_SCHEMA, capture_plan_identity='controlled-plan-fixture')
                    request['training'].update(supervision_profile=SCENE_SUPERVISION_PROFILE,
                        density_policy=SCENE_DENSITY_POLICY, fixed_updates=560, budget={'target': 1, 'peak': 1})
                    request['trainer_fingerprint'] = dict(schema='gosmos-trainer-fingerprint/v1',
                        source_id=capabilities['source']['id'], content_sha256=capabilities['source']['content_sha256'],
                        capability_sha256=capabilities['capability_sha256'], license_sha256=capabilities['license']['sha256'])
                    request['request_sha256'] = request_sha256(request)
                    path = root / 'request.json'
                    path.write_text(json.dumps(request), encoding='utf-8')
                    class InterruptedOutput(io.StringIO):
                        fired = False
                        def write(self, text):
                            value = json.loads(text)
                            if not self.fired and value['type'] == 'progress' and value['payload']['completed'] >= 56:
                                self.fired = True
                                raise interruption('Controlled output interruption')
                            return super().write(text)
                    stream = InterruptedOutput()
                    with patch('gosmos_trainer.cli.EventWriter', return_value=EventWriter(stream)):
                        self.assertEqual(expected, main(['run', '--request', str(path)]))
                    events = [json.loads(line) for line in stream.getvalue().splitlines()]
                    self.assertEqual('cancelled' if expected == 130 else 'failed', events[-1]['payload']['status'])
                    self.assertTrue(list((output / 'checkpoints').glob('iteration_*.pt')),
                        'Infrastructure interruption preserves a complete, resumable checkpoint')
                    self.assertFalse((output / 'trainer-result.json').exists())
                    if expected == 4:
                        self.assertEqual('training_failed', events[-2]['payload']['code'])

    def test_real_cuda_refines_same_pose_scale_copies_and_keeps_independent_low_resolution_views(self):
        repository = Path(__file__).resolve().parents[1]
        capabilities = build_capabilities(repository)
        self.assertTrue(capabilities['ready'], 'A real CUDA Trainer is required')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = sampling_dataset(root)
            request = make_request(dataset)
            request['dataset'].update(schema=SCENE_DATASET_SCHEMA, capture_plan_identity='controlled-plan-fixture')
            request['training'].update(supervision_profile=SCENE_SUPERVISION_PROFILE,
                density_policy=SCENE_DENSITY_POLICY, fixed_updates=560, budget={'target': 1, 'peak': 1})
            request['trainer_fingerprint'] = dict(schema='gosmos-trainer-fingerprint/v1',
                source_id=capabilities['source']['id'], content_sha256=capabilities['source']['content_sha256'],
                capability_sha256=capabilities['capability_sha256'], license_sha256=capabilities['license']['sha256'])
            request['request_sha256'] = request_sha256(request)
            path = root / 'request.json'
            path.write_text(json.dumps(request), encoding='utf-8')
            process = subprocess.run([sys.executable, str(repository / 'gosmos_trainer.py'), 'run', '--request', str(path)],
                cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
            self.assertEqual(0, process.returncode, process.stdout[-4000:])
            result = json.loads((Path(request['output']['path']) / 'trainer-result.json').read_text())
            self.assertEqual('succeeded', result['status'])
            self.assertEqual(560, result['fixed_updates'])
            usage = {view['index']: view for view in result['camera_usage']}
            self.assertEqual(560, sum(view['updates'] for view in usage.values()))
            self.assertTrue(all(view['updates'] > 0 for view in usage.values()))
            self.assertLessEqual(usage[1]['updates'], 125,
                'The scale copy must yield late optimization updates to its full-resolution observation')
            self.assertEqual(0, usage[1]['refinement_updates'])
            self.assertGreater(usage[0]['refinement_updates'], 0)
            self.assertGreater(usage[2]['refinement_updates'], 0)
            self.assertGreater(usage[3]['refinement_updates'], 0)
            self.assertEqual(140, sum(view['refinement_updates'] for view in usage.values()))
            self.assertEqual([0, 2, 3], result['camera_sampling']['refinement_camera_indices'])
            self.assertEqual(421, result['camera_sampling']['refinement_start_update'])
            import torch
            baseline = torch.load(result['checkpoint'], weights_only=False)
            request['resume']['checkpoint'] = str(Path(request['output']['path']) / 'checkpoints/iteration_280.pt')
            request['output']['path'] = str(root / 'resumed')
            request['request_sha256'] = request_sha256(request)
            path.write_text(json.dumps(request), encoding='utf-8')
            resumed = subprocess.run([sys.executable, str(repository / 'gosmos_trainer.py'), 'run', '--request', str(path)],
                cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
            self.assertEqual(0, resumed.returncode, resumed.stdout[-4000:])
            result2 = json.loads((root / 'resumed/trainer-result.json').read_text())
            checkpoint2 = torch.load(result2['checkpoint'], weights_only=False)
            self.assertEqual(result['camera_usage'], result2['camera_usage'])
            self.assertEqual(baseline['runtime']['sampler'], checkpoint2['runtime']['sampler'])
            self.assertTrue(torch.equal(baseline['runtime']['allocation']['ids'], checkpoint2['runtime']['allocation']['ids']))
            surface_left=baseline['runtime']['allocation']['surface']
            surface_right=checkpoint2['runtime']['allocation']['surface']
            self.assertEqual(surface_left['recent_views'],surface_right['recent_views'])
            self.assertEqual(surface_left['observations'],surface_right['observations'])
            if surface_left['candidates'] is None:
                self.assertIsNone(surface_right['candidates'])
            else:
                for name,value in surface_left['candidates'].items():
                    self.assertTrue(torch.equal(value,surface_right['candidates'][name]))
            for left, right in zip(baseline['model'][1:10], checkpoint2['model'][1:10]):
                self.assertTrue(torch.allclose(left, right, rtol=1e-6, atol=1e-7),
                    'Interrupted/resumed CUDA training must preserve the optimization trajectory')

    def test_geometry_replay_restores_rng_ema_and_camera_usage(self):
        from gosmos_trainer.capture_sampling import CaptureSampler
        sampler = CaptureSampler((0, 1, 2, 3), (0, 2, 3), 104729, 7000)
        for update in range(1, 4001):
            index = sampler.draw(update)
            sampler.observe(index, .1 * index)
        restored = CaptureSampler((0, 1, 2, 3), (0, 2, 3), 104729, 7000)
        restored.load_state_dict(sampler.state_dict())
        for update in range(4001, 7001):
            self.assertEqual(sampler.draw(update), restored.draw(update))
        self.assertEqual(sampler.state_dict(), restored.state_dict())
        self.assertGreater(sampler.draws['geometry_replay'], 0)


if __name__ == '__main__':
    unittest.main()
