"""End-to-end regression tests for grading boundaries, API inspection, mask, review, reflow, and search."""

import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend import app as app_module
from backend import feedback_reflow
from backend.access import current_user, require_inspect
from backend.dataset_curation import build_curation_summary
from backend.dual_engine import v2_models_ready
from backend.grading import grade_label
from backend.parcel_annotations import original_references

ROOT = Path(__file__).resolve().parents[1]


def _procedural_damaged_jpeg() -> bytes:
    h, w = 420, 560
    img = np.full((h, w, 3), (230, 232, 236), dtype=np.uint8)
    cv2.rectangle(img, (100, 75), (460, 355), (195, 158, 112), -1)
    cv2.rectangle(img, (100, 75), (460, 355), (138, 108, 72), 3)
    pts = np.array([[140, 120], [250, 110], [285, 210], [190, 235], [130, 180]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (55, 42, 32))
    buf = io.BytesIO()
    Image.fromarray(img, mode='RGB').save(buf, format='JPEG', quality=92)
    return buf.getvalue()


class NewFeaturesTests(unittest.TestCase):
    def test_damaged_pkg_materialized_and_referenced_when_local_data_present(self):
        index_path = ROOT / 'data' / 'damaged-pkg-v1' / 'source-index.json'
        if not index_path.is_file():
            self.skipTest('local data/damaged-pkg-v1 not present (expected in clean Git clone)')
        records = json.loads(index_path.read_text(encoding='utf-8'))
        self.assertEqual(len(records), 334)
        refs = original_references()
        sample = records[0]
        gt = refs.get((sample['dataset'], sample['source_key']))
        self.assertIsNotNone(gt)
        self.assertEqual(gt['source'], 'damaged_pkg 分割标注')
        self.assertTrue(gt['damage_annotated'])

    def test_grade_boundaries_exact(self):
        self.assertEqual(grade_label(0, 1000), '完好')
        self.assertEqual(grade_label(1, 1000), '轻度')
        self.assertEqual(grade_label(49, 1000), '轻度')
        self.assertEqual(grade_label(50, 1000), '中度')
        self.assertEqual(grade_label(149, 1000), '中度')
        self.assertEqual(grade_label(150, 1000), '重度')

    def test_curation_excludes_frozen_benchmark(self):
        summary = build_curation_summary(persist=False)
        self.assertIn('sources', summary)
        self.assertIn('balance', summary)
        if (ROOT / 'data' / 'damaged-pkg-v1' / 'source-index.json').is_file():
            names = {s['dataset'] for s in summary['sources']}
            self.assertIn('damaged_pkg v1', names)
            self.assertGreater(summary['balance']['excluded_frozen_benchmark'], 0)

    def test_api_inspection_mask_queue_review_reflow_and_search(self):
        if not v2_models_ready():
            self.skipTest('v2 release ONNX checkpoints not available')
        fake_user = {
            'id': 1, 'username': 'qa_tester', 'role': 'admin', 'role_label': '管理员',
            'permissions': ['read', 'inspect', 'users'],
        }
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            test_db = tmp_dir / 'test_inspections.sqlite3'
            test_reflow = tmp_dir / 'feedback-dataset'
            app_module.app.dependency_overrides[current_user] = lambda: fake_user
            app_module.app.dependency_overrides[require_inspect] = lambda: fake_user
            try:
                with (
                    patch.object(app_module, 'DATABASE', test_db),
                    patch.object(app_module, '_schema_ready', False),
                    patch.object(feedback_reflow, 'REFLOW_DIR', test_reflow),
                    patch.object(feedback_reflow, 'MANIFEST_PATH', test_reflow / 'manifest.json'),
                    patch.object(feedback_reflow.parcel_store, 'import_parcels', return_value=(1, 0)),
                    patch('backend.inspection_statistics.statistics_predictions', return_value=[]),
                ):
                    client = TestClient(app_module.app)
                    sample_file = ROOT / 'samples' / 'crushed.jpg'
                    if sample_file.is_file():
                        resp = client.post('/api/inspections', data={'sample_id': 'crushed', 'size': '416', 'threshold': '0.25'})
                    else:
                        resp = client.post(
                            '/api/inspections',
                            files={'photo': ('demo.jpg', _procedural_damaged_jpeg(), 'image/jpeg')},
                            data={'size': '416', 'threshold': '0.25'},
                        )
                    self.assertEqual(resp.status_code, 201, resp.text)
                    rec = resp.json()
                    self.assertIn(rec['engine'], ('cvbox-v2-dual-onnx-cpu', 'yolo11n-seg-onnx-cpu'))
                    self.assertTrue(rec['has_mask'])
                    self.assertTrue(rec['handling_plans'])

                    # Saved mask endpoint returns valid PNG.
                    mask_resp = client.get(f"/api/inspections/{rec['id']}/mask")
                    self.assertEqual(mask_resp.status_code, 200)
                    self.assertTrue(mask_resp.content.startswith(b'\x89PNG'))

                    # Manual review records reviewer, timestamp, and auto-reflows to dataset.
                    region_types = {'0': 'tear'} if rec.get('regions') else {}
                    rev = client.put(
                        f"/api/inspections/{rec['id']}/review",
                        json={'decision': 'damaged', 'types': ['tear', 'collapse'], 'region_types': region_types},
                    )
                    self.assertEqual(rev.status_code, 200, rev.text)
                    updated = rev.json()
                    self.assertEqual(updated['reviewer'], 'qa_tester')
                    self.assertTrue(updated['reviewed_at'])
                    self.assertTrue(updated['reflowed'])
                    self.assertTrue(updated['reflow']['reflowed'])
                    self.assertTrue((test_reflow / 'data.yaml').is_file())

                    # Multi-criteria history search matches reviewer and damage type.
                    found = client.get('/api/inspections', params={'reviewer': 'qa_tester', 'damage_type': 'tear'})
                    self.assertEqual(found.status_code, 200)
                    self.assertEqual(len(found.json()), 1)

                    # Feedback dataset summary & zip export.
                    fb = client.get('/api/feedback-dataset')
                    self.assertEqual(fb.status_code, 200)
                    self.assertEqual(fb.json()['total'], 1)
                    zip_resp = client.get('/api/feedback-dataset/export.zip')
                    self.assertEqual(zip_resp.status_code, 200)
                    self.assertTrue(zip_resp.content.startswith(b'PK'))

                    # CSV management report export.
                    csv_resp = client.get('/api/inspection-stats/export.csv')
                    self.assertEqual(csv_resp.status_code, 200)
                    self.assertIn('破损类型占比', csv_resp.content.decode('utf-8-sig'))
            finally:
                app_module.app.dependency_overrides.clear()


if __name__ == '__main__':
    unittest.main()
