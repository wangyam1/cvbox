"""Comprehensive regression tests for cvbox v2 Dual-Engine ONNX, Overlay, SQLite, and API."""

from __future__ import annotations

import hashlib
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
from backend import parcel_store
from backend.dual_engine import (
    DEFECT_NAMES,
    GRADE_NAMES,
    INSPECT_V2_ONNX,
    MANIFEST_PATH,
    SEG_V2_ONNX,
    analyze_parcel_v2,
    v2_models_ready,
)
from backend.overlay_renderer import (
    TIER_STYLES,
    build_two_tier_regions,
    render_two_tier_overlay_png,
)
from backend.vision_priors import compute_prior_maps, prepare_inspect_inputs, project_heatmap_to_original

ROOT = Path(__file__).resolve().parents[1]


def _make_box_jpeg(*, damaged: bool = False, wet: bool = False) -> bytes:
    h, w = 420, 560
    img = np.full((h, w, 3), (228, 232, 238), dtype=np.uint8)
    cv2.rectangle(img, (100, 70), (460, 360), (192, 155, 108), -1)
    cv2.rectangle(img, (100, 70), (460, 360), (132, 102, 68), 3)
    cv2.rectangle(img, (262, 70), (298, 360), (222, 212, 192), -1)
    if damaged:
        pts = np.array([[135, 115], [240, 105], [275, 200], [185, 225], [125, 175]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (56, 42, 32))
        cv2.line(img, (125, 175), (320, 260), (36, 28, 22), 5)
    if wet:
        arr = img.astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        stain = ((xx - 365) ** 2 / 65.0 ** 2 + (yy - 245) ** 2 / 55.0 ** 2) <= 1.0
        soft = cv2.GaussianBlur(stain.astype(np.float32), (25, 25), 0)
        arr[:, :, 0] *= (1.0 - 0.34 * soft)
        arr[:, :, 1] *= (1.0 - 0.38 * soft)
        arr[:, :, 2] *= (1.0 - 0.44 * soft)
        img = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img, mode='RGB').save(buf, format='JPEG', quality=92)
    return buf.getvalue()


class VisionPriorAndOverlayTests(unittest.TestCase):
    def test_physics_spectral_prior_shapes_and_ranges(self):
        rgb = np.asarray(Image.open(io.BytesIO(_make_box_jpeg(wet=True))).convert('RGB'))
        inp_rgb, inp_prior, crop_meta = prepare_inspect_inputs(rgb, parcel_mask=None)
        self.assertEqual(inp_rgb.shape, (1, 3, 224, 224))
        self.assertEqual(inp_prior.shape, (1, 4, 224, 224))
        self.assertEqual(inp_prior.dtype, np.float32)
        self.assertGreaterEqual(float(inp_prior.min()), 0.0)
        self.assertLessEqual(float(inp_prior.max()), 1.0)
        priors_direct = compute_prior_maps(cv2.resize(rgb, (224, 224)))
        self.assertEqual(priors_direct.shape, (4, 224, 224))
        hm = np.zeros((28, 28), dtype=np.float32)
        hm[10:18, 10:18] = 0.9
        proj = project_heatmap_to_original(hm, crop_meta)
        self.assertEqual(proj.shape, (rgb.shape[0], rgb.shape[1]))
        self.assertGreater(float(proj.max()), 0.5)

    def test_two_tier_overlay_seg_wet_collapse_and_insufficient_evidence(self):
        h, w = 200, 260
        rgb = np.full((h, w, 3), 200, dtype=np.uint8)
        parcel = np.zeros((h, w), dtype=bool)
        parcel[20:180, 30:230] = True

        # Case 1: Segmentation mask + wet + collapse heatmap fallback (seg wins overlap)
        seg_mask = np.zeros((h, w), dtype=bool)
        seg_mask[40:100, 50:110] = True
        wet_hm = np.zeros((h, w), dtype=np.float32)
        wet_hm[50:140, 120:190] = 0.88
        col_hm = np.zeros((h, w), dtype=np.float32)
        col_hm[40:160, 50:150] = 0.72  # overlaps seg AND wet

        regions, pairs, loc_status, loc_note = build_two_tier_regions(
            image_shape=(h, w),
            parcel_mask=parcel,
            seg_damage_items=[(seg_mask, 0.85, 'damage')],
            heatmaps_full={'wet': wet_hm, 'collapse': col_hm, 'damage': np.zeros((h, w), dtype=np.float32)},
            defect_flags={'wet': (True, 0.90), 'collapse': (True, 0.86)},
            is_damaged=True,
            primary_defect='tear',
            heatmap_thresholds={
                'wet': {'response_threshold': 0.45, 'min_area_ratio': 0.005},
                'collapse': {'response_threshold': 0.45, 'min_area_ratio': 0.005},
                'damage': {'response_threshold': 0.45, 'min_area_ratio': 0.005},
            },
        )
        self.assertEqual(loc_status, 'seg_and_heatmap')
        tiers = {(r['evidence_tier'], r['damage_type'], r['color'], r['alpha']) for r in regions}
        self.assertIn(('seg_mask', 'tear', TIER_STYLES['seg_damage']['fill_hex'], 0.28), tiers)
        self.assertIn(('heatmap_fallback', 'wet', TIER_STYLES['heatmap_wet']['fill_hex'], 0.22), tiers)
        self.assertIn(('heatmap_fallback', 'collapse', TIER_STYLES['heatmap_collapse']['fill_hex'], 0.22), tiers)

        # Verify Tier-2 heatmap masks NEVER overlap Tier-1 segmentation pixels (even after morphology).
        seg_pixels = np.zeros((h, w), dtype=bool)
        for mk, meta in pairs:
            if meta['evidence_tier'] == 'seg_mask':
                seg_pixels |= mk
        for mk, meta in pairs:
            if meta['evidence_tier'] == 'heatmap_fallback':
                self.assertEqual(int((mk & seg_pixels).sum()), 0, 'Tier-2 heatmap overlapped excluded Tier-1 seg pixels')

        # Render PNG and verify RGBA/RGB PNG signature.
        png = render_two_tier_overlay_png(rgb, parcel, pairs)
        self.assertTrue(png.startswith(b'\x89PNG'))

        # Case 1b: No valid parcel_mask -> heatmap fallback MUST NOT paint full-image background.
        np_regions, _, np_status, np_note = build_two_tier_regions(
            image_shape=(h, w),
            parcel_mask=None,
            seg_damage_items=[],
            heatmaps_full={'wet': wet_hm, 'collapse': col_hm, 'damage': wet_hm},
            defect_flags={'wet': (True, 0.90), 'collapse': (True, 0.86)},
            is_damaged=True,
        )
        self.assertEqual(np_regions, [])
        self.assertEqual(np_status, 'insufficient_evidence')
        self.assertEqual(np_note, '已判定破损，定位证据不足')

        # Case 2: Damaged but zero seg masks and weak heatmaps -> explicit insufficient evidence message.
        w_regions, _, w_status, w_note = build_two_tier_regions(
            image_shape=(h, w),
            parcel_mask=parcel,
            seg_damage_items=[],
            heatmaps_full={'wet': np.zeros((h, w), dtype=np.float32), 'collapse': np.zeros((h, w), dtype=np.float32), 'damage': np.full((h, w), 0.05, dtype=np.float32)},
            defect_flags={'wet': (False, 0.1), 'collapse': (False, 0.2)},
            is_damaged=True,
            heatmap_thresholds={
                'wet': {'response_threshold': 0.45, 'min_area_ratio': 0.01},
                'collapse': {'response_threshold': 0.45, 'min_area_ratio': 0.01},
                'damage': {'response_threshold': 0.45, 'min_area_ratio': 0.01},
            },
        )
        self.assertEqual(w_status, 'insufficient_evidence')
        self.assertEqual(w_note, '已判定破损，定位证据不足')
        self.assertEqual(w_regions, [])

        # Case 3: Intact -> zero regions.
        i_regions, _, i_status, _ = build_two_tier_regions(
            image_shape=(h, w),
            parcel_mask=parcel,
            seg_damage_items=[(seg_mask, 0.9, 'damage')],
            heatmaps_full={'wet': wet_hm, 'collapse': col_hm, 'damage': wet_hm},
            defect_flags={'wet': (True, 0.9), 'collapse': (True, 0.9)},
            is_damaged=False,
        )
        self.assertEqual(i_status, 'intact')
        self.assertEqual(i_regions, [])


class DualEngineOnnxReleaseTests(unittest.TestCase):
    def test_release_onnx_weights_size_sha256_and_inference(self):
        if not v2_models_ready():
            self.skipTest('v2 release ONNX models not built yet')
        # Strictly < 50,000,000 bytes each (GitHub soft limit & GPT-6.2-Sol DoD).
        self.assertLess(SEG_V2_ONNX.stat().st_size, 50_000_000)
        self.assertLess(INSPECT_V2_ONNX.stat().st_size, 50_000_000)

        if MANIFEST_PATH.is_file():
            manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
            seg_sha = hashlib.sha256(SEG_V2_ONNX.read_bytes()).hexdigest()
            ins_sha = hashlib.sha256(INSPECT_V2_ONNX.read_bytes()).hexdigest()
            self.assertEqual(manifest['models']['seg']['sha256'], seg_sha)
            self.assertEqual(manifest['models']['inspect']['sha256'], ins_sha)

        raw = _make_box_jpeg(damaged=True, wet=True)
        res = analyze_parcel_v2(raw, size=416, threshold=0.25, include_regions=True, include_overlay=True)
        self.assertEqual(res['engine'], 'cvbox-v2-dual-onnx-cpu')
        self.assertIn(res['grading']['grade'], GRADE_NAMES)
        probs = res['grading']['grade_probs']
        self.assertEqual(set(probs.keys()), set(GRADE_NAMES))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=2)

        # CORAL cumulative probability monotonicity: P(>=轻度) >= P(>=中度) >= P(>=重度).
        cum_map = res['grading']['cumulative_probs']
        cum = [cum_map['P(>=轻度)'], cum_map['P(>=中度)'], cum_map['P(>=重度)']]
        self.assertGreaterEqual(cum[0] + 1e-4, cum[1])
        self.assertGreaterEqual(cum[1] + 1e-4, cum[2])

        # Deep learning wet & collapse outputs + Concept-Residual attribution.
        self.assertIn('wet', res['conditions'])
        self.assertIn('collapse', res['conditions'])
        self.assertEqual(set(res['defect_scores'].keys()), set(DEFECT_NAMES))
        self.assertIn('concept_attributions', res['explainability'])
        self.assertIn('structural_residual', res['explainability'])
        self.assertTrue(res['_overlay_png'].startswith(b'\x89PNG'))

        # Verify data-generation batch precheck uses pure-CPU v2 ONNX cleanly (zero PyTorch needed).
        from backend.segmentation import segment_batch
        batch = segment_batch([{'id': 1, 'name': 'synthetic.jpg', 'jpeg': raw}])
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0]['status'], 'verified')
        self.assertEqual(batch[0]['result']['engine'], 'cvbox-v2-dual-onnx-cpu')


class SqliteFirstRunAndLegacyArchiveTests(unittest.TestCase):
    def test_clean_sqlite_boot_demo_login_inspect_and_legacy_archive_compat(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            insp_db = tmp_dir / 'inspections.sqlite3'
            core_db = tmp_dir / 'cvbox.sqlite3'
            reflow_dir = tmp_dir / 'feedback-dataset'
            with (
                patch.object(app_module, 'DATABASE', insp_db),
                patch.object(app_module, '_schema_ready', False),
                patch.object(parcel_store, 'SQLITE_DB', core_db),
                patch.object(parcel_store, '_READY_TARGETS', set()),
                patch.object(feedback_reflow, 'REFLOW_DIR', reflow_dir),
                patch.object(feedback_reflow, 'MANIFEST_PATH', reflow_dir / 'manifest.json'),
                patch.dict('os.environ', {'DATABASE_URL': '', 'CVBOX_DEMO_MODE': '1'}, clear=False),
            ):
                client = TestClient(app_module.app)

                # 1. Standalone login page loads cleanly.
                login_page = client.get('/login')
                self.assertEqual(login_page.status_code, 200)
                self.assertIn('cvbox', login_page.text.lower())

                # 2. Local demo one-click login initializes SQLite & sets HttpOnly cookie.
                demo = client.post('/api/access/demo-login')
                self.assertEqual(demo.status_code, 200, demo.text)
                self.assertTrue(core_db.is_file())
                self.assertEqual(demo.json()['role'], 'admin')

                # 3. /api/access/config & /api/status report SQLite backend & demo mode.
                cfg = client.get('/api/access/config')
                self.assertEqual(cfg.status_code, 200)
                self.assertTrue(cfg.json()['demo_mode'])
                self.assertEqual(cfg.json()['storage_backend'], 'sqlite')

                st = client.get('/api/status')
                self.assertEqual(st.status_code, 200, st.text)
                status_payload = st.json()
                self.assertEqual(status_payload['storage_backend'], 'sqlite')

                # 4. Insert a simulated legacy v1 inspection row (no grading.grade_probs, no collapse/explainability)
                # and verify archive list + detail still read cleanly without crashing.
                with app_module.connect() as conn:
                    legacy_result = {
                        'engine': 'onnx-legacy-v1',
                        'damaged': True,
                        'damage_score': 0.78,
                        'width': 320,
                        'height': 240,
                        'boxes': [],
                        'summary': '旧版记录测试',
                    }
                    conn.execute(
                        'INSERT INTO inspections(created, source, jpeg, result, decision) VALUES(?, ?, ?, ?, ?)',
                        ('2026-10-01T00:00:00+00:00', 'legacy_v1.jpg', _make_box_jpeg(damaged=True),
                         json.dumps(legacy_result, ensure_ascii=False), 'damaged'),
                    )
                    conn.commit()
                    legacy_id = conn.execute('SELECT last_insert_rowid()').fetchone()[0]

                listed = client.get('/api/inspections')
                self.assertEqual(listed.status_code, 200, listed.text)
                self.assertEqual(len(listed.json()), 1)
                detail = client.get(f'/api/inspections/{legacy_id}')
                self.assertEqual(detail.status_code, 200, detail.text)
                self.assertEqual(detail.json()['source'], 'legacy_v1.jpg')

                # 5. Run live inspection upload (when v2 or legacy model ready) -> verify archive + mask + CSV.
                if v2_models_ready():
                    upload_resp = client.post(
                        '/api/inspections',
                        files={'photo': ('wet_box.jpg', _make_box_jpeg(damaged=True, wet=True), 'image/jpeg')},
                        data={'size': '416', 'threshold': '0.25'},
                    )
                    self.assertEqual(upload_resp.status_code, 201, upload_resp.text)
                    rec = upload_resp.json()
                    self.assertEqual(rec['engine'], 'cvbox-v2-dual-onnx-cpu')
                    self.assertTrue(rec['has_mask'])
                    mask_resp = client.get(f"/api/inspections/{rec['id']}/mask")
                    self.assertEqual(mask_resp.status_code, 200)
                    self.assertTrue(mask_resp.content.startswith(b'\x89PNG'))

                    # Manual review + CSV export
                    rev = client.put(
                        f"/api/inspections/{rec['id']}/review",
                        json={'decision': 'damaged', 'types': ['wet', 'collapse'], 'region_types': {}},
                    )
                    self.assertEqual(rev.status_code, 200, rev.text)
                    csv_resp = client.get('/api/inspection-stats/export.csv')
                    self.assertEqual(csv_resp.status_code, 200)
                    self.assertIn('破损类型占比', csv_resp.content.decode('utf-8-sig'))


if __name__ == '__main__':
    unittest.main()
