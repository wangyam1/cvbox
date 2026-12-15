"""Prism 5-view UI contract and evaluation metric regression checks (cvbox v2)."""

import json
import unittest
from pathlib import Path

from backend.evaluation_metrics import average_precision, binary_metrics, roc_metrics

ROOT = Path(__file__).resolve().parents[1]


class PrismDashboardContractTests(unittest.TestCase):
    def test_five_views_and_accessible_navigation_present(self):
        html = (ROOT / 'frontend' / 'index.html').read_text(encoding='utf-8')
        expected_views = (
            ('view-home', '总览'),
            ('view-inspect', '智能质检台'),
            ('view-eval', '模型评估'),
            ('view-datagen', '数据与标注'),
            ('view-archive', '质检档案'),
        )
        for view_id, label in expected_views:
            self.assertIn(f'id="{view_id}"', html, f'Missing view container {view_id}')
            self.assertIn(f'data-testid="{view_id}"', html, f'Missing stable testid for {view_id}')
            self.assertIn(label, html, f'Missing accessible navigation label {label}')

        # Verify standalone login page exists and has demo-login hook + theme toggle.
        login_html = (ROOT / 'frontend' / 'login.html').read_text(encoding='utf-8')
        self.assertIn('id="login-form"', login_html)
        self.assertIn('id="demo-login-btn"', login_html)
        self.assertIn('id="theme-toggle"', login_html)

    def test_legacy_debug_panels_and_external_cdns_removed(self):
        html = (ROOT / 'frontend' / 'index.html').read_text(encoding='utf-8')
        js = (ROOT / 'frontend' / 'cvbox-app.js').read_text(encoding='utf-8')
        login_html = (ROOT / 'frontend' / 'login.html').read_text(encoding='utf-8')
        legacy_tokens = (
            'binary-confusion-panel',
            'roc-supplement-panel',
            'onnx-results-panel',
            'multiclass-confusion-panel',
            'benchmark-matrix-panel',
        )
        for token in legacy_tokens:
            self.assertNotIn(token, html, f'Legacy debug panel {token} should not exist in Prism v2 UI')
        for asset_name, text in (('index.html', html), ('login.html', login_html), ('cvbox-app.js', js)):
            self.assertNotIn('cdn.jsdelivr.net', text, f'Unexpected external CDN in {asset_name}')
            self.assertNotIn('fonts.googleapis.com', text, f'Unexpected external font CDN in {asset_name}')

    def test_overlay_controls_and_two_tier_legend_present(self):
        html = (ROOT / 'frontend' / 'index.html').read_text(encoding='utf-8')
        self.assertIn('id="inspect-camera"', html)
        self.assertIn('capture="environment"', html)
        self.assertIn('id="canvas-overlay"', html)
        self.assertIn('id="overlay-opacity-scale"', html)
        self.assertIn('#FFB9A8', html)
        self.assertIn('#A8D8FF', html)
        self.assertIn('#D9C4FF', html)
        self.assertIn('id="inspect-grade-probs"', html)
        self.assertIn('id="cond-wet-card"', html)
        self.assertIn('id="cond-collapse-card"', html)
        self.assertIn('id="inspect-explain-bars"', html)
        # Verify Training Data Showcase & Dual-Cohort Eval UI elements
        self.assertIn('id="training-data-showcase-panel"', html)
        self.assertIn('id="dataset-showcase-grid"', html)
        self.assertIn('id="ds-split-grade-chart"', html)
        self.assertIn('id="ds-defect-growth-chart"', html)
        self.assertIn('id="cohort-btn-v4"', html)
        self.assertIn('id="cohort-btn-s85"', html)

    def test_v2_evaluation_report_schema_when_present(self):
        report_path = ROOT / 'models' / 'eval-v2-report.json'
        if not report_path.is_file():
            self.skipTest('models/eval-v2-report.json not yet generated')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        self.assertIn('binary_strict85', report)
        self.assertEqual(report['binary_strict85']['samples'], 85)
        self.assertEqual(report['binary_strict85']['positives'], 51)
        self.assertEqual(report['binary_strict85']['negatives'], 34)
        self.assertIn('grading_test', report)
        self.assertIn('ablation', report)
        self.assertIn('overlay_eval', report)
        self.assertIn('wet_collapse_eval', report)

    def test_metric_helpers(self):
        metric = binary_metrics([(True, True), (False, False), (False, True), (True, False)])
        self.assertEqual(metric['tp'], 1)
        self.assertEqual(metric['tn'], 1)
        self.assertEqual(metric['fp'], 1)
        self.assertEqual(metric['fn'], 1)
        self.assertAlmostEqual(metric['precision'], 0.5)
        self.assertAlmostEqual(metric['recall'], 0.5)
        self.assertAlmostEqual(average_precision([1, 0], [0.9, 0.1]), 1.0)
        roc = roc_metrics([
            {'damage_score': 0.9, 'damage_targets': 1},
            {'damage_score': 0.8, 'damage_targets': 1},
            {'damage_score': 0.2, 'damage_targets': 0},
            {'damage_score': 0.1, 'damage_targets': 0},
        ])
        self.assertAlmostEqual(roc['auc'], 1.0)


if __name__ == '__main__':
    unittest.main()
