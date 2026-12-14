"""Offline regression tests for inspection size and confidence validation."""

import inspect as inspect_module
import unittest
from decimal import Decimal
from pathlib import Path

from fastapi import HTTPException

from backend.app import ALLOWED_SIZES, detection_settings, inspect as inspect_endpoint
from backend.detector import SIZES


class DetectionSettingsTests(unittest.TestCase):
    def test_allowed_sizes_match_ui_and_detector(self):
        self.assertEqual(ALLOWED_SIZES, (320, 416, 640))
        self.assertEqual(SIZES, (320, 416, 640))

    def test_320_and_boundary_sizes_are_accepted(self):
        for size in ALLOWED_SIZES:
            self.assertEqual(detection_settings(size, 0.25), (size, 0.25))

    def test_decimal_threshold_forms_are_equivalent(self):
        for value in (0.25, 0.250, '.25', '0.250', Decimal('0.250')):
            self.assertEqual(detection_settings(320, value), (320, 0.25))

    def test_threshold_is_rounded_before_validation(self):
        self.assertEqual(detection_settings(416, 0.2549), (416, 0.25))
        self.assertEqual(detection_settings(640, 0.255), (640, 0.26))

    def test_invalid_size_or_threshold_raise_400(self):
        for size, threshold in ((500, 0.25), (320, 0), (320, 1), (320, 0.00), (320, 1.00)):
            with self.assertRaises(HTTPException) as caught:
                detection_settings(size, threshold)
            self.assertEqual(caught.exception.status_code, 400)
            self.assertIn('0.01–0.99', caught.exception.detail)

    def test_form_signature_uses_numeric_float(self):
        signature = inspect_module.signature(inspect_endpoint)
        self.assertIs(signature.parameters['size'].annotation, int)
        self.assertIs(signature.parameters['threshold'].annotation, float)

    def test_frontend_numeric_input_accepts_decimal_strings(self):
        html = (Path(__file__).resolve().parents[1] / 'frontend' / 'index.html').read_text(encoding='utf-8')
        self.assertIn('name="size"', html)
        self.assertIn('<option value="320">', html)
        self.assertIn('name="threshold"', html)
        self.assertIn('type="number"', html)
        self.assertIn('step="0.01"', html)
        self.assertIn('min="0.01"', html)
        self.assertIn('max="0.99"', html)


if __name__ == '__main__':
    unittest.main()
