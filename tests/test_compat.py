import hashlib
"""Run from the repository root with python -m unittest discover -s tests."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image


class Regression(unittest.TestCase):
    def test_alignment(self):
        from third_part.face3d.util.preprocess import align_img
        points = np.array([[-1, 1, 0], [1, 1, 0], [0, 0, 1],
                           [-1, -1, 0], [1, -1, 0]], dtype=float)
        params, image, lm, _ = align_img(Image.new("RGB", (256, 256)),
                                         points[:, :2]*102 + 128, points)
        np.testing.assert_allclose(params, [256, 256, 1, 128, 128], atol=1e-6)
        self.assertEqual(image.size, (224, 224))
        self.assertEqual(lm.shape, (5, 2))

    def test_mel(self):
        from utils import audio
        mel = audio.melspectrogram(np.zeros(16000, dtype=np.float32))
        self.assertEqual(mel.shape[0], 80)
        self.assertTrue(np.isfinite(mel).all())

    def test_cli(self):
        subprocess.run([sys.executable, 'inference.py', '--help'],
                       stdout=subprocess.DEVNULL, check=True, timeout=180)

    def test_detection(self):
        from third_part.face3d.extract_kp_videos import KeypointExtractor
        model = KeypointExtractor.__new__(KeypointExtractor)
        model.detector = Mock()
        detect = model.detector.get_landmarks_from_image
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        for value in (None, []):
            detect.return_value = value
            np.testing.assert_equal(model.extract_keypoint(frame), -np.ones((68, 2)))
        points = np.ones((68, 2))
        detect.side_effect = [[points], []]
        with tempfile.TemporaryDirectory() as d:
            result = model.extract_keypoint([frame, frame], os.path.join(d, 'kp.txt'), False)
            np.testing.assert_equal(result, np.stack([points, points]))
        for error in (RuntimeError, TypeError, IndexError):
            detect.side_effect = error('backend')
            with self.assertRaises(error):
                model.extract_keypoint(frame)

    def test_affine(self):
        from third_part.GPEN import align_faces as align
        pts = np.float32([[10, 10], [40, 10], [30, 20], [20, 40], [40, 40]])
        with patch.object(align.cv2, 'getAffineTransform', wraps=align.cv2.getAffineTransform) as fn:
            align.warp_and_crop_face(np.zeros((64, 64, 3), np.uint8), pts, pts,
                                     align_type='_'.join(['cv2', 'affine']))
            self.assertEqual(fn.call_count, 2)

    def test_lnet_forward(self):
        import torch
        from models.LNet import LNet
        with torch.inference_mode():
            out = LNet().eval()(torch.zeros(1, 1, 80, 16), torch.zeros(1, 6, 96, 96))
        self.assertEqual(tuple(out.shape), (1, 3, 96, 96))
        self.assertTrue(torch.isfinite(out).all())

    def test_detector_api(self):
        import face_alignment
        from third_part.face3d.extract_kp_videos import KeypointExtractor
        with patch.object(face_alignment, 'FaceAlignment') as ctor:
            KeypointExtractor()
            self.assertIn(ctor.call_args.args[0], face_alignment.LandmarksType)

    def test_quickstart(self):
        import quickstart
        self.assertTrue(quickstart.build().blocks)
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'model.bin'
            assets = [(str(dest), 4, 'https://example.invalid/model.bin')]
            with patch.object(quickstart, 'ASSETS', assets), patch.dict(quickstart.SHA256, {str(dest): hashlib.sha256(b'1234').hexdigest()}):
                self.assertEqual(len(quickstart.missing()), 1)
                dest.write_bytes(b'1234')
                self.assertEqual(quickstart.missing(), [])
                dest.write_bytes(b'123')
                with self.assertRaises(quickstart.gr.Error):
                    quickstart.missing()
