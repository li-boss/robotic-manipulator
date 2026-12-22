"""Offline regression checks for the A plugin and its shared v6 locator."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

PC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PC))

from block_vision import yolo_detector as plugin
from block_vision.yolov8x.waste_vision.top_face import TopFaceLocator


class YoloPluginTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.weights = root / 'yolov8x/data/a_blocks/weights/best.pt'
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b'test weights')
        config = Path('yolov8x/configs/a_top_face_hsv.json')
        (root / config).parent.mkdir(parents=True)
        (root / config).write_bytes((plugin.ROOT / config).read_bytes())
        self.model = Mock(task='detect', names=dict(enumerate(plugin.EXPECTED_NAMES)))
        self.loader = Mock(return_value=self.model)
        for change in (patch.object(plugin, 'ROOT', root),
                       patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=self.loader)),
                       patch.dict(os.environ, BLOCK_VISION_WEIGHTS='', BLOCK_VISION_HSV_CONFIG='')):
            change.start()
            self.addCleanup(change.stop)

    def test_defaults_and_mixed_quality_in_one_frame(self):
        detector = plugin.YoloBlockDetector()
        self.loader.assert_called_once_with(str(self.weights))
        self.assertIs(type(detector.locator), TopFaceLocator)
        self.assertEqual(detector.locator.algorithm_version, 'top-face-adaptive-v6')
        self.assertEqual(detector.locator.config['classes']['block_blue']['dim_value_min'], 100)

        # Four separate blue tops: quad, clipped corners, holes, low YOLO score.
        image = np.full((480, 640, 3), 220, dtype=np.uint8)
        blue = tuple(map(int, cv2.cvtColor(np.uint8([[[103, 230, 225]]]),
                                           cv2.COLOR_HSV2BGR)[0, 0]))
        boxes = []
        for x, y, cut, score in [(80, 40, 0, .9), (380, 40, 25, .95),
                                  (80, 270, 0, .8), (380, 270, 0, .4)]:
            c, r = cut, 120 - cut
            polygon = np.array([(c, 0), (r, 0), (120, c), (120, r),
                                (r, 120), (c, 120), (0, r), (0, c)], np.int32)
            cv2.fillConvexPoly(image, polygon + [x, y], blue)
            boxes.append(SimpleNamespace(cls=np.array([0]), conf=np.array([score]),
                         xyxy=np.array([[x - 30, y - 25, x + 150, y + 165]])))
        image[305:355, 92:130] = 220
        image[305:355, 151:189] = 220
        self.model.predict.return_value = [SimpleNamespace(orig_shape=(480, 640), boxes=boxes)]
        found = detector.detect(image)
        targets = detector.last_result['targets']
        self.assertEqual([t['top_face']['quality']['level'] for t in targets],
                         ['high', 'medium', 'low', 'high'])
        self.assertEqual([t['plugin_output'] for t in targets],
                         ['candidate', 'review', 'review', 'low_confidence'])
        self.assertEqual(len(found), 1)
        self.assertEqual(len(found[0].corners), 4)
        np.testing.assert_allclose(found[0].center, [140, 100], atol=2)

    def test_explicit_weights_override_environment_and_lfs_pointer_is_rejected(self):
        other = self.weights.with_name('other.pt')
        other.write_text('version https://git-lfs.github.com/spec/v1\n', encoding='ascii')
        os.environ['BLOCK_VISION_WEIGHTS'] = str(other)
        with self.assertRaisesRegex(ValueError, 'git lfs pull'):
            plugin.YoloBlockDetector()
        self.loader.assert_not_called()
        plugin.YoloBlockDetector(weights=self.weights)
        self.loader.assert_called_once_with(str(self.weights))
