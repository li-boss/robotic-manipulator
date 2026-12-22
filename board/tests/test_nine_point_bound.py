"""九点资料核对：无关姿态按钮变化不使其失效，引用内容变化仍失效（用户2026-12-04）。不连接机械臂。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import simulate
from manipulation_geometry import digest


class BoundTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='nine_bound_')
        self.addCleanup(self.folder.cleanup)
        self.demo = simulate.application(Path(self.folder.name))
        self.source = self.demo.nine_point
        sample = dict(slot=1, name='左上', pixel=[1, 2], stage_orders={'above': [1, 2, 3, 4, 5, 6]},
                      stage_motion_ms={'above': 1000}, above=[103, 15, 58, 85, 90])
        self.saved = dict(source_type='user_report', operator_report=True, report='r', cards_sha256='c' * 64,
                          states_sha256='a' * 64, samples=[sample])
        self.setup_ = dict(arm_config_sha256=digest(self.demo.control.config()), baseline=None, common={},
                           samples=[], validations=[], mapping_mode='reported_cards',
                           reported_mapping=dict(self.saved, fit={'x': 1}))

    def test_unrelated_button_change_keeps_reference(self):
        rebuilt = dict(self.saved, states_sha256='b' * 64)       # 只有整个姿态文件指纹不同
        with patch.object(self.source, 'reported_source', return_value=rebuilt):
            self.source.bound(self.setup_)

    def test_referenced_button_change_still_invalidates(self):
        sample = dict(self.saved['samples'][0], above=[104, 15, 58, 85, 90])
        rebuilt = dict(self.saved, states_sha256='b' * 64, samples=[sample])
        with patch.object(self.source, 'reported_source', return_value=rebuilt):
            with self.assertRaisesRegex(ValueError, '九点资料失效'):
                self.source.bound(self.setup_)


if __name__ == '__main__':
    unittest.main()
