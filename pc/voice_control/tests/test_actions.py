"""验证语音分类只向统一执行器分发一次；不连接开发板。"""
import unittest
from unittest.mock import Mock, patch

from pc.voice_control.actions import VoiceMode
from pc.voice_control.pipeline import run_once
from pc.voice_control.text_classification.classifier import ActionPrediction
from pc.voice_control.text_classification.commands import NO_COMMAND, load_commands


class ActionDispatchTests(unittest.TestCase):
    def test_all_commands_are_handled(self):
        voice = VoiceMode(Mock())
        self.assertEqual(set(voice.handlers), set(load_commands()) - {NO_COMMAND})

    def test_pipeline_dispatches_once(self):
        recognizer = Mock()
        recognizer.transcribe.return_value = '回到竖直姿态'
        classifier = Mock()
        classifier.predict.return_value = ActionPrediction('POSE_VERTICAL', .9)
        voice = Mock()
        voice.handle.return_value = True
        self.assertTrue(run_once('sample.wav', recognizer, Mock(), classifier=classifier,
                                 voice=voice, log=lambda _: None))
        voice.handle.assert_called_once_with('POSE_VERTICAL', '回到竖直姿态')

    def test_garbage_sorting_needs_sort_enabled_in_the_session(self):
        client, log = Mock(), Mock()
        voice = VoiceMode(client, log=log, detector=Mock())
        voice.current = Mock(return_value={'busy': False, 'sort': None})
        self.assertFalse(voice.handle('START_GARBAGE_SORTING', '开启垃圾分拣'))
        self.assertEqual(client.mock_calls, [])
        log.assert_called_once_with('本句不执行：当前语音会话没有开启垃圾分拣')

    def test_garbage_sorting_starts_one_sort_attempt(self):
        client, log, detector = Mock(), Mock(), Mock()
        client.voice_sort.return_value = {'request_id': 'r' * 32}
        voice = VoiceMode(client, log=log, detector=detector)
        voice.session = 's' * 32
        voice.current = Mock(return_value={'busy': False, 'sort': {'min_score': 0.5}})
        for status, expected in (('sorted', True), ('scanned', True), ('not_submitted', False), ('failed', False)):
            with self.subTest(status=status), patch('pc.voice_control.actions.sort_attempt', return_value=status) as run:
                client.voice_sort.reset_mock()
                self.assertIs(voice.handle('START_GARBAGE_SORTING', '开启垃圾分拣'), expected)
                client.voice_sort.assert_called_once_with('s' * 32, '开启垃圾分拣')
                run.assert_called_once_with(client, detector, 's' * 32, 'r' * 32, log)

    def test_garbage_sorting_passes_context_once(self):
        client, log = Mock(), Mock()
        for result in (True, False):
            with self.subTest(result=result), patch(
                'pc.voice_control.actions.VoiceMode.garbage_sorting', return_value=result
            ) as execute:
                voice = VoiceMode(client, log=log)
                voice.current = Mock(return_value={'busy': False})
                self.assertIs(voice.handle('START_GARBAGE_SORTING', '开启垃圾分拣'), result)
                execute.assert_called_once_with('开启垃圾分拣')

    def test_garbage_sorting_requires_available_session(self):
        for mode in (None, {'busy': True}):
            with self.subTest(mode=mode), patch(
                'pc.voice_control.actions.VoiceMode.garbage_sorting'
            ) as execute:
                voice = VoiceMode(Mock(), log=Mock())
                voice.current = Mock(return_value=mode)
                self.assertFalse(voice.handle('START_GARBAGE_SORTING', '开启垃圾分拣'))
                execute.assert_not_called()

    def test_no_command_does_not_dispatch(self):
        recognizer = Mock()
        recognizer.transcribe.return_value = '你好'
        classifier = Mock()
        classifier.predict.return_value = ActionPrediction(NO_COMMAND, .8)
        voice = Mock()
        self.assertFalse(run_once('sample.wav', recognizer, Mock(), classifier=classifier,
                                  voice=voice, log=lambda _: None))
        voice.handle.assert_not_called()

    def test_text_input_uses_same_dispatch_without_asr(self):
        classifier = Mock()
        classifier.predict.return_value = ActionPrediction('POSE_VERTICAL', .9)
        voice = Mock()
        voice.handle.return_value = True
        self.assertTrue(run_once('回到竖直姿态', None, Mock(), classifier=classifier,
                                 voice=voice, is_text=True, log=lambda _: None))
        classifier.predict.assert_called_once_with('回到竖直姿态')
        voice.handle.assert_called_once_with('POSE_VERTICAL', '回到竖直姿态')


if __name__ == '__main__':
    unittest.main()
