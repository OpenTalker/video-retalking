from pathlib import Path
import tempfile
import unittest
from utils.workspace import job_directory


class WorkspaceTest(unittest.TestCase):
    def test_isolated_nested_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            with job_directory(folder) as first:
                (first / "result.mp4").write_bytes(b"original")
                with job_directory(folder) as second:
                    self.assertNotEqual(first, second)
                    self.assertFalse((second / "result.mp4").exists())
                self.assertFalse(second.exists())
                self.assertEqual((first / "result.mp4").read_bytes(), b"original")
            self.assertFalse(first.exists())

    def test_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "cancel"):
                with job_directory(folder) as job:
                    raise ValueError("cancel")
            self.assertFalse(job.exists())

    def test_webui_preserves_uploads(self):
        from unittest.mock import Mock, patch
        import webUI
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video, audio = root / 'a.b.mp4', root / 'speech.wav'
            video.write_bytes(b'video')
            audio.write_bytes(b'audio')
            progress = Mock()
            progress.tqdm.side_effect = iter

            def run(argv, check):
                self.assertTrue(check)
                if argv[0] == 'ffmpeg':
                    manifest = Path(argv[argv.index('-i') + 1])
                    self.assertEqual(manifest.read_text(), "file 'part0.mp4'\nfile 'part1.mp4'\n")
                    self.assertTrue((manifest.parent / 'part0.mp4').exists())
                else:
                    self.assertIn(str(video), argv)
                    self.assertIn(str(audio), argv)
                Path(argv[-1]).write_bytes(b'result')

            with patch.object(webUI, 'job_directory', lambda _: job_directory(root)), \
                    patch.object(webUI, 'Path', lambda name: root / name), \
                    patch.object(webUI.subprocess, 'run', side_effect=run):
                result = webUI.convert(None, str(video), str(audio), progress)
                with patch.object(webUI, 'split_media', side_effect=[[video, video], [audio, audio]]):
                    joined = webUI.convert(1, str(video), str(audio), progress)
                self.assertNotEqual(result, joined)
                self.assertEqual(Path(joined).read_bytes(), b'result')
            self.assertEqual(Path(result).read_bytes(), b'result')
            self.assertEqual(video.read_bytes(), b'video')
            self.assertEqual(audio.read_bytes(), b'audio')
            self.assertFalse(list(root.glob('job-*')))
