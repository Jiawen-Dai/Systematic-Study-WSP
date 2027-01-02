import contextlib
import errno
import io
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from utils import RunLogger, atomic_torch_save, atomic_torch_save_many


class RunLoggerTests(unittest.TestCase):
    def test_write_and_close_failure_keeps_console_logging(self):
        handle = Mock()
        handle.write.side_effect = OSError(errno.ENOSPC, "write failed")
        handle.close.side_effect = OSError(errno.ENOSPC, "close flush failed")
        with tempfile.TemporaryDirectory() as directory:
            with patch("utils.Path.open", return_value=handle):
                logger = RunLogger(directory, enabled=True)
            output = io.StringIO()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                logger.log("first batch", loss=1.0)
                with contextlib.redirect_stdout(output):
                    logger.log("training continues", console=True, loss=0.9)
                logger.close()
            self.assertTrue(caught)
            self.assertIn("training continues", output.getvalue())
            handle.write.assert_called_once()
            handle.close.assert_called_once()

    def test_close_failure_is_nonfatal_and_not_retried(self):
        handle = Mock()
        handle.close.side_effect = OSError(errno.ENOSPC, "close flush failed")
        with tempfile.TemporaryDirectory() as directory:
            with patch("utils.Path.open", return_value=handle):
                logger = RunLogger(directory, enabled=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                logger.close()
                logger.close()
                logger.log("already closed", loss=1.0)
            self.assertTrue(caught)
            handle.close.assert_called_once()
            handle.write.assert_not_called()


class AtomicCheckpointTests(unittest.TestCase):
    def test_interrupted_copy_preserves_checkpoints_and_removes_temporary_files(self):
        copyfile = shutil.copyfile
        for failing_copy in (1, 2):
            with self.subTest(failing_copy=failing_copy):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    paths = [root / "latest.pt", root / "best.pt"]
                    for index, path in enumerate(paths):
                        atomic_torch_save({"value": torch.tensor([index])}, path)
                    originals = {path: path.read_bytes() for path in paths}
                    copies = 0

                    def interrupted_copy(source, destination):
                        nonlocal copies
                        copies += 1
                        if copies == failing_copy:
                            Path(destination).write_bytes(b"partial checkpoint")
                            raise OSError(errno.ENOSPC, "copy interrupted")
                        return copyfile(source, destination)

                    with patch(
                        "utils.os.link",
                        side_effect=OSError(errno.EXDEV, "hard links unavailable"),
                    ), patch("utils.shutil.copyfile", side_effect=interrupted_copy):
                        with self.assertRaises(OSError) as caught:
                            atomic_torch_save_many({"value": torch.tensor([99])}, paths)
                    self.assertEqual(caught.exception.errno, errno.ENOSPC)
                    for path in paths:
                        self.assertEqual(path.read_bytes(), originals[path])
                    self.assertEqual(set(root.iterdir()), set(paths))

    def test_saved_names_survive_independent_replacement(self):
        for force_copy in (False, True):
            with self.subTest(force_copy=force_copy):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    latest, best = root / "latest.pt", root / "best.pt"
                    link_context = (
                        patch(
                            "utils.os.link",
                            side_effect=OSError(errno.EXDEV, "hard links unavailable"),
                        )
                        if force_copy
                        else contextlib.nullcontext()
                    )
                    with link_context:
                        atomic_torch_save_many(
                            {"value": torch.tensor([1])}, [latest, best, latest]
                        )
                    self.assertEqual(latest.read_bytes(), best.read_bytes())
                    atomic_torch_save({"value": torch.tensor([2])}, latest)
                    self.assertEqual(
                        torch.load(latest, weights_only=False)["value"].item(), 2
                    )
                    self.assertEqual(
                        torch.load(best, weights_only=False)["value"].item(), 1
                    )
                    self.assertEqual(set(root.iterdir()), {latest, best})


if __name__ == "__main__":
    unittest.main()
