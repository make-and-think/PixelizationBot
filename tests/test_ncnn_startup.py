import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from export_ncnn import OUTPUTS, load_or_build


class NcnnStartupTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name) / "cache"
        self.inputs = [Path(tmp.name) / name for name in ("generator", "alias", "reference")]
        for path in self.inputs:
            path.write_bytes(b"initial")
        self.graph = Mock()

    def load(self, **kwargs):
        return load_or_build(self.inputs, self.graph, directory=self.directory, **kwargs)

    @staticmethod
    def write_model(graph, directory):
        for name in OUTPUTS:
            (directory / name).write_bytes(b"verified")
        return "new"

    @patch("export_ncnn.NcnnModel", return_value="cached")
    @patch("export_ncnn.export", side_effect=write_model)
    def test_build_reuse_and_invalidation(self, export, model):
        self.assertEqual(self.load(), "new")
        self.assertEqual(self.load(), "cached")
        self.graph.assert_called_once()
        for path in self.inputs:
            path.write_bytes(b"updated")
            self.assertEqual(self.load(), "new")
        (self.directory / OUTPUTS[0]).unlink()
        self.assertEqual(self.load(), "new")
        (self.directory / OUTPUTS[1]).write_bytes(b"damaged")
        self.assertEqual(self.load(), "new")
        self.assertEqual(self.load(force=True), "new")
        self.assertEqual(self.load(), "cached")

    def test_failed_validation_preserves_previous_export(self):
        with patch("export_ncnn.export", side_effect=self.write_model):
            self.load()
        with patch("export_ncnn.export", side_effect=AssertionError("validation failed")):
            with self.assertRaisesRegex(AssertionError, "validation failed"):
                self.load(force=True)
        with patch("export_ncnn.NcnnModel", return_value="cached"):
            self.assertEqual(self.load(), "cached")
