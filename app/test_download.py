"""Run python app/test_download.py without downloading models or installing packages."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import get_models


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "paddy" / "week4.pt"
        self.path.parent.mkdir()
        meta = {"sha256": sha256(b"test").hexdigest(), "bytes": 4}
        self.path.with_name("inference.json").write_text(json.dumps(meta))
        for key, value in (("ROOT", root), ("IDS", {"paddy": "example"})):
            context = patch.object(get_models, key, value)
            context.start()
            self.addCleanup(context.stop)

    @patch("get_models.urlopen")
    def test_install_and_reuse(self, fetch):
        fetch.return_value = BytesIO(b"test")
        get_models.prepare()
        get_models.prepare()
        self.assertEqual(self.path.read_bytes(), b"test")
        fetch.assert_called_once_with(get_models.RELEASE + "/HAWI_paddy_v1.pt", timeout=60)

    @patch("get_models.urlopen")
    def test_reject_invalid_download(self, fetch):
        for data in (b"xxxx", b"te"):
            fetch.return_value = BytesIO(data)
            with self.assertRaises(RuntimeError):
                get_models.prepare()
            self.assertFalse(self.path.exists())

    @patch("get_models.urlopen")
    def test_preserve_existing_file(self, fetch):
        self.path.write_bytes(b"mine")
        with self.assertRaises(RuntimeError):
            get_models.prepare()
        self.assertEqual(self.path.read_bytes(), b"mine")
        fetch.assert_not_called()

    @patch("get_models.urlopen", side_effect=OSError("offline"))
    def test_drive_mirror(self, fetch):
        mirror = Mock()
        mirror.download.side_effect = lambda **kw: Path(kw["output"]).write_bytes(b"test")
        with patch.dict("sys.modules", {"gdown": mirror}):
            get_models.prepare()
        self.assertEqual(self.path.read_bytes(), b"test")
        mirror.download.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
