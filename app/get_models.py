"""Retrieve only the public model copies. Validate before writing anything."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import json
import gdown

IDS = {"paddy":"1Jypfhkbq5i_729kqbfv3yXUX29PMudsD", "mango":"19bQt4C0o-6G3B7ZgxoMk4DBGHycE3j65"}
ROOT = Path(__file__).resolve().parent / "models"


def prepare():
    for crop, drive_id in IDS.items():
        path = ROOT / crop / "week4.pt"
        expected = json.loads(path.with_name("inference.json").read_text())["sha256"]
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Unexpected local weights at {path}. Back them up and remove before retrying.")
        else:
            with TemporaryDirectory(dir=path.parent) as temp:
                target = Path(temp)/"download.pt"
                gdown.download(id=drive_id, output=str(target), quiet=False)
                if not target.is_file() or sha256(target.read_bytes()).hexdigest() != expected:
                    raise RuntimeError("Unverified download. Use the links in README and check the file.")
                target.rename(path)
        print("Verified", crop, expected)


if __name__=="__main__":
    prepare()

