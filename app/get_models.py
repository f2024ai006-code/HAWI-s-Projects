"""Install verified GitHub release weights, with the original Drive mirrors as fallback."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "models"
RELEASE = "https://github.com/f2024ai006-code/HAWI-s-Projects/releases/download/v1.0"
IDS = {"paddy": "1Jypfhkbq5i_729kqbfv3yXUX29PMudsD", "mango": "19bQt4C0o-6G3B7ZgxoMk4DBGHycE3j65"}


def download(crop, target):
    url = f"{RELEASE}/HAWI_{crop}_v1.pt"
    try:
        with urlopen(url, timeout=60) as source, target.open("wb") as out:
            copyfileobj(source, out)
    except OSError as exc:
        import gdown
        print(f"Could not retrieve {crop} from GitHub ({exc}). Trying the Drive mirror.")
        gdown.download(id=IDS[crop], output=str(target), quiet=False)


def verified(path, info):
    return (path.is_file() and path.stat().st_size == info["bytes"]
            and sha256(path.read_bytes()).hexdigest() == info["sha256"])


def prepare():
    for crop in IDS:
        path = ROOT / crop / "week4.pt"
        info = json.loads(path.with_name("inference.json").read_text(encoding="utf-8"))
        if path.exists():
            if not verified(path, info):
                raise RuntimeError(f"Unexpected local weights at {path}. Back them up before retrying.")
        else:
            with TemporaryDirectory(dir=path.parent) as temp:
                target = Path(temp) / "download.pt"
                download(crop, target)
                if not verified(target, info):
                    raise RuntimeError(f"Unverified {crop} download. See README for manual installation.")
                target.rename(path)
        print("Verified", crop, info["sha256"])


if __name__ == "__main__":
    prepare()
