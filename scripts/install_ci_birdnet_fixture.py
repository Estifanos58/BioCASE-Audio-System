"""Install verified BirdNET 2.4 files for synthetic dataset-pipeline CI tests only."""
import hashlib
import importlib.util
import tempfile
import zipfile
from pathlib import Path

import requests

URL = "https://tuc.cloud/index.php/s/886x39f5N3sdsAM/download/V2.4.zip"
FILES = {
    "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite": "55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c",
    "BirdNET_GLOBAL_6K_V2.4_Labels.txt": "7399780d6743a806d79857f3dea16d8be2ecbd44b745f7e378555bdb7742e685",
}


def main():
    spec = importlib.util.find_spec("birdnet_analyzer")
    if not spec or not spec.submodule_search_locations:
        raise RuntimeError("Install the birdnet extra first.")
    destination = Path(next(iter(spec.submodule_search_locations))) / "checkpoints" / "V2.4"
    if all((destination / name).is_file() and hashlib.sha256((destination / name).read_bytes()).hexdigest() == digest
           for name, digest in FILES.items()):
        return
    with tempfile.TemporaryFile() as archive:
        with requests.get(URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                archive.write(chunk)
        archive.seek(0)
        with zipfile.ZipFile(archive) as z:
            contents = {}
            for name, digest in FILES.items():
                matches = [item for item in z.infolist() if Path(item.filename).name == name and not item.is_dir()]
                if len(matches) != 1:
                    raise RuntimeError(f"Expected one {name} in BirdNET archive.")
                data = z.read(matches[0])
                if hashlib.sha256(data).hexdigest() != digest:
                    raise RuntimeError(f"BirdNET fixture checksum mismatch: {name}")
                contents[name] = data
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        (destination / name).write_bytes(data)


if __name__ == "__main__":
    main()
