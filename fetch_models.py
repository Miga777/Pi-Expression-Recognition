"""Fetch and verify the two OpenCV Zoo weights used by this project."""
import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

MODELS = (
    ("face_detection_yunet", "face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    ("facial_expression_recognition", "facial_expression_recognition_mobilefacenet_2022july.onnx",
     "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"),
)
DEFAULT_DIR = Path(__file__).resolve().parent / "models"


def verify(path, expected):
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or mismatched model: {path}")


def prepare(directory, check_only=False):
    for repo, name, digest in MODELS:
        path = directory / name
        if not path.exists() and not check_only:
            directory.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/opencv/{repo}/resolve/main/{name}"
            with urlopen(url, timeout=60) as response:
                data = response.read(8 * 1024 * 1024)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected download: {name}")
            with path.open("xb") as output:
                output.write(data)
        verify(path, digest)
        print("OK", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--check", action="store_true", help="Verify only, without network access")
    args = parser.parse_args()
    prepare(args.models, args.check)
