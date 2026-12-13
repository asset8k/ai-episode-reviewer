"""Install pinned CPU model weights explicitly. No network access at inference."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

STORE = Path(os.getenv("REVIEW_MODEL_DIR", ".models"))
REV = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
BASE = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{REV}/models"
YUNET = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
LANDMARKER = "face_landmarker.task"
SILERO = "silero_vad.onnx"
ANALYSIS = {
    LANDMARKER: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    SILERO: "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.1/src/silero_vad/data/silero_vad.onnx",
}
HASHES = {
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    SFACE: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    LANDMARKER: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    SILERO: "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
}


def verified(name: str) -> Path | None:
    file = STORE / Path(name).name
    if not file.is_file():
        return None
    with file.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != HASHES[name]:
            return None
    return file


def install():
    STORE.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        if verified(name):
            continue
        target = STORE / Path(name).name
        with NamedTemporaryFile(dir=STORE, delete=False) as file:
            tmp = Path(file.name)
        try:
            with (
                urlopen(ANALYSIS.get(name, f"{BASE}/{name}"), timeout=90) as response,
                tmp.open("wb") as dest,
            ):
                while chunk := response.read(1024 * 1024):
                    dest.write(chunk)
            with tmp.open("rb") as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
            tmp.replace(target)
            print(f"Verified {target}")
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    install()
