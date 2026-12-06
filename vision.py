"""Detection, alignment and backend-specific record handling."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

import config as cfg


def model(key: str) -> str:
    remote, digest = cfg.MODEL_FILES[key]
    cfg.MODELS.mkdir(parents=True, exist_ok=True)
    path = cfg.MODELS / Path(remote).name
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return str(path)
    with tempfile.NamedTemporaryFile(dir=cfg.MODELS, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with (
            urlopen(f"{cfg.MODEL_ROOT}/{remote}", timeout=20) as src,
            staged.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
        if hashlib.sha256(staged.read_bytes()).hexdigest() != digest:
            raise OSError(f"{key} download failed SHA-256 check")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    return str(path)


def backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=("auto", "sface", "lbph"), default="auto")
    p.add_argument("--detector", choices=("auto", "yunet", "haar"), default="auto")


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def images(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )


@contextmanager
def camera(index: int, width: int, height: int) -> Iterator[cv2.VideoCapture]:
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise ValueError(
                f"Cannot open camera {index}. Check permissions or --camera."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        yield cap
    finally:
        cap.release()
        cv2.destroyAllWindows()


class Vision:
    def __init__(self, backend: str, detector: str) -> None:
        cv2.setNumThreads(2)
        self.yn = None
        self.sf = None
        if detector != "haar":
            try:
                self.yn = cv2.FaceDetectorYN.create(
                    model("yunet"), "", (320, 320), cfg.DETECTION_SCORE
                )
            except (OSError, cv2.error, AttributeError) as err:
                if detector == "yunet":
                    raise ValueError(f"YuNet unavailable: {err}") from err
                print(f"Warning: YuNet unavailable ({err}). Using Haar.")
        if self.yn is None:
            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
            self.haar = cv2.CascadeClassifier(str(xml))
            if self.haar.empty():
                raise ValueError("Bundled Haar cascade unavailable.")
        if backend != "lbph":
            try:
                self.sf = cv2.FaceRecognizerSF.create(model("sface"), "")
            except (OSError, cv2.error, AttributeError) as err:
                if backend == "sface":
                    raise ValueError(f"SFace unavailable: {err}") from err
                print(f"Warning: SFace unavailable ({err}). Using LBPH.")
        self.backend = "sface" if self.sf is not None else "lbph"
        self.detector = "yunet" if self.yn is not None else "haar"
        self.path = cfg.RECORDS / f"{self.backend}_{self.detector}.npz"
        print(f"Detector: {self.detector} | Recognizer: {self.backend}")

    def detect(
        self, frame: np.ndarray, width: int = cfg.DETECTION_WIDTH
    ) -> list[np.ndarray]:
        h, w = frame.shape[:2]
        ratio = min(1.0, width / w)
        small = cv2.resize(frame, (max(1, round(w * ratio)), max(1, round(h * ratio))))
        sx, sy = w / small.shape[1], h / small.shape[0]
        if self.yn is not None:
            self.yn.setInputSize((small.shape[1], small.shape[0]))
            _, rows = self.yn.detect(small)
            if rows is None:
                return []
            rows[:, :14:2] *= sx
            rows[:, 1:14:2] *= sy
            return list(rows)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        boxes = self.haar.detectMultiScale(gray, 1.05, 3, minSize=(24, 24))
        return [
            np.float32([x * sx, y * sy, bw * sx, bh * sy]) for x, y, bw, bh in boxes
        ]

    def feature(self, frame: np.ndarray, row: np.ndarray) -> np.ndarray:
        # Canonical five landmarks used by OpenCV SFace (112 px crop).
        if len(row) >= 14:
            target = np.float32(
                [
                    [38.2946, 51.6963],
                    [73.5318, 51.5014],
                    [56.0252, 71.7366],
                    [41.5493, 92.3655],
                    [70.7299, 92.2041],
                ]
            )
            if self.sf is not None:
                crop = self.sf.alignCrop(frame, row)
            else:
                mat, _ = cv2.estimateAffinePartial2D(
                    row[4:14].reshape(5, 2), target, method=cv2.LMEDS
                )
                if mat is None:
                    raise ValueError("Degenerate face landmarks")
                crop = cv2.warpAffine(frame, mat, (112, 112))
        else:
            # Haar returns only a rectangle. Normalize scale and center.
            x, y, w, h = row[:4]
            crop = cv2.getRectSubPix(
                frame,
                (max(1, round(w)), max(1, round(h))),
                (float(x + w / 2), float(y + h / 2)),
            )
            crop = cv2.resize(crop, (112, 112))
        if self.sf is None:
            return cv2.equalizeHist(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        vec = self.sf.feature(crop).flatten()
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def load(self) -> None:
        if not self.path.exists():
            raise ValueError(
                f"Missing {self.path.name}. Run python enroll.py "
                f"--backend {self.backend} --detector {self.detector}"
            )
        with np.load(self.path, allow_pickle=False) as data:
            self.samples = data["samples"]
            self.labels = data["labels"]
        self.names, ids = np.unique(self.labels, return_inverse=True)
        if self.sf is None:
            self.lbph = cv2.face.LBPHFaceRecognizer_create()
            self.lbph.train(list(self.samples), ids.astype(np.int32))

    def nearest(self, feat: np.ndarray) -> tuple[str, float]:
        if self.sf is None:
            idx, distance = self.lbph.predict(feat)
            return str(self.names[idx]), float(distance)
        scores = self.samples @ feat
        idx = int(np.argmax(scores))
        return str(self.labels[idx]), float(scores[idx])

    def accepts(self, score: float, threshold: float) -> bool:
        return score >= threshold if self.sf is not None else score <= threshold
