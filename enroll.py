"""Enroll local photos or collect a new set with the webcam."""

from __future__ import annotations

import argparse
import os
import tempfile
from uuid import uuid4

import cv2
import numpy as np

import config as cfg
from vision import Vision, backend_args, camera, images


def capture(name: str, index: int, count: int) -> None:
    if (
        not name
        or name.casefold() == "unknown"
        or not all(c.isalnum() or c in " _-" for c in name)
        or not name.strip()
    ):
        raise ValueError(
            "Use a person name containing letters, numbers, spaces, - or _."
        )
    folder = cfg.DATASET / name
    folder.mkdir(parents=True, exist_ok=True)
    saved = 0
    with camera(index, 640, 480) as cap:
        while saved < count:
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Camera stopped returning frames")
            preview = frame.copy()
            cv2.putText(
                preview,
                f"{saved}/{count}  SPACE capture | Q exit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Enrollment", preview)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")):
                break
            if key == 32:
                if not cv2.imwrite(str(folder / f"capture_{uuid4().hex}.jpg"), frame):
                    raise OSError("Could not save captured frame")
                saved += 1
    print(f"Saved {saved} photos to dataset/{name}. Run python enroll.py to rebuild.")


def enroll(engine: Vision) -> None:
    features, labels = [], []
    print(f"{'Person':<18} {'Used':>5} {'Skipped':>8}")
    for folder in sorted(cfg.DATASET.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.casefold() == "unknown":
            raise ValueError("The name unknown is reserved for impostors.")
        used = skipped = 0
        for path in images(folder):
            frame = cv2.imread(str(path))
            rows = engine.detect(frame) if frame is not None else []
            if len(rows) != 1:
                reason = "unreadable image" if frame is None else f"{len(rows)} faces"
                print(f"  WARNING skipped {folder.name}/{path.name}: {reason}")
                skipped += 1
                continue
            features.append(engine.feature(frame, rows[0]))
            labels.append(folder.name)
            used += 1
        print(f"{folder.name:<18} {used:>5} {skipped:>8}")
    if not features:
        raise ValueError(
            "No usable enrollment photos. Run generate_test_data.py or capture."
        )
    cfg.RECORDS.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cfg.RECORDS, delete=False) as tmp:
        staged = tmp.name
    try:
        with open(staged, "wb") as dst:
            np.savez_compressed(
                dst, samples=np.stack(features), labels=np.array(labels)
            )
        os.replace(staged, engine.path)
    finally:
        if os.path.exists(staged):
            os.unlink(staged)
    print(
        f"Saved {len(labels)} samples for {len(set(labels))} people to records/{engine.path.name}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    backend_args(p)
    p.add_argument("--capture", metavar="NAME")
    p.add_argument("--count", type=int, choices=range(10, 21), default=15)
    p.add_argument("--camera", type=int, default=cfg.CAMERA)
    args = p.parse_args()
    try:
        if args.capture is not None:
            capture(args.capture, args.camera, args.count)
        else:
            enroll(Vision(args.backend, args.detector))
    except (ValueError, OSError, cv2.error) as err:
        p.exit(1, f"Error: {err}\n")
    except KeyboardInterrupt:
        p.exit(130, "Stopped.\n")


if __name__ == "__main__":
    main()
