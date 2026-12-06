"""Measure end-to-end open-set identification on single-person pictures."""

from __future__ import annotations

import argparse
from collections import Counter

import cv2
import numpy as np

import config as cfg
from vision import Vision, backend_args, images

Row = tuple[str, str, float]


def metrics(rows: list[Row], engine: Vision, threshold: float) -> tuple:
    matrix = Counter()
    for truth, best, score in rows:
        prediction = (
            best
            if best == "NO_SINGLE_FACE" or engine.accepts(score, threshold)
            else "unknown"
        )
        matrix[truth, prediction] += 1
    known = sum(t != "unknown" for t, _, _ in rows)
    impostors = len(rows) - known
    correct = sum(n for (t, p), n in matrix.items() if t == p)
    fa = sum(
        n
        for (t, p), n in matrix.items()
        if t == "unknown" and p not in {"unknown", "NO_SINGLE_FACE"}
    )
    fr = sum(
        n
        for (t, p), n in matrix.items()
        if t != "unknown" and p in {"unknown", "NO_SINGLE_FACE"}
    )
    return matrix, correct / len(rows), fa / impostors, fr / known


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    backend_args(p)
    p.add_argument("--threshold", type=float)
    args = p.parse_args()
    try:
        engine = Vision(args.backend, args.detector)
        engine.load()
        rows = []
        for folder in sorted(cfg.TEST.iterdir()):
            if not folder.is_dir():
                continue
            truth = folder.name
            if truth != "unknown" and truth not in engine.names:
                raise ValueError(f"No enrollment for test folder {truth!r}.")
            for path in images(folder):
                frame = cv2.imread(str(path))
                faces = [] if frame is None else engine.detect(frame)
                if len(faces) == 1:
                    best, score = engine.nearest(engine.feature(frame, faces[0]))
                else:
                    best, score = "NO_SINGLE_FACE", float("nan")
                    print(
                        f"Warning: {truth}/{path.name}: unreadable or {len(faces)} faces"
                    )
                rows.append((truth, best, score))
        if {r[0] == "unknown" for r in rows} != {True, False}:
            raise ValueError("Need both enrolled and impostor test images.")
        chosen = (
            cfg.THRESHOLDS[engine.backend, engine.detector]
            if args.threshold is None
            else args.threshold
        )
        matrix, acc, far, frr = metrics(rows, engine, chosen)
        print(
            f"Threshold {chosen:g} | N={len(rows)} | accuracy {acc:.1%} | FAR {far:.1%} | FRR {frr:.1%}"
        )
        columns = [*engine.names, "unknown", "NO_SINGLE_FACE"]
        print("Rows = actual, columns = predicted")
        print("actual".ljust(12), *(f"{c:>8}" for c in columns))
        for truth in columns[:-1]:
            print(f"{truth:<12}", *(f"{matrix[truth, c]:>8}" for c in columns))
        sweep = (
            np.arange(0.25, 0.801, 0.05)
            if engine.sf is not None
            else np.arange(30, 111, 5)
        )
        print("Threshold  Accuracy     FAR     FRR")
        candidates = []
        for threshold in sorted({chosen, *np.round(sweep, 3)}):
            _, acc, far, frr = metrics(rows, engine, threshold)
            print(f"{threshold:9.3f} {acc:9.1%} {far:7.1%} {frr:7.1%}")
            candidates.append((-acc, far, abs(threshold - chosen), threshold))
        print(
            f"Exploratory threshold: {min(candidates)[-1]:g} "
            "(highest accuracy, then lowest FAR, then closest to configured threshold)."
        )
    except (ValueError, OSError, cv2.error) as err:
        p.exit(1, f"Error: {err}\n")


if __name__ == "__main__":
    main()
