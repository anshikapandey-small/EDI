"""Recognize all faces in a camera feed, video file or still image."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from bus_events import EventQueue, beep

import config as cfg
from vision import Vision, backend_args, camera, positive

UNKNOWN = "UNKNOWN"


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    low = np.maximum(a[:2], b[:2])
    high = np.minimum(a[:2] + a[2:4], b[:2] + b[2:4])
    area = np.prod(np.maximum(0, high - low))
    return float(area / max(1, a[2] * a[3] + b[2] * b[3] - area))


@dataclass
class Track:
    box: np.ndarray
    votes: deque
    last_event: str | None = None

    candidate: str | None = None
    streak: int = 0

    def observe_bus(self, name: str, bus: EventQueue) -> bool:
        self.streak = self.streak + 1 if self.candidate == name else 1
        self.candidate = name
        if self.streak == 3 and name != UNKNOWN:
            bus.record(name)
        if self.streak == 5 and name == UNKNOWN:
            beep()
        return self.streak >= 5 and name == UNKNOWN

    def decision(self) -> tuple[str, float]:
        name, count = Counter(n for n, _ in self.votes).most_common(1)[0]
        if count * 2 <= len(self.votes) or name == UNKNOWN:
            return UNKNOWN, 0.0
        score = next(s for n, s in reversed(self.votes) if n == name)
        return name, score


def associate(rows: list[np.ndarray], previous: list[Track]) -> dict[int, int]:
    pairs = sorted(
        (
            (overlap(row, track.box), i, j)
            for i, row in enumerate(rows)
            for j, track in enumerate(previous)
        ),
        reverse=True,
    )
    matched, used = {}, set()
    for iou, i, j in pairs:
        if iou < 0.35:
            break
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def run(args: argparse.Namespace) -> None:
    engine = Vision(args.backend, args.detector)
    engine.load()
    threshold = (
        cfg.THRESHOLDS[engine.backend, engine.detector]
        if args.threshold is None
        else args.threshold
    )
    previous: list[Track] = []
    count = 0
    fps = 0.0
    with ExitStack() as stack:
        cap = None
        still = None
        if args.image:
            still = cv2.imread(str(args.image))
            if still is None:
                raise ValueError(f"Cannot read {args.image}")
        elif args.video:
            cap = cv2.VideoCapture(str(args.video))
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f"Cannot open {args.video}")
        else:
            cap = stack.enter_context(camera(args.camera, args.width, args.height))
        show = not (args.headless or args.image)
        if show:
            stack.callback(cv2.destroyAllWindows)
        logger = None
        if args.log:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(
                args.log.open("a", newline="", encoding="utf-8")
            )
            logger = csv.writer(stream)
            if stream.tell() == 0:
                logger.writerow(["utc_time", "name", "score", "backend"])
        if args.save_unknown:
            args.save_unknown.mkdir(parents=True, exist_ok=True)
        bus = EventQueue(args.door, args.trip) if args.door else None
        if bus:
            stack.callback(bus.close)
        last = time.perf_counter()
        while True:
            if cap is None:
                frame = still
            else:
                ok, frame = cap.read()
                if not ok:
                    if args.video and count:
                        break
                    raise ValueError(
                        "Input returned no frame. Check the camera or video."
                    )
            canvas = frame.copy()
            rows = engine.detect(frame, args.detect_width)
            matches = associate(rows, previous)
            current = []
            found = False
            alert = False
            for i, row in enumerate(rows):
                fresh = i not in matches
                track = (
                    Track(row, deque(maxlen=args.smooth))
                    if fresh
                    else previous[matches[i]]
                )
                track.box = row
                if fresh or count % args.stride == 0:
                    name, score = engine.nearest(engine.feature(frame, row))
                    track.votes.append(
                        (name if engine.accepts(score, threshold) else UNKNOWN, score)
                    )
                    if bus:
                        track.observe_bus(track.votes[-1][0], bus)
                alert |= bus is not None and track.candidate == UNKNOWN and track.streak >= 5
                name, score = track.decision()
                known = name != UNKNOWN
                if bus:
                    known = known and track.candidate == name and track.streak >= 3
                found |= known
                x, y, w, h = map(int, row[:4])
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
                label = f"MATCH: {name} ({score:.3f})" if known else UNKNOWN
                if bus and not known:
                    label = "VERIFY MANUALLY" if track.candidate == UNKNOWN and track.streak >= 5 else "VERIFYING"
                color = (50, 210, 50) if known else (0, 0, 255)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    canvas,
                    label,
                    (x1, max(54, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                if args.image:
                    print(label)
                if track.last_event != name:
                    if known and logger is not None:
                        logger.writerow(
                            [
                                datetime.now(timezone.utc).isoformat(),
                                name,
                                f"{score:.4f}",
                                engine.backend,
                            ]
                        )
                        stream.flush()
                    if not known and args.save_unknown and x2 > x1 and y2 > y1:
                        path = args.save_unknown / f"unknown_{uuid4().hex}.jpg"
                        if not cv2.imwrite(str(path), frame[y1:y2, x1:x2]):
                            raise OSError(f"Could not save {path}")
                    track.last_event = name
                current.append(track)
            previous = current
            now = time.perf_counter()
            instant = 1 / max(now - last, 1e-6)
            fps = 0.9 * fps + 0.1 * instant if count else instant
            last = now
            count += 1
            status = "ACCESS: MATCH FOUND" if found else "NO MATCH IN RECORDS"
            cv2.rectangle(canvas, (0, 0), (frame.shape[1], 30), (30, 30, 30), -1)
            if bus:
                status = f"{args.door.upper()} RECORDED" if found else "WAITING FOR VERIFIED SCAN"
            if alert:
                status = "VERIFY MANUALLY"
            banner = f"{status} | {fps:.1f} FPS"
            scale = min(0.65, max(0.2, (frame.shape[1] - 15) / 350))
            cv2.putText(
                canvas,
                banner,
                (6, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            if show:
                window_name = "Face recognition"
                cv2.imshow(window_name, canvas)

                # Let OpenCV process mouse clicks and key presses.
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

                # Exit the camera loop if the user clicked ×.
                try:
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    # Some backends remove the window before we can check it.
                    break
        if args.video:
            print(f"Processed {count} video frames.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    backend_args(p)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--camera", type=int, default=cfg.CAMERA)
    group.add_argument("--image", type=Path)
    group.add_argument("--video", type=Path)
    p.add_argument("--output", type=Path, help="write an annotated still image")
    p.add_argument("--headless", action="store_true", help="disable preview windows")
    p.add_argument("--width", type=positive, default=640)
    p.add_argument("--height", type=positive, default=480)
    p.add_argument("--detect-width", type=positive, default=cfg.DETECTION_WIDTH)
    p.add_argument(
        "--stride", type=positive, default=1, help="recognize every N frames"
    )
    p.add_argument("--smooth", type=positive, default=5)
    p.add_argument("--threshold", type=float)
    p.add_argument("--log", nargs="?", const=cfg.ROOT / "events.csv", type=Path)
    p.add_argument(
        "--save-unknown", nargs="?", const=cfg.ROOT / "unknown_snapshots", type=Path
    )
    p.add_argument("--door", choices=("boarding", "leaving"))
    p.add_argument("--trip", help="Unique bus run ID shared by both cameras")
    args = p.parse_args()
    if bool(args.door) != bool(args.trip):
        p.error("--door and --trip must be used together")
    if args.door and (args.image or len(args.trip) > 160 or not args.trip.strip()):
        p.error("Bus mode requires a camera or video and a nonblank trip ID up to 160 characters")
    if args.output and not args.image:
        p.error("--output requires --image")
    try:
        run(args)
    except (ValueError, OSError, cv2.error) as err:
        p.exit(1, f"Error: {err}\n")
    except KeyboardInterrupt:
        p.exit(130, "Stopped.\n")


if __name__ == "__main__":
    main()
