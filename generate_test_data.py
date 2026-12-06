"""Export a repeatable split of the AT&T Laboratories Cambridge dataset."""

from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

from config import DATASET, ROOT, TEST

NAMES = ("Alice", "Bob", "Charlie", "Diana", "Ethan")


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def main() -> None:
    faces = fetch_olivetti_faces(shuffle=False)
    sheet = np.full((5 * 132, 6 * 100), 248, np.uint8)
    for subject in range(8):
        known = subject < len(NAMES)
        name = NAMES[subject] if known else "unknown"
        images = faces.images[faces.target == subject]
        if known:
            cv2.putText(
                sheet,
                name,
                (6, subject * 132 + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                25,
                2,
                cv2.LINE_AA,
            )
        for index, raw in enumerate(images):
            enrollment = known and index < 6
            folder = DATASET if enrollment else TEST
            image = cv2.resize(
                np.rint(raw * 255).astype(np.uint8),
                (256, 256),
                interpolation=cv2.INTER_CUBIC,
            )
            # Margin gives the detector context around already close-cropped heads.
            image = cv2.copyMakeBorder(
                image, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=30
            )
            save(folder / name / f"orl_{subject:02}_{index:02}.jpg", image)
            if enrollment:
                y, x = subject * 132 + 30, index * 100
                sheet[y : y + 96, x : x + 96] = cv2.resize(image, (96, 96))
    save(ROOT / "test_people_overview.png", sheet)
    print("Wrote 30 enrollment images, 20 known test images and 30 impostor images.")
    print("Saved test_people_overview.png (5 rows, 6 enrollment images per row).")


if __name__ == "__main__":
    main()
