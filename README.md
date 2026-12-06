# Local face recognition with OpenCV

For bus camera setup, API requests, parent tracking and beep alerts, start with [BUS_SETUP.md](BUS_SETUP.md).
Identify any of five demo identities in a continuous camera preview. Each detected face gets a green match label or a red UNKNOWN label. The banner reports whether at least one visible face matches. The program makes no access-control decisions and sends no camera frames to a server.

## Quick start

Extract the ZIP, open a terminal in the directory containing this README, and use Python 3.9 or newer. Create a fresh environment so other OpenCV wheels do not overwrite the contrib modules.

```sh
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```sh
pip install -r requirements.txt
python generate_test_data.py
python enroll.py
python evaluate.py
python recognize.py
```

The ZIP already contains the JPGs, four sets of demo records and both verified ONNX models. After installation you can go straight to recognition or evaluation offline. Regeneration uses scikit-learn's local Olivetti cache and needs internet on a cache miss. Only the generator imports scikit-learn. A graphical desktop, camera permission and a working video device are required for live preview. On minimal Linux desktops, install system OpenGL and GUI runtime libraries if importing cv2 fails.

## Try it without a camera

```sh
python recognize.py --image test_images/Alice/orl_00_06.jpg --output matched.jpg
python recognize.py --image test_images/unknown/orl_05_06.jpg
python recognize.py --video recording.mp4 --headless --log matches.csv
```

Image mode prints one decision per face and exits. Video mode reads until end of stream. Omit `--headless` for a preview. Press **q** or **Esc** in the preview to stop. Ctrl+C in the terminal also exits.

## Enroll your own group

Use a separate copy of the project for your group. Empty the demo dataset, test_images and records folders in that copy. Put at least five diverse, single-person photos per identity under `dataset/Name/`. Names come from folder names. Reserve `unknown` for the impostor test set. To capture 15 photos from a webcam:

```sh
python enroll.py --capture Sumit --camera 0 --count 15
python enroll.py
python recognize.py --camera 0 --width 1280 --height 720
```

Press **Space** for each photo, changing expression, head angle and lighting. The counter accepts 10–20 photos per session. Exit early with q or Esc. Capture saves original frames, and enrollment filters them. Enrollment warns and skips unreadable pictures and those with zero or multiple detections to avoid assigning the wrong identity. Review the used/skipped table. Retake photos for anyone with few usable samples. Run enrollment again after adding or removing people. Rebuild each detector/backend pair you intend to use, and discard older records for other pairs.

## Detection and recognition

- YuNet finds bounding boxes and five facial landmarks. The landmarks align faces to a 112 × 112 crop. SFace encodes each crop into a unit vector. For each query, the program takes the highest cosine similarity across enrollment samples and tests it against the threshold.
- In auto mode, missing models download from OpenCV Zoo and are checked against pinned SHA-256 hashes. If YuNet is unavailable, the bundled Haar cascade supplies frontal-face boxes. Haar crops normalize center and scale, with no landmark-based rotation correction. If SFace is unavailable, LBPH compares grayscale face textures. Lower LBPH distance means a closer match.
- Each `records/<backend>_<detector>.npz` contains labels and either normalized embeddings or aligned grayscale LBPH training crops. Enrollment replaces one complete record file at a time. LBPH trains from its saved crops at startup. Explicit model selections report failure if the selected model cannot load.
- Detection runs on every frame. Boxes are associated between adjacent frames by overlap, with each detection assigned to at most one prior track. A strict majority of the last five recognition observations determines its label. A tied vote yields UNKNOWN. A missed detection drops the track. New tracks receive a decision on their first observation. Fast motion, occlusion and people crossing can change the association.

```sh
python enroll.py --backend lbph --detector haar
python evaluate.py --backend lbph --detector haar
python recognize.py --backend lbph --detector haar
python recognize.py --stride 2 --detect-width 480 --smooth 3
python recognize.py --log events.csv --save-unknown snapshots
```

Stride 2 recomputes recognition every second frame and immediately for new tracks. A smaller detection width can improve FPS while reducing sensitivity to small faces. Logging writes UTC-timestamped transitions into a match. Unknown snapshots save once on transition to UNKNOWN per track. A face that leaves and returns can generate a new event. Both options are off by default.

## Test data and attribution

The fictional names are aliases for subjects 0–4 of the **AT&T Laboratories Cambridge** face dataset. Subjects 5–7 are impostors. The generator uses scikit-learn's unshuffled split order, saves indices 0–5 of each known person for enrollment and 6–9 for testing, and exports all ten images of each impostor to test_images/unknown/. It enlarges the grayscale 64 × 64 source to 256 × 256, adds a 32-pixel border and encodes it as JPEG. The contact sheet shows the six enrollment photos for each alias. No scraped photos are used.

Credit: AT&T Laboratories Cambridge, adapted from the Olivetti faces MATLAB archive mirrored by Nelson Liu. DataCite lists the Figshare deposit under Creative Commons Attribution 4.0 International. The modifications are resizing, padding, JPEG conversion, aliases, partitioning, thumbnail layout and annotations on example outputs. [Dataset deposit](https://doi.org/10.6084/m9.figshare.3829989.v2) · [Deposit metadata](https://api.datacite.org/dois/10.6084/m9.figshare.3829989.v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [scikit-learn dataset description](https://scikit-learn.org/stable/datasets/real_world.html#olivetti-faces-dataset).

OpenCV Zoo model license texts are included in models/. [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) · [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).

## Verification and tuning

The full command output, confusion matrices and threshold sweeps are in verification.txt. The primary test used 20 known images and 30 images of three other people. Enrollment and test JPG hashes were disjoint. The primary threshold was set before the first evaluation. Fallback thresholds were selected using this demo sweep, so their scores are exploratory.

| Detector | Recognizer | Match rule | Accuracy | False accepts | False rejects |
|---|---|---|---:|---:|---:|
| YuNet | SFace | cosine ≥ 0.45 | 100% | 0% | 0% |
| YuNet | LBPH | distance ≤ 45 | 88% | 3.3% | 25% |
| Haar | SFace | cosine ≥ 0.70 | 94% | 0% | 10% |
| Haar | LBPH | distance ≤ 65 | 74% | 0% | 60% |

Accuracy includes all test images. An unreadable image or anything other than one detection gets its own error column and counts as incorrect even for impostors. FAR is accepted impostors divided by all impostor images. FRR is known images yielding UNKNOWN or a detection failure divided by all known images. A known person assigned another known name is a misidentification and lowers accuracy.

Use `--threshold` for a single run, or change the detector-specific defaults in config.py. Increase the SFace threshold or decrease the LBPH distance limit to reduce false accepts. On this split, YuNet/SFace at 0.35 accepted 5/30 impostors. At 0.60 it rejected 1/20 known images. For real users, select a threshold on a separate validation set taken with your camera, then assess it once on fresh people and sessions. The generator and both still-image decisions ran successfully, as did a headless 25-frame video with two faces and an empty interval. No physical webcam or interactive capture was available for verification.

## Consent, privacy and security

Only enroll people who explicitly consent. Store the photos, record files, logs and snapshots in a restricted location, use disk encryption, and delete them when no longer needed. LBPH records contain recognizable grayscale crops. Keep unknown snapshots disabled unless the people being captured have agreed.

This is a demonstration on a small, mostly frontal grayscale dataset. Lighting, camera quality, pose, glasses, motion blur and distance can change both detection and recognition. The system has no liveness detection. A printed photo or a face shown on a phone can produce a match. Never use it as the sole method for security-critical access control.
