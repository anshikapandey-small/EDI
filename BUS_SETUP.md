# Bus boarding and leaving scans

Use two separately positioned, one-way camera views. The camera role supplies the direction. The software cannot tell whether a face seen at a shared doorway is entering, standing still, or walking out. Aim each camera at a narrow, supervised scan point. Use a fresh trip ID for every one-way bus run and exactly the same ID on both cameras. One boarding and one exit per person per trip are retained. Synchronize the camera clocks. For enrollment use a unique folder label per child, including a distinguishing ID for namesakes.

## Try it on Ubuntu

Extract the ZIP. Open three terminals in the extracted bus_project folder. Install the dependencies once using the README's virtual environment commands. Activate the environment in each terminal. To keep existing enrollment, copy your own dataset/ folder into this copy and rerun python enroll.py before starting cameras.

**Terminal 1** creates a camera code, creates a private viewer code for one family, then starts the demo server. Replace Alice with the child's exact enrollment name. Copy both codes when printed. Keep the camera code on the camera machines. Give only the matching parent code to that child's guardian.

~~~bash
python bus_server.py init
python bus_server.py parent Alice
python bus_server.py serve
~~~

**Terminal 2** starts the boarding camera. Enter the camera code when prompted. The shell hides it while typing.

~~~bash
read -rsp "Camera code: " BUS_CAMERA_TOKEN; echo
export BUS_CAMERA_TOKEN
python recognize.py --camera 0 --door boarding --trip bus7-2026-12-06-AM
~~~

**Terminal 3** starts the leaving camera.

~~~bash
read -rsp "Camera code: " BUS_CAMERA_TOKEN; echo
export BUS_CAMERA_TOKEN
python recognize.py --camera 1 --door leaving --trip bus7-2026-12-06-AM
~~~

Set camera indices to your actual devices. Open http://127.0.0.1:8765 on the server computer, enter the parent code and select View trips. The page refreshes every five seconds and displays dates/times in the viewer's local timezone. A missing timestamp displays “No scan recorded.” An exit may arrive first if the other camera is offline.

## Connecting your own server

Set BUS_API_URL in both camera terminals to your HTTPS ingestion endpoint before starting recognition. Its default is http://127.0.0.1:8765/events. Cameras POST JSON with Authorization: Bearer <camera code> and Content-Type: application/json. Return a 2xx status only after durable acceptance. Retries can repeat a submission. Use (trip_id, name, event) as the uniqueness key and retain the earliest observed time. Example body:

~~~json
{"trip_id":"bus7-2026-12-06-AM","name":"Alice","event":"boarding","observed_at":"2026-12-06T02:45:13+00:00"}
~~~

The leaving camera sends event "leaving" with its own observation timestamp. Only the event metadata is transmitted. GET /trips with a parent bearer code returns an array of {trip_id, name, boarding_at, leaving_at}. Each code is scoped to one enrollment label. An unobserved time is null. The included server and page are a local demo. For parents' phones, host an authenticated HTTPS service reachable by the cameras and families. Do not expose the development HTTP server directly.

## Confirmation and alerts

Three consecutive recognition observations on the same tracked face must agree before an event is recorded. Five consecutive UNKNOWN observations on one track trigger a visible manual-check alert and a beep. With no detected face there is no identity to verify and no beep. Use supervised manual checks for missed detections and uncertain scans. A restarted track can beep again. The system cannot verify physical passage, detect photo spoofing, or establish that a child is safe. Obtain guardian consent, provide a manual alternative, and protect and expire photos, records and event history.

Test sound on the camera computer with python -c "from bus_events import beep; import time; beep(); time.sleep(1)". Linux uses paplay or aplay (install pulseaudio-utils or alsa-utils if needed), macOS uses afplay, Windows uses winsound. Without a supported audio player Linux/macOS falls back to the terminal bell, which some terminals mute.

Camera events are committed to local SQLite before the background HTTP request. “RECORDED” means recorded locally. “API acknowledged” in the terminal confirms the server accepted it. Each door retries pending events while its process is running, including after a restart. Keep the bus_state directory private and persistent. Issuing a new code creates another credential. Demo data and credentials are in bus_state/server.sqlite. Use separate state for testing and production.

## Verification

Ran two headless, 24-frame video passes with a held-out Alice face and an impostor through the real recognition loop. The server received boarding and leaving timestamps. A repeat exit scan produced no second event. A boarding event captured with the server stopped reached the parent API after restart with its original time. A different parent received an empty history, and an invalid code received HTTP 403. The failed verification triggered one alert per pass. Physical cameras, speaker output, browser interaction and an internet deployment were not tested.
