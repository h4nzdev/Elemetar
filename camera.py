"""Single producer publishes only the latest completed camera observation."""
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event, Thread
from time import monotonic

MODEL = Path(__file__).resolve().parent / 'assets/models/hand_landmarker.task'


@dataclass(frozen=True)
class Observation:
    status: str
    stamp: float = 0.
    hands: tuple = ()
    labels: tuple = ()
    preview: object = None
    aspect: float = 4 / 3
    infer_ms: float = 0.


class Camera(Thread):
    def __init__(self, index, confidence):
        super().__init__(name='hand-camera', daemon=True)
        self.index = index
        self.confidence = confidence
        self.stop_event = Event()
        self.latest = Observation('Starting camera')

    def run(self):
        capture = None
        try:
            import cv2
            import mediapipe as mp
            import numpy as np
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=self.confidence,
                min_hand_presence_confidence=self.confidence,
                min_tracking_confidence=self.confidence)
            with vision.HandLandmarker.create_from_options(options) as detector:
                backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
                capture = cv2.VideoCapture(self.index, backend)
                if not capture.isOpened():
                    raise RuntimeError('Camera unavailable')
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                last_ms = -1
                while not self.stop_event.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError('Camera disconnected')
                    stamp = monotonic()
                    rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    last_ms = max(last_ms + 1, int(stamp * 1000))
                    start = monotonic()
                    result = detector.detect_for_video(image, last_ms)
                    done = monotonic()
                    elapsed = (done - start) * 1000
                    hands = tuple(np.array([(p.x, p.y) for p in hand]) for hand in result.hand_landmarks)
                    labels = tuple(h[0].category_name for h in result.handedness)
                    height, width = rgb.shape[:2]
                    self.latest = Observation('Tracking', done, hands, labels, rgb, width / height, elapsed)
                    self.stop_event.wait(max(0, 1/24 - (done - stamp)))
        except Exception as exc:
            print(f'Camera: {exc}', flush=True)
            self.latest = Observation('Camera unavailable - mouse controls')
        finally:
            if capture is not None:
                capture.release()

    def close(self):
        self.stop_event.set()
        self.join(timeout=3)
