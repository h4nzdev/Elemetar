"""Single producer publishes only the latest completed camera observation."""
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic, perf_counter, sleep

MODEL = Path(__file__).resolve().parent / 'assets/models/hand_landmarker.task'

# Preferred (running mode, delegate) pairs. Each is probed at start-up and the fastest one that
# actually returns landmarks is kept, so the tracker is not locked to a single mode/delegate.
CANDIDATES = (('LIVE_STREAM', 'CPU'), ('VIDEO', 'CPU'), ('LIVE_STREAM', 'GPU'), ('VIDEO', 'GPU'))
PROBE_FRAMES = 6
PROBE_TIMEOUT = .40
FRAME_PERIOD = 1 / 24


@dataclass(frozen=True)
class Observation:
    status: str
    stamp: float = 0.
    hands: tuple = ()
    labels: tuple = ()
    preview: object = None
    aspect: float = 4 / 3
    infer_ms: float = 0.
    engine: str = ''


class Tracker:
    """A hand landmarker bound to one (running mode, delegate) pair."""

    def __init__(self, mp, vision, model_buffer, confidence, mode, delegate):
        self.mode = mode
        self.delegate = delegate
        self.label = f'{mode.replace("_", " ").title()} / {delegate}'
        self.lock = Lock()
        self.results = {}
        kwargs = {'result_callback': self._on_result} if mode == 'LIVE_STREAM' else {}
        options = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=model_buffer,
                delegate=getattr(mp.tasks.BaseOptions.Delegate, delegate)),
            running_mode=getattr(vision.RunningMode, mode),
            num_hands=2,
            min_hand_detection_confidence=confidence,
            min_hand_presence_confidence=confidence,
            min_tracking_confidence=confidence,
            **kwargs)
        self.detector = vision.HandLandmarker.create_from_options(options)

    def _on_result(self, result, output_image, timestamp_ms):
        with self.lock:
            self.results[timestamp_ms] = result
            while len(self.results) > 8:
                self.results.pop(min(self.results), None)

    def detect(self, image, timestamp_ms, timeout):
        """Feed one frame. Returns (result, latency_seconds); result is None if none came back."""
        start = perf_counter()
        if self.mode == 'VIDEO':
            return self.detector.detect_for_video(image, timestamp_ms), perf_counter() - start
        self.detector.detect_async(image, timestamp_ms)
        deadline = start + timeout
        while perf_counter() < deadline:
            with self.lock:
                result = self.results.pop(timestamp_ms, None)
            if result is not None:
                return result, perf_counter() - start
            sleep(.001)
        with self.lock:
            # A live stream drops frames under load; publish whatever finished last so the exhibit
            # keeps updating instead of freezing on stale input.
            if self.results:
                return self.results.pop(max(self.results)), perf_counter() - start
        return None, perf_counter() - start

    def close(self):
        self.detector.close()


class Camera(Thread):
    def __init__(self, index, confidence):
        super().__init__(name='hand-camera', daemon=True)
        self.index = index
        self.confidence = confidence
        self.engine = ''
        self.stop_event = Event()
        self.latest = Observation('Starting camera')

    def _probe(self, cv2, mp, tracker, state):
        """Feed a few live frames to one candidate and return its mean answer latency, or None."""
        total, replies = 0., 0
        for _ in range(PROBE_FRAMES):
            if self.stop_event.is_set():
                return None
            ok, frame = state['capture'].read()
            if not ok:
                raise RuntimeError('Camera disconnected')
            state['last_ms'] = max(state['last_ms'] + 1, int(monotonic() * 1000))
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result, elapsed = tracker.detect(image, state['last_ms'], PROBE_TIMEOUT)
            if result is not None:
                total += elapsed
                replies += 1
        return total / replies if replies else None

    def run(self):
        capture = None
        try:
            import cv2
            import mediapipe as mp
            import numpy as np
            vision = mp.tasks.vision
            model = MODEL.read_bytes()
            backend = cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY
            capture = cv2.VideoCapture(self.index, backend)
            if not capture.isOpened():
                raise RuntimeError('Camera unavailable')
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            # Negotiate the tracker instead of hard-coding one running mode and delegate: probe
            # every candidate on live frames and keep whichever answered fastest.
            self.latest = Observation('Calibrating hand tracker')
            state = {'capture': capture, 'last_ms': -1}
            latencies = {}
            for mode, delegate in CANDIDATES:
                tracker = None
                try:
                    tracker = Tracker(mp, vision, model, self.confidence, mode, delegate)
                    latency = self._probe(cv2, mp, tracker, state)
                    if latency is not None:
                        latencies[(mode, delegate)] = latency
                except Exception as exc:
                    print(f'Tracker {mode}/{delegate} unavailable ({exc}).', flush=True)
                finally:
                    if tracker is not None:
                        try:
                            tracker.close()
                        except Exception:
                            pass
            if self.stop_event.is_set():
                return

            tracker = None
            chosen = None
            for candidate in sorted(latencies, key=latencies.get):
                try:
                    tracker = Tracker(mp, vision, model, self.confidence, *candidate)
                    chosen = candidate
                    self.engine = tracker.label
                    break
                except Exception as exc:
                    print(f'Tracker {candidate[0]}/{candidate[1]} failed to restart ({exc}).', flush=True)
            if tracker is None:
                raise RuntimeError('Hand tracker unavailable')
            print(f'Hand tracker: {self.engine} ({latencies[chosen] * 1000:.0f} ms)', flush=True)

            last_ms = state['last_ms']
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError('Camera disconnected')
                stamp = monotonic()
                rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                last_ms = max(last_ms + 1, int(stamp * 1000))
                result, latency = tracker.detect(image, last_ms, PROBE_TIMEOUT)
                done = monotonic()
                if result is not None:
                    hands = tuple(np.array([(p.x, p.y) for p in hand]) for hand in result.hand_landmarks)
                    labels = tuple(h[0].category_name for h in result.handedness)
                    height, width = rgb.shape[:2]
                    self.latest = Observation('Tracking', done, hands, labels, rgb, width / height,
                                              latency * 1000, self.engine)
                self.stop_event.wait(max(0, FRAME_PERIOD - (monotonic() - stamp)))
        except Exception as exc:
            print(f'Camera: {exc}', flush=True)
            self.latest = Observation('Camera unavailable - mouse controls')
        finally:
            if capture is not None:
                capture.release()

    def close(self):
        self.stop_event.set()
        self.join(timeout=3)
