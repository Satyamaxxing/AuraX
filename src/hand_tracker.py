
import cv2
import mediapipe as mp

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"


class HandTracker:

    def __init__(
        self,
        max_hands=2,
        detection_confidence=0.55,
        tracking_confidence=0.55
    ):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Hand model not found: {MODEL_PATH}"
            )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker.create_from_options(
                options
            )
        )

    def process(self, frame, timestamp_ms):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        results = self.detector.detect_for_video(
            image,
            timestamp_ms
        )

        return frame, results

    def close(self):

        if self.detector is not None:
            self.detector.close()
            self.detector = None
