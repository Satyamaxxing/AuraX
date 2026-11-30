
import cv2


class Camera:

    def __init__(self, camera_index=0, width=640, height=480, fps=30):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.capture = None

    def start(self):

        self.capture = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not self.capture.isOpened():
            raise RuntimeError(
                f"Could not open camera {self.camera_index}"
            )

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture.set(cv2.CAP_PROP_FPS, self.fps)
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return True

    def read(self):

        if self.capture is None:
            return False, None

        return self.capture.read()

    def close(self):

        if self.capture is not None:
            self.capture.release()
            self.capture = None
