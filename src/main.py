
import cv2
import time

from src.camera import Camera
from src.hand_tracker import HandTracker
from src.effects.energy_orb import EnergyOrb


def main():

    camera = Camera(
        camera_index=0,
        width=640,
        height=480,
        fps=30
    )

    tracker = None

    renderer = EnergyOrb(
        smoothing=0.38,
        render_scale=0.25
    )

    try:

        print("\n" + "=" * 45)
        print("          AuraX - Scarlet Witch VFX")
        print("=" * 45)

        # Enable tracking for BOTH hands.
        tracker = HandTracker(
            max_hands=2,
            detection_confidence=0.55,
            tracking_confidence=0.55
        )

        camera.start()

        print("[OK] Camera initialized")
        print("[OK] Two-hand tracking enabled")
        print("[OK] Plasma VFX initialized")
        print("[INFO] Press Q or ESC to exit")
        print("=" * 45)

        start_time = time.perf_counter()
        previous_time = start_time
        fps_smooth = 0.0

        while True:

            success, frame = camera.read()

            if not success or frame is None:
                print("[ERROR] Camera frame unavailable")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = time.monotonic_ns() // 1_000_000

            frame, results = tracker.process(
                frame,
                timestamp_ms
            )

            elapsed_time = time.perf_counter() - start_time

            hands = results.hand_landmarks or []

            # Render effects on every detected hand.
            frame = renderer.render(
                frame,
                hands,
                elapsed_time
            )

            # Actual FPS calculation.
            current_time = time.perf_counter()
            delta = max(current_time - previous_time, 0.0001)

            current_fps = 1.0 / delta

            if fps_smooth == 0:
                fps_smooth = current_fps
            else:
                fps_smooth = (
                    fps_smooth * 0.85
                    + current_fps * 0.15
                )

            previous_time = current_time

            # HUD.
            cv2.putText(
                frame,
                f"FPS: {int(fps_smooth)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (220, 170, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Hands: {len(hands)}/2",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (220, 170, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                "AuraX - Scarlet Witch VFX",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")

    except Exception as error:
        print(f"\n[ERROR] {error}")
        raise

    finally:

        if tracker is not None:
            tracker.close()

        camera.close()
        cv2.destroyAllWindows()

        print("[OK] AuraX closed successfully")


if __name__ == "__main__":
    main()
