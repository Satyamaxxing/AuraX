
import cv2
import math
import numpy as np


class EnergyOrb:

    def __init__(self, smoothing=0.38, render_scale=0.25):
        self.smoothing = smoothing
        self.render_scale = render_scale
        self.hand_positions = {}

    @staticmethod
    def _landmark_point(landmark, width, height):
        return (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    def _smooth(self, key, point):
        previous = self.hand_positions.get(key, point)

        result = (
            int(previous[0] + self.smoothing * (point[0] - previous[0])),
            int(previous[1] + self.smoothing * (point[1] - previous[1]))
        )

        self.hand_positions[key] = result
        return result

    @staticmethod
    def _make_hand_mask(points, palm_width, width, height):

        mask = np.zeros((height, width), dtype=np.uint8)

        # Palm boundary.
        palm_ids = [0, 1, 5, 9, 13, 17]

        palm = np.array(
            [points[i] for i in palm_ids],
            dtype=np.int32
        )

        cv2.fillConvexPoly(
            mask,
            cv2.convexHull(palm),
            255,
            cv2.LINE_AA
        )

        # Individual finger chains.
        finger_chains = [
            (1, 2, 3, 4),
            (5, 6, 7, 8),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20)
        ]

        finger_radius = max(
            2,
            int(palm_width * 0.075)
        )

        for chain in finger_chains:

            for i in range(len(chain) - 1):
                cv2.line(
                    mask,
                    points[chain[i]],
                    points[chain[i + 1]],
                    255,
                    finger_radius * 2,
                    cv2.LINE_AA
                )

            cv2.circle(
                mask,
                points[chain[-1]],
                finger_radius,
                255,
                -1,
                cv2.LINE_AA
            )

        # Hand-only mask. No forearm extension.
        return mask

    @staticmethod
    def _blur(image, sigma):
        return cv2.GaussianBlur(
            image,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

    def render(self, frame, hands, elapsed_time, **kwargs):

        H, W = frame.shape[:2]

        # Low-resolution VFX buffer.
        scale = self.render_scale

        sw = max(1, int(W * scale))
        sh = max(1, int(H * scale))

        aura_mask = np.zeros(
            (sh, sw),
            dtype=np.uint8
        )

        hand_mask = np.zeros_like(aura_mask)

        hot_layer = np.zeros(
            (sh, sw, 3),
            dtype=np.uint8
        )

        active_hands = set()

        for hand_id, landmarks in enumerate(hands):

            if len(landmarks) < 21:
                continue

            active_hands.add(hand_id)

            points = [
                self._landmark_point(p, sw, sh)
                for p in landmarks
            ]

            # Smooth landmark movement.
            points = [
                self._smooth((hand_id, i), point)
                for i, point in enumerate(points)
            ]

            # Calculate palm width.
            palm_width = max(
                8.0,
                float(
                    np.linalg.norm(
                        np.array(points[5], dtype=np.float32)
                        - np.array(points[17], dtype=np.float32)
                    )
                )
            )

            # Hand-only silhouette.
            current_hand_mask = self._make_hand_mask(
                points,
                palm_width,
                sw,
                sh
            )

            hand_mask = cv2.max(
                hand_mask,
                current_hand_mask
            )

            # Expand mask to create surrounding plasma.
            cloud_radius = max(
                5,
                int(palm_width * 0.42)
            )

            kernel_size = cloud_radius * 2 + 1

            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size)
            )

            expanded = cv2.dilate(
                current_hand_mask,
                kernel
            )

            aura_mask = cv2.max(
                aura_mask,
                expanded
            )

            # Natural energy pulse.
            pulse = (
                0.92
                + 0.08 * math.sin(
                    elapsed_time * 4.5 + hand_id
                )
            )

            # Fingertip energy.
            for tip_id in (4, 8, 12, 16, 20):

                x, y = points[tip_id]

                radius = max(
                    3,
                    int(palm_width * 0.23 * pulse)
                )

                cv2.circle(
                    aura_mask,
                    (x, y),
                    radius,
                    255,
                    -1,
                    cv2.LINE_AA
                )

                # Smaller, controlled energy core.
                hot_radius = max(
                    1,
                    int(palm_width * 0.045 * pulse)
                )

                # Deep crimson outer energy.
                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius * 4,
                    (8, 5, 145),
                    -1,
                    cv2.LINE_AA
                )

                # Red inner energy.
                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius * 2,
                    (20, 12, 205),
                    -1,
                    cv2.LINE_AA
                )

                # Small white-hot centre.
                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius,
                    (185, 190, 255),
                    -1,
                    cv2.LINE_AA
                )

            # Palm energy centre.
            center = (
                int(np.mean([points[i][0] for i in (0, 5, 9, 13, 17)])),
                int(np.mean([points[i][1] for i in (0, 5, 9, 13, 17)]))
            )

            core_radius = max(
                2,
                int(palm_width * 0.09 * pulse)
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius * 4,
                (8, 4, 155),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius * 2,
                (20, 12, 210),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius,
                (195, 200, 255),
                -1,
                cv2.LINE_AA
            )

        # Remove stale tracking positions.
        self.hand_positions = {
            key: value
            for key, value in self.hand_positions.items()
            if key[0] in active_hands
        }

        if active_hands:

            # Multi-layer plasma bloom.
            wide_glow = self._blur(
                aura_mask,
                max(5, int(min(sw, sh) * 0.09))
            )

            medium_glow = self._blur(
                aura_mask,
                6
            )

            sharp_glow = self._blur(
                aura_mask,
                2
            )

            # BGR plasma: deep red dominant.
            plasma = np.zeros(
                (sh, sw, 3),
                dtype=np.uint8
            )

            plasma[:, :, 0] = np.clip(
                wide_glow.astype(np.float32) * 0.08,
                0,
                255
            ).astype(np.uint8)

            plasma[:, :, 1] = np.clip(
                medium_glow.astype(np.float32) * 0.12,
                0,
                255
            ).astype(np.uint8)

            plasma[:, :, 2] = np.clip(
                sharp_glow.astype(np.float32) * 0.65,
                0,
                255
            ).astype(np.uint8)

            # Softer red bloom around energy points.
            hot_bloom = self._blur(
                hot_layer,
                5
            )

            # Upscale effects.
            plasma = cv2.resize(
                plasma,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            hot_layer = cv2.resize(
                hot_layer,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            hot_bloom = cv2.resize(
                hot_bloom,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            full_hand_mask = cv2.resize(
                hand_mask,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            # Subtle crimson tint on the hand itself.
            red_tint = np.zeros_like(frame)
            red_tint[:] = (12, 5, 65)

            tint_alpha = (
                full_hand_mask.astype(np.float32) / 255.0
            ) * 0.16

            frame_float = frame.astype(np.float32)

            frame = (
                frame_float * (1.0 - tint_alpha[:, :, None])
                + red_tint.astype(np.float32) * tint_alpha[:, :, None]
            )

            frame = np.clip(
                frame,
                0,
                255
            ).astype(np.uint8)

            # Controlled plasma blending.
            frame = cv2.addWeighted(
                frame,
                1.0,
                plasma,
                0.48,
                0
            )

            frame = cv2.addWeighted(
                frame,
                1.0,
                hot_bloom,
                0.30,
                0
            )

            frame = cv2.addWeighted(
                frame,
                1.0,
                hot_layer,
                0.35,
                0
            )

        return frame
