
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

        mask = np.zeros(
            (height, width),
            dtype=np.uint8
        )

        # Palm region only.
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

        # Five individual finger chains.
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

        # Wrist landmark is included as the hand boundary.
        # Nothing is drawn below the wrist.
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

        # Low-resolution VFX working buffer.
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

            active_hands.add(hand_id)

            points = [
                self._landmark_point(p, sw, sh)
                for p in landmarks
            ]

            # Smooth landmark movement.
            points = [
                self._smooth(
                    (hand_id, i),
                    point
                )
                for i, point in enumerate(points)
            ]

            # Palm width.
            palm_width = max(
                8.0,
                float(
                    np.linalg.norm(
                        np.array(points[5], dtype=np.float32)
                        - np.array(points[17], dtype=np.float32)
                    )
                )
            )

            # ------------------------------------------------
            # 1. Hand-only silhouette
            # ------------------------------------------------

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

            # ------------------------------------------------
            # 2. Plasma cloud around hand
            # ------------------------------------------------

            cloud_radius = max(
                5,
                int(palm_width * 0.48)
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

            # Individual fingertip energy clouds.
            pulse = (
                0.90
                + 0.10 * math.sin(
                    elapsed_time * 5.5 + hand_id
                )
            )

            for tip_id in (4, 8, 12, 16, 20):

                x, y = points[tip_id]

                radius = max(
                    3,
                    int(palm_width * 0.30 * pulse)
                )

                cv2.circle(
                    aura_mask,
                    (x, y),
                    radius,
                    255,
                    -1,
                    cv2.LINE_AA
                )

                # Bright fingertip core.
                hot_radius = max(
                    2,
                    int(palm_width * 0.095 * pulse)
                )

                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius * 4,
                    (65, 35, 255),
                    -1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius * 2,
                    (160, 110, 255),
                    -1,
                    cv2.LINE_AA
                )

                cv2.circle(
                    hot_layer,
                    (x, y),
                    hot_radius,
                    (240, 230, 255),
                    -1,
                    cv2.LINE_AA
                )

            # ------------------------------------------------
            # 3. Bright palm energy core
            # ------------------------------------------------

            center = (
                int(
                    np.mean(
                        [points[i][0] for i in (0, 5, 9, 13, 17)]
                    )
                ),
                int(
                    np.mean(
                        [points[i][1] for i in (0, 5, 9, 13, 17)]
                    )
                )
            )

            core_radius = max(
                3,
                int(palm_width * 0.16 * pulse)
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius * 4,
                (60, 25, 255),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius * 2,
                (175, 115, 255),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                hot_layer,
                center,
                core_radius,
                (245, 235, 255),
                -1,
                cv2.LINE_AA
            )

        # Remove stale hand tracking positions.
        self.hand_positions = {
            key: value
            for key, value in self.hand_positions.items()
            if key[0] in active_hands
        }

        # ------------------------------------------------
        # 4. Multi-layer plasma bloom
        # ------------------------------------------------

        if active_hands:

            wide_glow = self._blur(
                aura_mask,
                max(5, int(min(sw, sh) * 0.10))
            )

            medium_glow = self._blur(
                aura_mask,
                7
            )

            sharp_glow = self._blur(
                aura_mask,
                2
            )

            # Red / pink / white plasma.
            plasma = np.zeros(
                (sh, sw, 3),
                dtype=np.uint8
            )

            plasma[:, :, 0] = np.clip(
                wide_glow.astype(np.float32) * 0.40,
                0, 255
            ).astype(np.uint8)

            plasma[:, :, 1] = np.clip(
                medium_glow.astype(np.float32) * 0.65,
                0, 255
            ).astype(np.uint8)

            plasma[:, :, 2] = np.clip(
                sharp_glow.astype(np.float32) * 1.25,
                0, 255
            ).astype(np.uint8)

            # Bright energy bloom.
            hot_bloom = self._blur(
                hot_layer,
                5
            )

            # ------------------------------------------------
            # 5. Upscale VFX layers
            # ------------------------------------------------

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

            # ------------------------------------------------
            # 6. Composite
            # ------------------------------------------------

            frame = cv2.addWeighted(
                frame,
                1.0,
                plasma,
                0.90,
                0
            )

            frame = cv2.addWeighted(
                frame,
                1.0,
                hot_bloom,
                0.85,
                0
            )

            frame = cv2.addWeighted(
                frame,
                1.0,
                hot_layer,
                0.75,
                0
            )

        # ------------------------------------------------
        # 7. Subtle screen-wide red atmosphere
        # ------------------------------------------------

        ambient = np.zeros_like(frame)
        ambient[:] = (8, 5, 30)

        frame = cv2.addWeighted(
            frame,
            0.97,
            ambient,
            0.03,
            0
        )

        return frame
