
import cv2
import math
import random
import numpy as np


class EnergyOrb:

    def __init__(self, smoothing=0.38, render_scale=0.25):

        self.smoothing = smoothing
        self.render_scale = render_scale

        self.hand_positions = {}
        self.previous_points = {}

        self.particles = []
        self.frame_count = 0

        self.rng = random.Random()

    # --------------------------------------------------
    # LANDMARK PROCESSING
    # --------------------------------------------------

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

        # Palm.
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

        # Finger chains.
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

        return mask

    # --------------------------------------------------
    # PARTICLE SYSTEM
    # --------------------------------------------------

    def _emit_particle(self, x, y, palm_width, intensity=1.0):

        angle = self.rng.uniform(0, math.tau)

        speed = self.rng.uniform(
            0.5,
            2.8
        ) * intensity

        self.particles.append({

            "x": float(x),
            "y": float(y),

            "vx": math.cos(angle) * speed,
            "vy": math.sin(angle) * speed,

            "life": self.rng.uniform(0.35, 1.0),
            "max_life": 1.0,

            "size": max(
                1,
                int(palm_width * self.rng.uniform(0.025, 0.065))
            ),

            "brightness": self.rng.uniform(0.65, 1.0)

        })

    def _update_particles(self, particle_layer, elapsed_time):

        alive = []

        for particle in self.particles:

            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]

            particle["vx"] *= 0.96
            particle["vy"] *= 0.96

            particle["life"] -= 0.035

            if particle["life"] <= 0:
                continue

            x = int(particle["x"])
            y = int(particle["y"])

            brightness = (
                particle["life"]
                * particle["brightness"]
            )

            if not (
                0 <= x < particle_layer.shape[1]
                and 0 <= y < particle_layer.shape[0]
            ):
                continue

            size = particle["size"]

            # Short glowing spark streak.
            tail_x = int(x - particle["vx"] * 3)
            tail_y = int(y - particle["vy"] * 3)

            red = int(190 * brightness)
            white = int(255 * brightness)

            cv2.line(
                particle_layer,
                (tail_x, tail_y),
                (x, y),
                (red // 5, red // 12, white),
                max(1, size),
                cv2.LINE_AA
            )

            # Tiny white-hot spark centre.
            cv2.circle(
                particle_layer,
                (x, y),
                max(1, size // 2),
                (190, 205, 255),
                -1,
                cv2.LINE_AA
            )

            alive.append(particle)

        self.particles = alive

    # --------------------------------------------------
    # ELECTRICAL ARC GENERATION
    # --------------------------------------------------

    def _draw_lightning(
        self,
        layer,
        start,
        end,
        palm_width,
        brightness=1.0
    ):

        sx, sy = start
        ex, ey = end

        dx = ex - sx
        dy = ey - sy

        distance = math.hypot(dx, dy)

        if distance < 3:
            return

        segments = max(
            4,
            int(distance / max(3, palm_width * 0.12))
        )

        points = [(sx, sy)]

        perpendicular_x = -dy / distance
        perpendicular_y = dx / distance

        for i in range(1, segments):

            t = i / segments

            offset = self.rng.uniform(
                -palm_width * 0.10,
                palm_width * 0.10
            )

            x = sx + dx * t + perpendicular_x * offset
            y = sy + dy * t + perpendicular_y * offset

            points.append(
                (int(x), int(y))
            )

        points.append((ex, ey))

        polyline = np.array(
            points,
            dtype=np.int32
        )

        red_strength = int(130 * brightness)
        white_strength = int(240 * brightness)

        # Outer crimson arc.
        cv2.polylines(
            layer,
            [polyline],
            False,
            (12, 5, red_strength),
            4,
            cv2.LINE_AA
        )

        # Bright inner electrical filament.
        cv2.polylines(
            layer,
            [polyline],
            False,
            (100, 65, white_strength),
            1,
            cv2.LINE_AA
        )

    # --------------------------------------------------
    # PROCEDURAL PLASMA
    # --------------------------------------------------

    def _make_plasma(self, aura_mask, elapsed_time):

        height, width = aura_mask.shape

        # Animated low-resolution noise.
        noise = np.random.randint(
            0,
            256,
            size=(height, width),
            dtype=np.uint8
        )

        noise = cv2.GaussianBlur(
            noise,
            (0, 0),
            2.5
        )

        # Create irregular energy density.
        noise_float = noise.astype(np.float32) / 255.0

        variation = (
            0.55
            + 0.45 * noise_float
        )

        mask_float = aura_mask.astype(np.float32) / 255.0

        plasma_intensity = (
            mask_float * variation
        )

        plasma_intensity = np.clip(
            plasma_intensity * 255,
            0,
            255
        ).astype(np.uint8)

        # Soft, medium and sharp energy structures.
        wide = cv2.GaussianBlur(
            plasma_intensity,
            (0, 0),
            9
        )

        medium = cv2.GaussianBlur(
            plasma_intensity,
            (0, 0),
            4
        )

        sharp = cv2.GaussianBlur(
            plasma_intensity,
            (0, 0),
            1.5
        )

        plasma = np.zeros(
            (height, width, 3),
            dtype=np.uint8
        )

        # BGR: crimson red dominant.
        plasma[:, :, 0] = np.clip(
            wide.astype(np.float32) * 0.12,
            0,
            255
        ).astype(np.uint8)

        plasma[:, :, 1] = np.clip(
            medium.astype(np.float32) * 0.16,
            0,
            255
        ).astype(np.uint8)

        plasma[:, :, 2] = np.clip(
            sharp.astype(np.float32) * 0.85,
            0,
            255
        ).astype(np.uint8)

        return plasma

    # --------------------------------------------------
    # MAIN RENDERER
    # --------------------------------------------------

    def render(self, frame, hands, elapsed_time, **kwargs):

        H, W = frame.shape[:2]

        scale = self.render_scale

        sw = max(1, int(W * scale))
        sh = max(1, int(H * scale))

        self.frame_count += 1

        aura_mask = np.zeros(
            (sh, sw),
            dtype=np.uint8
        )

        hand_mask = np.zeros_like(aura_mask)

        particle_layer = np.zeros(
            (sh, sw, 3),
            dtype=np.uint8
        )

        lightning_layer = np.zeros_like(particle_layer)

        active_hands = set()

        # --------------------------------------------------
        # PROCESS EACH HAND
        # --------------------------------------------------

        for hand_id, landmarks in enumerate(hands):

            if len(landmarks) < 21:
                continue

            active_hands.add(hand_id)

            points = [
                self._landmark_point(p, sw, sh)
                for p in landmarks
            ]

            points = [
                self._smooth((hand_id, i), point)
                for i, point in enumerate(points)
            ]

            palm_width = max(
                8.0,
                float(
                    np.linalg.norm(
                        np.array(points[5], dtype=np.float32)
                        - np.array(points[17], dtype=np.float32)
                    )
                )
            )

            current_mask = self._make_hand_mask(
                points,
                palm_width,
                sw,
                sh
            )

            hand_mask = cv2.max(
                hand_mask,
                current_mask
            )

            # Expand around hand for plasma.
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
                current_mask,
                kernel
            )

            aura_mask = cv2.max(
                aura_mask,
                expanded
            )

            # Fingertips.
            tip_ids = (4, 8, 12, 16, 20)

            # Energy trails from hand movement.
            for tip_id in tip_ids:

                current_tip = points[tip_id]

                previous_tip = self.previous_points.get(
                    (hand_id, tip_id),
                    current_tip
                )

                movement = math.hypot(
                    current_tip[0] - previous_tip[0],
                    current_tip[1] - previous_tip[1]
                )

                if movement > 2:

                    cv2.line(
                        lightning_layer,
                        previous_tip,
                        current_tip,
                        (20, 8, 170),
                        max(1, int(palm_width * 0.055)),
                        cv2.LINE_AA
                    )

                    # More movement creates more sparks.
                    if movement > 5:
                        self._emit_particle(
                            current_tip[0],
                            current_tip[1],
                            palm_width,
                            intensity=min(2.0, movement / 8)
                        )

                self.previous_points[
                    (hand_id, tip_id)
                ] = current_tip

                # Continuous spark emission.
                if self.frame_count % 2 == 0:

                    self._emit_particle(
                        current_tip[0],
                        current_tip[1],
                        palm_width,
                        intensity=0.85
                    )

            # Palm centre.
            palm_center = (
                int(np.mean([points[i][0] for i in (0, 5, 9, 13, 17)])),
                int(np.mean([points[i][1] for i in (0, 5, 9, 13, 17)]))
            )

            # Energy flowing across the palm.
            if self.frame_count % 3 == 0:

                self._emit_particle(
                    palm_center[0],
                    palm_center[1],
                    palm_width,
                    intensity=1.1
                )

            # Random crackling arcs between fingertips
            # and palm. Regenerated periodically.
            if self.frame_count % 3 == 0:

                for tip_id in tip_ids:

                    if self.rng.random() < 0.75:

                        self._draw_lightning(
                            lightning_layer,
                            points[tip_id],
                            palm_center,
                            palm_width,
                            brightness=self.rng.uniform(0.55, 1.0)
                        )

            # Irregular arcs around the finger structure.
            if self.frame_count % 5 == 0:

                for chain in (
                    (5, 6, 7, 8),
                    (9, 10, 11, 12),
                    (13, 14, 15, 16)
                ):

                    if self.rng.random() < 0.55:

                        self._draw_lightning(
                            lightning_layer,
                            points[chain[1]],
                            points[chain[3]],
                            palm_width,
                            brightness=0.55
                        )

        # --------------------------------------------------
        # REMOVE STALE TRACKING DATA
        # --------------------------------------------------

        self.hand_positions = {
            key: value
            for key, value in self.hand_positions.items()
            if key[0] in active_hands
        }

        self.previous_points = {
            key: value
            for key, value in self.previous_points.items()
            if key[0] in active_hands
        }

        # --------------------------------------------------
        # RENDER PLASMA AND ENERGY
        # --------------------------------------------------

        if active_hands:

            plasma = self._make_plasma(
                aura_mask,
                elapsed_time
            )

            # Update moving particles.
            self._update_particles(
                particle_layer,
                elapsed_time
            )

            # Combine energy layers.
            energy = cv2.addWeighted(
                plasma,
                1.0,
                lightning_layer,
                0.85,
                0
            )

            energy = cv2.addWeighted(
                energy,
                1.0,
                particle_layer,
                1.0,
                0
            )

            # Controlled red bloom.
            bloom = cv2.GaussianBlur(
                energy,
                (0, 0),
                3
            )

            # Upscale.
            energy = cv2.resize(
                energy,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            bloom = cv2.resize(
                bloom,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            full_hand_mask = cv2.resize(
                hand_mask,
                (W, H),
                interpolation=cv2.INTER_LINEAR
            )

            # --------------------------------------------------
            # SUBTLE HAND ILLUMINATION
            # --------------------------------------------------

            red_tint = np.zeros_like(frame)
            red_tint[:] = (8, 3, 55)

            alpha = (
                full_hand_mask.astype(np.float32) / 255.0
            ) * 0.12

            frame_float = frame.astype(np.float32)

            frame = (
                frame_float * (1.0 - alpha[:, :, None])
                + red_tint.astype(np.float32) * alpha[:, :, None]
            )

            frame = np.clip(
                frame,
                0,
                255
            ).astype(np.uint8)

            # --------------------------------------------------
            # FINAL COMPOSITING
            # --------------------------------------------------

            frame = cv2.addWeighted(
                frame,
                1.0,
                bloom,
                0.32,
                0
            )

            frame = cv2.addWeighted(
                frame,
                1.0,
                energy,
                0.68,
                0
            )

        else:

            # No hand detected: gradually clear old particles.
            self.particles = self.particles[-20:]

        return frame
