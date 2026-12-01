
import cv2
import math
import random
import numpy as np


class ChaosParticle:
    """Individual Scarlet Witch energy particle."""

    def __init__(self, x, y, size_base, hand_id):

        self.x = float(x)
        self.y = float(y)

        # Upward movement with sideways variation.
        self.vx = random.uniform(-1.5, 1.5)
        self.vy = random.uniform(-2.5, 0.5)

        self.life = 1.0
        self.decay = random.uniform(0.025, 0.055)

        self.size = random.uniform(
            max(1.0, size_base * 0.5),
            max(2.0, size_base * 1.5)
        )

        self.wobble_speed = random.uniform(0.1, 0.4)
        self.wobble_offset = random.uniform(0, math.pi * 2)

        self.hand_id = hand_id

    def update(self):

        self.x += (
            self.vx
            + math.sin(
                self.life * 15.0 * self.wobble_speed
                + self.wobble_offset
            ) * 1.5
        )

        self.y += self.vy

        self.life -= self.decay

        return self.life > 0


class EnergyOrb:

    def __init__(self, smoothing=0.38, render_scale=0.25):

        self.smoothing = smoothing
        self.render_scale = render_scale

        self.hand_positions = {}
        self.particles = []

        self.plasma_buffer = None
        self.buffer_size = None

        self.frame_count = 0

        # Original reference uses an upward-moving buffer.
        self.rise_speed = 1

        # Prevent unlimited particle accumulation.
        self.max_particles = 600

    # ==================================================
    # GESTURE DETECTION
    # ==================================================

    @staticmethod
    def _is_open_hand(landmarks):

        if len(landmarks) < 21:
            return False

        wrist = landmarks[0]

        finger_pairs = [
            (8, 6),
            (12, 10),
            (16, 14),
            (20, 18)
        ]

        extended_fingers = 0

        for tip_id, pip_id in finger_pairs:

            tip = landmarks[tip_id]
            pip = landmarks[pip_id]

            tip_distance = math.hypot(
                tip.x - wrist.x,
                tip.y - wrist.y
            )

            pip_distance = math.hypot(
                pip.x - wrist.x,
                pip.y - wrist.y
            )

            if tip_distance > pip_distance * 1.12:
                extended_fingers += 1

        return extended_fingers >= 3

    # ==================================================
    # LANDMARK HELPERS
    # ==================================================

    @staticmethod
    def _landmark_point(landmark, width, height):

        return (
            int(landmark.x * width),
            int(landmark.y * height)
        )

    def _smooth(self, key, point):

        previous = self.hand_positions.get(key, point)

        result = (
            int(
                previous[0]
                + self.smoothing * (point[0] - previous[0])
            ),
            int(
                previous[1]
                + self.smoothing * (point[1] - previous[1])
            )
        )

        self.hand_positions[key] = result

        return result

    # ==================================================
    # PARTICLE EMISSION
    # ==================================================

    def _emit_particle(
        self,
        x,
        y,
        hand_size,
        hand_id,
        size_multiplier=0.15
    ):

        size_base = max(
            2.0,
            hand_size * size_multiplier
        )

        self.particles.append(
            ChaosParticle(
                x,
                y,
                size_base,
                hand_id
            )
        )

    def _emit_hand_energy(
        self,
        points,
        hand_size,
        hand_id
    ):

        # Five fingertips.
        fingertip_ids = [4, 8, 12, 16, 20]

        for tip_id in fingertip_ids:

            x, y = points[tip_id]

            # One or two particles per fingertip.
            particle_count = random.randint(1, 2)

            for _ in range(particle_count):

                self._emit_particle(
                    x,
                    y,
                    hand_size,
                    hand_id,
                    size_multiplier=0.15
                )

        # Additional particles around the palm.
        palm_center = points[9]

        for _ in range(5):

            angle = random.uniform(
                0,
                math.pi * 2
            )

            radius = random.uniform(
                0,
                hand_size * 0.5
            )

            offset_x = math.cos(angle) * radius
            offset_y = math.sin(angle) * radius

            self._emit_particle(
                palm_center[0] + offset_x,
                palm_center[1] + offset_y,
                hand_size,
                hand_id,
                size_multiplier=0.35
            )

    # ==================================================
    # PARTICLE RENDERING
    # ==================================================

    @staticmethod
    def _draw_particle(layer, particle):

        x = int(particle.x)
        y = int(particle.y)

        height, width = layer.shape[:2]

        if not (
            0 <= x < width
            and 0 <= y < height
        ):
            return

        alpha = max(
            0.0,
            min(1.0, particle.life)
        )

        size = max(
            1,
            int(particle.size)
        )

        # Outer dark crimson glow.
        cv2.circle(
            layer,
            (x, y),
            max(1, int(size * 1.8)),
            (
                int(10 * alpha),
                int(5 * alpha),
                int(80 * alpha)
            ),
            -1,
            cv2.LINE_AA
        )

        # Main red energy.
        cv2.circle(
            layer,
            (x, y),
            size,
            (
                int(30 * alpha),
                int(30 * alpha),
                int(220 * alpha)
            ),
            -1,
            cv2.LINE_AA
        )

        # White-hot particle centre.
        cv2.circle(
            layer,
            (x, y),
            max(1, int(size * 0.35)),
            (
                int(150 * alpha),
                int(150 * alpha),
                int(255 * alpha)
            ),
            -1,
            cv2.LINE_AA
        )

    # ==================================================
    # BUFFER INITIALIZATION
    # ==================================================

    def _initialize_buffer(self, width, height):

        current_size = (width, height)

        if (
            self.plasma_buffer is None
            or self.buffer_size != current_size
        ):

            self.plasma_buffer = np.zeros(
                (height, width, 3),
                dtype=np.float32
            )

            self.buffer_size = current_size

            self.particles.clear()

    # ==================================================
    # PARTICLE ENGINE
    # ==================================================

    def _update_particle_system(self, active_hand_ids):

        height, width = self.plasma_buffer.shape[:2]

        # Shift accumulated energy upwards.
        transform = np.float32([
            [1, 0, 0],
            [0, 1, -self.rise_speed]
        ])

        self.plasma_buffer = cv2.warpAffine(
            self.plasma_buffer,
            transform,
            (width, height)
        )

        # Temporary layer for current particles.
        temp_layer = np.zeros_like(
            self.plasma_buffer
        )

        alive_particles = []

        for particle in self.particles:

            # Don't keep particles from closed hands.
            if particle.hand_id not in active_hand_ids:
                continue

            if particle.update():

                self._draw_particle(
                    temp_layer,
                    particle
                )

                alive_particles.append(particle)

        self.particles = alive_particles

        # Add new particles to persistent plasma.
        self.plasma_buffer += temp_layer

        # Prevent excessive brightness accumulation.
        np.clip(
            self.plasma_buffer,
            0,
            255,
            out=self.plasma_buffer
        )

        # Original reference's soft plasma trail.
        self.plasma_buffer = cv2.GaussianBlur(
            self.plasma_buffer,
            (7, 7),
            0
        )

        # Plasma gradually fades.
        self.plasma_buffer *= 0.82

    # ==================================================
    # MAIN RENDER FUNCTION
    # ==================================================

    def render(self, frame, hands, elapsed_time, **kwargs):

        H, W = frame.shape[:2]

        # Work at quarter resolution for performance.
        scale = self.render_scale

        sw = max(
            1,
            int(W * scale)
        )

        sh = max(
            1,
            int(H * scale)
        )

        self._initialize_buffer(sw, sh)

        self.frame_count += 1

        active_hand_ids = set()

        # --------------------------------------------------
        # DETECT OPEN HANDS
        # --------------------------------------------------

        open_hand_ids = {
            hand_id
            for hand_id, landmarks in enumerate(hands)
            if self._is_open_hand(landmarks)
        }

        # Closed fist = immediate energy shutdown.
        if not open_hand_ids:

            self.particles.clear()
            self.hand_positions.clear()

            self.plasma_buffer.fill(0)

            return frame

        # --------------------------------------------------
        # PROCESS EACH OPEN HAND
        # --------------------------------------------------

        for hand_id, landmarks in enumerate(hands):

            if len(landmarks) < 21:
                continue

            if hand_id not in open_hand_ids:
                continue

            active_hand_ids.add(hand_id)

            points = [
                self._landmark_point(
                    landmark,
                    sw,
                    sh
                )
                for landmark in landmarks
            ]

            # Smooth landmarks.
            points = [
                self._smooth(
                    (hand_id, index),
                    point
                )
                for index, point in enumerate(points)
            ]

            # Estimate hand size using wrist and middle MCP.
            wrist = points[0]
            middle_mcp = points[9]

            hand_size = max(
                10.0,
                math.hypot(
                    wrist[0] - middle_mcp[0],
                    wrist[1] - middle_mcp[1]
                )
            )

            # Emit particles from palm and fingertips.
            self._emit_hand_energy(
                points,
                hand_size,
                hand_id
            )

        # Remove stale smoothing data.
        self.hand_positions = {
            key: value
            for key, value in self.hand_positions.items()
            if key[0] in active_hand_ids
        }

        # Particle cap.
        if len(self.particles) > self.max_particles:

            self.particles = self.particles[
                -self.max_particles:
            ]

        # --------------------------------------------------
        # UPDATE PLASMA
        # --------------------------------------------------

        self._update_particle_system(
            active_hand_ids
        )

        # Convert persistent buffer into display image.
        plasma_visual = np.clip(
            self.plasma_buffer,
            0,
            255
        ).astype(np.uint8)

        # Upscale plasma.
        plasma_visual = cv2.resize(
            plasma_visual,
            (W, H),
            interpolation=cv2.INTER_LINEAR
        )

        # --------------------------------------------------
        # AMBIENT RED LIGHT
        # --------------------------------------------------

        intensity = min(
            1.0,
            len(self.particles) / 400.0
        )

        # Blend plasma over camera frame.
        output_frame = cv2.add(
            frame,
            plasma_visual
        )

        if intensity > 0.05:

            ambient = np.zeros_like(frame)

            ambient[:, :, 2] = int(
                45 * intensity
            )

            ambient[:, :, 0] = int(
                10 * intensity
            )

            output_frame = cv2.add(
                output_frame,
                ambient
            )

        return output_frame

    # ==================================================
    # CLEANUP
    # ==================================================

    def close(self):

        self.particles.clear()
        self.hand_positions.clear()

        self.plasma_buffer = None
        self.buffer_size = None
