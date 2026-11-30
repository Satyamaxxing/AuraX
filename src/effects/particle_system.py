
import cv2
import math
import random


class ParticleSystem:
    def __init__(self, max_particles=250):
        self.max_particles = max_particles
        self.particles = []
        self.previous_positions = {}

    def update_and_render(self, frame, emitters):
        height, width = frame.shape[:2]
        active_ids = set()

        # Emit particles along the hand's movement path
        for hand_id, (x, y) in enumerate(emitters):
            active_ids.add(hand_id)

            previous = self.previous_positions.get(
                hand_id, (x, y)
            )

            old_x, old_y = previous
            dx = x - old_x
            dy = y - old_y

            distance = math.hypot(dx, dy)

            # Interpolate emission points to avoid gaps
            spawn_count = min(14, max(1, int(distance / 5)))

            for i in range(spawn_count):
                t = (i + 1) / spawn_count

                emit_x = old_x + dx * t
                emit_y = old_y + dy * t

                # Particles travel opposite to hand movement
                spread = random.uniform(-1.8, 1.8)

                velocity_x = -dx * 0.10
                velocity_y = -dy * 0.10

                angle = random.uniform(0, math.tau)
                drift = random.uniform(0.4, 1.8)

                self.particles.append({
                    "x": emit_x + random.uniform(-3, 3),
                    "y": emit_y + random.uniform(-3, 3),
                    "vx": velocity_x + math.cos(angle) * drift
                          + spread,
                    "vy": velocity_y + math.sin(angle) * drift
                          + spread,
                    "life": random.uniform(0.35, 0.75),
                    "max_life": 0.75,
                    "size": random.randint(2, 5)
                })

            self.previous_positions[hand_id] = (x, y)

        # Update and draw particles
        alive = []

        for particle in self.particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]

            particle["vx"] *= 0.96
            particle["vy"] *= 0.96

            particle["life"] -= 0.018

            if particle["life"] <= 0:
                continue

            px = int(particle["x"])
            py = int(particle["y"])

            if not (0 <= px < width and 0 <= py < height):
                continue

            fade = particle["life"] / particle["max_life"]
            radius = max(1, int(particle["size"] * fade))

            # Soft magenta particle halo
            halo_radius = radius + 3

            cv2.circle(
                frame,
                (px, py),
                halo_radius,
                (int(65 * fade), 0, int(110 * fade)),
                -1,
                cv2.LINE_AA
            )

            # Bright energy particle
            cv2.circle(
                frame,
                (px, py),
                radius,
                (int(190 * fade), int(100 * fade), 255),
                -1,
                cv2.LINE_AA
            )

            # Small white-hot core
            if radius >= 2:
                cv2.circle(
                    frame,
                    (px, py),
                    1,
                    (255, 220, 255),
                    -1,
                    cv2.LINE_AA
                )

            alive.append(particle)

        self.particles = alive[-self.max_particles:]

        # Clear positions for hands no longer detected
        self.previous_positions = {
            key: value
            for key, value in self.previous_positions.items()
            if key in active_ids
        }
