"""Composite camera frames with visual effects."""


class EffectsRenderer:
    def render(self, frame, tracked_hands, delta_time):
        """Return a frame with effects composited over the camera image."""
        raise NotImplementedError("The rendering pipeline will be implemented after tracking.")
