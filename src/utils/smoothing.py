"""Temporal smoothing helpers for stable hand movement."""


class ExponentialSmoother:
    def __init__(self, alpha=0.35):
        self.alpha = alpha
        self.value = None

    def update(self, new_value):
        raise NotImplementedError("Landmark smoothing will be implemented after tracking works.")
