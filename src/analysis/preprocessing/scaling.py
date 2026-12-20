import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


class ClippedStandardScaler(StandardScaler):
    def transform(self, X, copy=None):
        return np.clip(super().transform(X, copy=copy), -3, 3)


class TargetScaler:
    """Fit coordinate bounds on training labels. Never constrain test labels."""

    def __init__(self, scaler, clip):
        self.scaler = scaler
        self.clip = clip

    def fit_transform(self, y):
        self.low = y.min(axis=0)
        self.high = y.max(axis=0)
        if self.scaler is not None:
            self.scaler.fit(y)
            if isinstance(self.scaler, MinMaxScaler):
                # Center constant targets at zero without losing test deviations.
                self.scaler.min_[self.low == self.high] += 1
        return self.transform(y)

    def transform(self, y):
        if self.scaler is not None:
            return self.scaler.transform(y)
        return y

    def inverse_transform(self, y):
        if self.scaler is not None:
            return self.scaler.inverse_transform(y)
        return y

    def inverse_prediction(self, prediction):
        y = self.inverse_transform(prediction)
        if self.clip:
            return np.clip(y, self.low, self.high)
        return np.where(self.low == self.high, self.low, y)


def make_scaler(mode, key):
    if mode is False:
        return None
    if mode == 'standard':
        return StandardScaler()
    if mode == 'minmax':
        return MinMaxScaler()
    if key == 'x_scale' and mode == 'standard_clip':
        return ClippedStandardScaler()
    if key == 'y_scale':
        if mode == 'clip':
            return TargetScaler(None, clip=True)
        if mode == 'standard_clip':
            return TargetScaler(StandardScaler(), clip=True)
        if mode == 'minmax_signed':
            return TargetScaler(MinMaxScaler(feature_range=(-1, 1)), clip=False)
    raise ValueError(f"Unsupported {key}: {mode!r}")


def inverse_prediction(scaler, prediction):
    if isinstance(scaler, TargetScaler):
        return scaler.inverse_prediction(prediction)
    return scaler.inverse_transform(prediction)
