import numpy as np


def scale_window_reshape(X_train, y_train, X_test, y_test, X_scaler, window_size, stride, shape='1d'):
    if X_scaler:
        X_train = X_scaler.fit_transform(X_train)
        X_test = X_scaler.transform(X_test)
    X_train_temp = []
    X_test_temp = []
    for i in range(0, X_train.shape[0]-window_size+1, stride):
        windowed_data = X_train[i:i+window_size, :]
        if shape == '1d':
            X_train_temp.append(windowed_data.flatten())
        elif shape == '2d':
            X_train_temp.append(windowed_data)
        elif shape == '3d':
            X_train_temp.append(windowed_data.reshape((windowed_data.shape[0], windowed_data.shape[1], 1)))
    X_train = np.array(X_train_temp)
    for i in range(0, X_test.shape[0]-window_size+1, stride):
        windowed_data = X_test[i:i+window_size, :]
        if shape == '1d':
            X_test_temp.append(windowed_data.flatten())
        elif shape == '2d':
            X_test_temp.append(windowed_data)
        elif shape == '3d':
            X_test_temp.append(windowed_data.reshape((windowed_data.shape[0], windowed_data.shape[1], 1)))
    X_test = np.array(X_test_temp)

    y_train = y_train[window_size-1:]
    y_test = y_test[window_size-1:]
    return X_train, y_train, X_test, y_test, X_scaler



def recording_windows(X, recordings, lengths, removed, window):
    """Flatten causal windows, repeating the first valid frame at each trial start."""
    sizes = [lengths[name] for name in recordings]
    if sum(sizes) != len(removed):
        raise ValueError("Recording lengths do not match the preprocessed frames")

    # Map original recording boundaries to row offsets after NaN removal.
    offsets = np.r_[0, np.cumsum(~removed)][np.cumsum([0] + sizes)]
    result = np.empty((len(X), window * X.shape[1]), dtype=X.dtype)
    for start, stop in zip(offsets, offsets[1:]):
        if start == stop:
            continue
        padded = np.pad(X[start:stop], ((window - 1, 0), (0, 0)), mode='edge')
        frames = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
        result[start:stop] = frames.transpose(0, 2, 1).reshape(stop - start, -1)
    return result
