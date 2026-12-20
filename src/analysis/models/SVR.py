from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR as SupportVectorRegressor

import pickle


class SVR:
    MODELNAME = 'svr'

    def __init__(self):
        # Fit one SVR per coordinate, sequentially to limit peak memory.
        self.reg = MultiOutputRegressor(SupportVectorRegressor(kernel='rbf'), n_jobs=1)

    def train(self, X_train, y_train, X_val=None, y_val=None, sample_weights=None):
        print("Fitting the model...")
        self.reg.fit(X_train, y_train, sample_weight=sample_weights)
        print("Done fitting the model.")
        return self

    def set_params(self, params):
        self.reg.estimator.set_params(**params)
        return self

    def save_model(self, file_name):
        with open(str(file_name) + ".pkl", "wb") as file:
            pickle.dump(self.reg, file)

    def load_model(self, file_name):
        with open(file_name, "rb") as file:
            self.reg = pickle.load(file)
        return self

    def predict(self, X_test):
        return self.reg.predict(X_test)
