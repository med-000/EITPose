import pickle

from sklearn.ensemble import RandomForestRegressor


class RFR:
    MODELNAME = 'randomforestregressor'

    def __init__(self):
        self.random_state = 42
        self.n_est = 100
        self.bootstrap = True
        self.set_params({})

    def train(self, X_train, y_train, X_val, y_val, sample_weights=None):
        print("Fitting the model...")
        self.reg.fit(X_train, y_train, sample_weight=sample_weights)
        print("Done fitting the model.")
        return self

    def train_warm_model(self, X_train, y_train, num_new_estimators):
        self.set_warm_start(self.reg.n_estimators + num_new_estimators, True)
        return self.train(X_train, y_train, None, None)

    def set_params(self, params):
        for key, value in params.items():
            if key in ('n_est', 'random_state', 'bootstrap'):
                setattr(self, key, value)
            else:
                print(f"Warning: {key} is not an attribute of this class. Ignoring...")
        self.reg = RandomForestRegressor(
            n_estimators=self.n_est,
            random_state=self.random_state,
            bootstrap=self.bootstrap,
        )

    def set_warm_start(self, num_new_estimators, warm_start):
        self.reg.set_params(n_estimators=num_new_estimators, warm_start=warm_start)
        return self

    def save_model(self, file_name):
        with open(str(file_name) + ".pkl", 'wb') as f:
            pickle.dump(self.reg, f)

    def load_model(self, file_name):
        with open(file_name, 'rb') as f:
            self.reg = pickle.load(f)

    def predict(self, y_test):
        return self.reg.predict(y_test)
