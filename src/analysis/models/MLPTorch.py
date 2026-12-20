import pickle

import torch
from torch import nn


class MLPTorch:
    MODELNAME = 'mlp_torch'

    def __init__(self):
        self.head = 'linear'
        self.hidden_layer_sizes = (128, 64)
        self.random_state = 42
        self.epochs = 200

    def set_params(self, params):
        for key, value in params.items():
            if key not in ('head', 'hidden_layer_sizes', 'random_state', 'epochs'):
                raise ValueError(f"Unknown MLPTorch parameter: {key}")
            setattr(self, key, value)
        if self.head not in ('linear', 'tanh') or self.epochs < 1:
            raise ValueError("Expected linear or tanh output and positive epochs")
        return self

    def train(self, X_train, y_train, X_val=None, y_val=None):
        x = torch.as_tensor(X_train, dtype=torch.float32)
        target = torch.as_tensor(y_train, dtype=torch.float32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            layers = []
            width = x.shape[1]
            for size in self.hidden_layer_sizes:
                layers.extend([nn.Linear(width, size), nn.ReLU()])
                width = size
            layers.append(nn.Linear(width, target.shape[1]))
            if self.head == 'tanh':
                layers.append(nn.Tanh())
            self.net = nn.Sequential(*layers)
            optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
            for _ in range(self.epochs):
                for batch in torch.randperm(len(x)).split(200):
                    optimizer.zero_grad()
                    loss = nn.functional.mse_loss(self.net(x[batch]), target[batch])
                    loss.backward()
                    optimizer.step()
        self.net.eval()

        return self

    @torch.no_grad()
    def predict(self, X_test):
        return self.net(torch.as_tensor(X_test, dtype=torch.float32)).numpy().astype(float)

    def save_model(self, file_name):
        with open(str(file_name) + '.pkl', 'wb') as file:
            pickle.dump(self.__dict__, file)

    def load_model(self, file_name):
        with open(file_name, 'rb') as file:
            self.__dict__ = pickle.load(file)
        return self
