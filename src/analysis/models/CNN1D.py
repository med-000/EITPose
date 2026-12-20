import logging

import torch
from torch import nn


class CNN1D:
    """Temporal regression from flattened, oldest-first 48-channel windows."""

    MODELNAME = 'cnn1d'

    def __init__(self):
        self.device = 'cuda'
        self.epochs = 30
        self.batch_size = 256
        self.lr = 0.001
        self.random_state = 42

    def set_params(self, params):
        for key, value in params.items():
            if key not in ('device', 'epochs', 'batch_size', 'lr', 'random_state'):
                raise ValueError(f"Unknown CNN1D parameter: {key}")
            setattr(self, key, value)
        if self.epochs < 1 or self.batch_size < 1 or self.lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive")
        return self

    def _build(self):
        return nn.Sequential(
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * self.window, 128),
            nn.ReLU(),
            nn.Linear(128, 63),
        ).to(self.device)

    def _inputs(self, data):
        if data.ndim != 2 or data.shape[1] != 48 * self.window:
            raise ValueError(f"Expected {48 * self.window} flattened features per sample")
        # (N, time * channels) -> (N, channels, time) for Conv1d.
        x = torch.as_tensor(data, dtype=torch.float32, device=self.device)
        return x.reshape(len(x), self.window, 48).transpose(1, 2).contiguous()

    def train(self, X_train, y_train, X_val=None, y_val=None, sample_weights=None):
        if self.device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check nvidia-smi and the PyTorch CUDA build.")
        if sample_weights is not None:
            raise ValueError("CNN1D uses unweighted MSE")
        if y_train.shape != (len(X_train), 63):
            raise ValueError("Expected 63 target coordinates per sample")

        torch.manual_seed(self.random_state)
        self.window = X_train.shape[1] // 48
        # Transfer once per split. Shuffle indices and build batches on the device.
        x = self._inputs(X_train)
        y = torch.as_tensor(y_train, dtype=torch.float32, device=self.device)
        self.reg = self._build()
        optimizer = torch.optim.Adam(self.reg.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        self.reg.train()
        for epoch in range(1, self.epochs + 1):
            order = torch.randperm(len(x), device=self.device)
            total = torch.zeros((), device=self.device)
            for indices in order.split(self.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.reg(x[indices]), y[indices])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(indices)

            message = f"CNN1D [{self.device}] epoch {epoch}/{self.epochs} MSE={total.item()/len(x):.6f}"
            print(message, flush=True)
            logging.info(message)

        return self

    @torch.inference_mode()
    def predict(self, X_test):
        self.reg.to(self.device).eval()
        batches = self._inputs(X_test).split(self.batch_size)
        predictions = torch.cat([self.reg(batch) for batch in batches])
        # The runner may retain fitted models for saving after all splits.
        self.reg.cpu()
        return predictions.cpu().numpy()

    def save_model(self, file_name):
        torch.save({'window': self.window, 'state': self.reg.state_dict()}, str(file_name) + '.pt')

    def load_model(self, file_name):
        checkpoint = torch.load(file_name, map_location='cpu', weights_only=True)
        self.window = checkpoint['window']
        self.reg = self._build()
        self.reg.load_state_dict(checkpoint['state'])
        return self
