"""Forecasters: persistence, per-class AR(p), LSTM, CNN-LSTM, Transformer."""
import copy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TransformerForecaster(nn.Module):
    """Configuration from the manuscript: d=128, 4 layers, 4 heads."""
    def __init__(self, window=10, d=128, layers=4, heads=4):
        super().__init__()
        self.embedding = nn.Linear(3, d)
        p = torch.arange(window).float().unsqueeze(1)
        f = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.) / d))
        pe = torch.zeros(window, d)
        pe[:, 0::2] = torch.sin(p * f)
        pe[:, 1::2] = torch.cos(p * f)
        self.register_buffer('position', pe.unsqueeze(0))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            d, heads, dim_feedforward=4 * d, dropout=.1, batch_first=True)
            for _ in range(layers)])
        self.output = nn.Linear(d, 3)

    def forward(self, x):
        z = self.embedding(x) + self.position
        for layer in self.blocks:
            z = layer(z)
        return self.output(z[:, -1, :])


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=128, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(3, hidden, layers, batch_first=True, dropout=.1)
        self.output = nn.Linear(hidden, 3)

    def forward(self, x):
        return self.output(self.lstm(x)[0][:, -1, :])


class CNNLSTMForecaster(nn.Module):
    def __init__(self, channels=64, hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(3, channels, 3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1), nn.ReLU())
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 3)

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.output(self.lstm(z)[0][:, -1, :])


NETS = {'LSTM': LSTMForecaster, 'CNN-LSTM': CNNLSTMForecaster,
        'Transformer': TransformerForecaster}


def train_net(net, xtr, ytr, xva, yva, epochs=50, patience=10, lr=1e-3, batch=64):
    """Adam + standardized MSE; keeps the lowest-validation-MSE weights."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    data = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
                      batch_size=batch, shuffle=True)
    xva, yva = torch.from_numpy(xva), torch.from_numpy(yva)
    best, best_state, history, wait = float('inf'), None, [], 0
    for _ in range(epochs):
        net.train()
        for bx, by in data:
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(net(xva), yva).item()
        history.append(v)
        if v < best:
            best, best_state, wait = v, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return history


def predict_net(net, x):
    with torch.no_grad():
        return np.concatenate([net(torch.from_numpy(x[i:i + 1024])).numpy()
                               for i in range(0, len(x), 1024)])


def fit_ar(series, p):
    """Per-class AR(p) with intercept by ordinary least squares (= ARIMA(p,0,0), CSS fit)."""
    coefs = []
    for c in range(series.shape[1]):
        s = series[:, c]
        X = np.column_stack([np.ones(len(s) - p)] + [s[p - k - 1:len(s) - k - 1] for k in range(p)])
        coefs.append(np.linalg.lstsq(X, s[p:], rcond=None)[0])
    return np.array(coefs)


def predict_ar(coefs, windows):
    """windows: (N, p, 3) raw-scale history, oldest first."""
    p = windows.shape[1]
    lagged = windows[:, ::-1, :]  # lag 1 first
    out = coefs[:, 0][None, :] + np.einsum('npc,cp->nc', lagged, coefs[:, 1:1 + p])
    return out
