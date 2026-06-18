"""
network.py
Dwuwarstwowa siec neuronowa (warstwa ukryta + warstwa wyjsciowa)
zaimplementowana recznie w numpy, na potrzeby Deep Q-Learningu.

Architektura:
    wejscie (n_in)  ->  W1, b1  ->  ReLU  ->  W2, b2  ->  wyjscie liniowe (n_out)

"""

import numpy as np


class TwoLayerNet:
    def __init__(self, n_in, n_hidden, n_out, lr=0.001, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.lr = lr
        self.mW1 = np.zeros_like(self.W1); self.mb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.mb2 = np.zeros_like(self.b2)
        self.beta = 0.9

    # ------------------------------------------------------------------
    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)          # ReLU
        self.y = self.a1 @ self.W2 + self.b2      # wyjscie liniowe
        return self.y

    def predict(self, X):
        a1 = np.maximum(0, X @ self.W1 + self.b1)
        return a1 @ self.W2 + self.b2

    # ------------------------------------------------------------------
    def train_step(self, X, target, mask=None):
        
        y = self.forward(X)
        if mask is None:
            mask = np.ones_like(y)

        n_active = max(mask.sum(), 1.0)
        delta_out = (y - target) * mask                
        mse_out = float((delta_out ** 2).sum() / n_active)

        # propagacja wsteczna do warstwy ukrytej
        delta_hidden = (delta_out @ self.W2.T) * (self.z1 > 0)
        mse_hidden = float((delta_hidden ** 2).mean())

        B = X.shape[0]
        gW2 = self.a1.T @ delta_out / B
        gb2 = delta_out.mean(axis=0)
        gW1 = X.T @ delta_hidden / B
        gb1 = delta_hidden.mean(axis=0)

        self.mW2 = self.beta * self.mW2 + (1 - self.beta) * gW2
        self.mb2 = self.beta * self.mb2 + (1 - self.beta) * gb2
        self.mW1 = self.beta * self.mW1 + (1 - self.beta) * gW1
        self.mb1 = self.beta * self.mb1 + (1 - self.beta) * gb1
        self.W2 -= self.lr * self.mW2; self.b2 -= self.lr * self.mb2
        self.W1 -= self.lr * self.mW1; self.b1 -= self.lr * self.mb1

        return mse_out, mse_hidden

    # ------------------------------------------------------------------
    def evaluate_mse(self, X, target, mask=None):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        y = a1 @ self.W2 + self.b2
        if mask is None:
            mask = np.ones_like(y)
        n_active = max(mask.sum(), 1.0)
        delta_out = (y - target) * mask
        delta_hidden = (delta_out @ self.W2.T) * (z1 > 0)
        return (float((delta_out ** 2).sum() / n_active),
                float((delta_hidden ** 2).mean()))

    # ------------------------------------------------------------------
    def copy_weights_from(self, other):
        self.W1 = other.W1.copy(); self.b1 = other.b1.copy()
        self.W2 = other.W2.copy(); self.b2 = other.b2.copy()

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        d = np.load(path)
        self.W1, self.b1 = d['W1'], d['b1']
        self.W2, self.b2 = d['W2'], d['b2']


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class ClassifierNet:
   
    def __init__(self, n, n_hidden=128, lr=0.01, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / n), (n, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / n_hidden), (n_hidden, n))
        self.b2 = np.zeros(n)
        self.lr = lr
        self.mW1 = np.zeros_like(self.W1); self.mb1 = np.zeros_like(self.b1)
        self.mW2 = np.zeros_like(self.W2); self.mb2 = np.zeros_like(self.b2)
        self.beta = 0.9

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)         # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        self.p = sigmoid(self.z2)                # p(mina)
        return self.p

    def predict(self, X):
        a1 = np.maximum(0, X @ self.W1 + self.b1)
        return sigmoid(a1 @ self.W2 + self.b2)

    def train_step(self, X, Y, mask):
        p = self.forward(X)
        n_active = max(mask.sum(), 1.0)
        # delta wyjsciowa dla MSE z sigmoida: (p - y) * p * (1 - p)
        err = (p - Y) * mask
        mse_out = float((err ** 2).sum() / n_active)
        delta_out = err * p * (1 - p)
        # blad propagowany do warstwy ukrytej, znormalizowany przez skale wag W2
        # (dzieki temu mierzy faktyczny sygnal bledu, a nie wzrost normy wag)
        w2_scale = np.sqrt((self.W2 ** 2).mean()) + 1e-8
        delta_hidden = (delta_out @ self.W2.T) * (self.z1 > 0)
        mse_hidden = float((delta_hidden ** 2).mean()) / (w2_scale ** 2)

        B = X.shape[0]
        gW2 = self.a1.T @ delta_out / B
        gb2 = delta_out.mean(axis=0)
        gW1 = X.T @ delta_hidden / B
        gb1 = delta_hidden.mean(axis=0)
        self.mW2 = self.beta * self.mW2 + (1 - self.beta) * gW2
        self.mb2 = self.beta * self.mb2 + (1 - self.beta) * gb2
        self.mW1 = self.beta * self.mW1 + (1 - self.beta) * gW1
        self.mb1 = self.beta * self.mb1 + (1 - self.beta) * gb1
        self.W2 -= self.lr * self.mW2; self.b2 -= self.lr * self.mb2
        self.W1 -= self.lr * self.mW1; self.b1 -= self.lr * self.mb1
        return mse_out, mse_hidden

    def evaluate(self, X, Y, mask):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        p = sigmoid(a1 @ self.W2 + self.b2)
        n_active = max(mask.sum(), 1.0)
        err = (p - Y) * mask
        mse_out = float((err ** 2).sum() / n_active)
        delta_out = err * p * (1 - p)
        w2_scale = np.sqrt((self.W2 ** 2).mean()) + 1e-8
        delta_hidden = (delta_out @ self.W2.T) * (z1 > 0)
        mse_hidden = float((delta_hidden ** 2).mean()) / (w2_scale ** 2)
        pred = (p > 0.5).astype(np.float64)              # prog 0.5
        cls_err = float(((pred != Y) * mask).sum() / n_active)
        return mse_out, mse_hidden, cls_err

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

    def load(self, path):
        d = np.load(path)
        self.W1, self.b1 = d['W1'], d['b1']
        self.W2, self.b2 = d['W2'], d['b2']
