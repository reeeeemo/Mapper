import numpy as np
import matplotlib.pyplot as plt


class CertaintyKalmanFilter:
    def __init__(self, shape: tuple, R: float = 0.5):
        self.shape = shape
        self.R = R
        self.P = np.ones(self.shape, dtype=np.float32)
        self.x = np.full(self.shape, 0.5, dtype=np.float32)
    
    def step(self, z: float, i: list[int] = None, R=None):
        if i is None:
            i = np.arange(0, self.shape[0])
        R = self.R if R is None else R
        P = self.P[i]
        K = P / (P + R)
        self.x[i] += K * (z - self.x[i])
        self.P[i] = (1 - K) * P
        return self.x[i]
    
    def reset(self, i: list[int] = None):
        if i is None:
            i = np.arange(0, self.shape[0])
        self.P[i] = 1.0
        self.x[i] = 0.5