"""Toy 2D datasets for the MLP homework (no sklearn dependency)."""
import numpy as np


def make_moons(n_samples=300, noise=0.18, seed=0):
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = np.linspace(0, np.pi, n)
    upper = np.column_stack([np.cos(t), np.sin(t)])
    lower = np.column_stack([1 - np.cos(t), 0.5 - np.sin(t)])
    X = np.vstack([upper, lower])
    y = np.hstack([np.zeros(n), np.ones(n)]).astype(int)
    X += rng.normal(0, noise, X.shape)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def make_circles(n_samples=300, noise=0.12, seed=0, factor=0.5):
    rng = np.random.default_rng(seed)
    n = n_samples // 2
    t = rng.uniform(0, 2 * np.pi, n)
    outer = np.column_stack([np.cos(t), np.sin(t)])
    inner = factor * np.column_stack([np.cos(t), np.sin(t)])
    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n), np.ones(n)]).astype(int)
    X += rng.normal(0, noise, X.shape)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def make_xor(n_samples=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n_samples, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y
