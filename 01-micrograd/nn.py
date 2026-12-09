"""Минимальная NN-библиотека поверх Value. Заполняется после engine.py."""

from __future__ import annotations

import random

from engine import Value


class Module:
    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        # TODO: обнулить grad у всех параметров. Что будет, если забыть?
        raise NotImplementedError


class Neuron(Module):
    def __init__(self, n_in: int, nonlin: bool = True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: list[Value | float]) -> Value:
        # TODO: act = sum(w_i * x_i) + b; tanh, если nonlin
        raise NotImplementedError

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, n_in: int, n_out: int, **kwargs):
        # TODO
        raise NotImplementedError


class MLP(Module):
    def __init__(self, n_in: int, n_outs: list[int]):
        # TODO: последний слой без нелинейности (почему?)
        raise NotImplementedError
