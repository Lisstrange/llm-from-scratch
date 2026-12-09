"""Scalar-valued reverse-mode autograd engine.

Каждый Value — узел вычислительного графа. Операции создают новый узел,
запоминают родителей (_prev) и замыкание _backward, которое переносит
градиент out.grad на родителей по chain rule.
"""

from __future__ import annotations

import math


class Value:
    def __init__(self, data: float, _children: tuple[Value, ...] = (), _op: str = "", label: str = ""):
        self.data = float(data)
        self.grad = 0.0                      # dL/d(self), заполняется в backward()
        self._backward = lambda: None        # локальный шаг chain rule
        self._prev = set(_children)          # родители в графе
        self._op = _op                       # для отладки/визуализации
        self.label = label

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ---------- базовые операции ----------

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            # TODO: d(out)/d(self) = ?, d(out)/d(other) = ?
            # Подумай, почему здесь именно +=
            raise NotImplementedError

        out._backward = _backward
        return out

    def __mul__(self, other: Value | float) -> Value:
        # TODO: по аналогии с __add__
        raise NotImplementedError

    def __pow__(self, k: int | float) -> Value:
        assert isinstance(k, (int, float)), "поддерживаем только константную степень"
        # TODO: d(x^k)/dx = ?
        raise NotImplementedError

    # ---------- нелинейности ----------

    def tanh(self) -> Value:
        # TODO: выразить производную через сам выход t: d(tanh x)/dx = ?
        raise NotImplementedError

    def exp(self) -> Value:
        # TODO
        raise NotImplementedError

    # ---------- производные операции (через базовые, без своего _backward) ----------

    def __neg__(self) -> Value:            # -self
        return self * -1

    def __sub__(self, other):              # self - other
        return self + (-other)

    def __truediv__(self, other):          # self / other
        return self * other**-1

    def __radd__(self, other):             # other + self
        return self + other

    def __rsub__(self, other):             # other - self
        return other + (-self)

    def __rmul__(self, other):             # other * self
        return self * other

    def __rtruediv__(self, other):         # other / self
        return other * self**-1

    # ---------- reverse pass ----------

    def backward(self) -> None:
        """Посчитать dL/dx для всех узлов графа, где L = self.

        TODO:
          1. Построить topological order графа (DFS по _prev).
          2. self.grad = 1.0  (dL/dL)
          3. Пройти узлы в ОБРАТНОМ порядке и вызвать у каждого _backward().
        """
        raise NotImplementedError
