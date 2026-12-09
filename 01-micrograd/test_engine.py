"""Тесты-спецификация: сверяем свой autograd с torch.autograd."""

import math

import pytest
import torch

from engine import Value

# Отложено 2026-12-09: ручной backprop проверен на бумаге, к реализации вернусь на реальном баге.
# Чтобы вернуть тесты, удали строку ниже.
pytestmark = pytest.mark.skip(reason="micrograd отложен, см. LOG.md")

ATOL = 1e-6


def test_add_mul():
    a, b = Value(2.0), Value(-3.0)
    c = a * b + a
    c.backward()
    assert c.data == pytest.approx(-4.0)
    assert a.grad == pytest.approx(b.data + 1)   # dc/da = b + 1
    assert b.grad == pytest.approx(a.data)       # dc/db = a


def test_neuron_vs_torch():
    """Один нейрон из лекции: o = tanh(x1*w1 + x2*w2 + b)."""
    x1, x2, w1, w2, b = Value(2.0), Value(0.0), Value(-3.0), Value(1.0), Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()

    tx1, tx2, tw1, tw2, tb = (torch.tensor(v, dtype=torch.float64, requires_grad=True)
                              for v in (2.0, 0.0, -3.0, 1.0, 6.8813735870195432))
    to = torch.tanh(tx1 * tw1 + tx2 * tw2 + tb)
    to.backward()

    assert o.data == pytest.approx(to.item(), abs=ATOL)
    for mine, ref in [(x1, tx1), (x2, tx2), (w1, tw1), (w2, tw2), (b, tb)]:
        assert mine.grad == pytest.approx(ref.grad.item(), abs=ATOL)


def test_full_expression_vs_torch():
    """Выражение с pow, div, exp, вычитанием и константами слева."""
    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b**3
    e = c - d
    f = e**2
    g = f / 2.0
    h = (-a).exp() / (1 + b)
    out = g + 10.0 / f + h
    out.backward()

    ta = torch.tensor(-4.0, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tc = ta + tb
    td = ta * tb + tb**3
    te = tc - td
    tf = te**2
    tg = tf / 2.0
    th = torch.exp(-ta) / (1 + tb)
    tout = tg + 10.0 / tf + th
    tout.backward()

    assert out.data == pytest.approx(tout.item(), abs=ATOL)
    assert a.grad == pytest.approx(ta.grad.item(), abs=ATOL)
    assert b.grad == pytest.approx(tb.grad.item(), abs=ATOL)


def test_reused_node():
    """TODO (твой тест): выражение, где ОДИН узел участвует в графе несколько раз,
    например b = a + a или d = a * b; e = d + a.
    Сверь градиенты с torch.autograd. Этот тест ловит баг `grad = ...` вместо `grad += ...`.
    """
    pytest.skip("напиши этот тест сам и убери skip")
