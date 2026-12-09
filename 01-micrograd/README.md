# 01 · micrograd

Scalar-valued reverse-mode autograd + маленькая NN-библиотека поверх него.
Лекция: Karpathy, «The spelled-out intro to neural networks and backpropagation: building micrograd».

## Порядок работы

1. `engine.py` — заполни TODO в `Value` (сначала `+`, `*`, затем `tanh`, `exp`, `**`, затем `backward()`).
2. `uv run pytest 01-micrograd -x` — тесты служат спецификацией. Цель: все зелёные.
3. Допиши свой тест `test_reused_node` (см. TODO в `test_engine.py`).
4. `nn.py` — `Neuron`, `Layer`, `MLP`; `train.py` — training loop на toy-датасете.

## Критерии приёмки
- [ ] Все тесты зелёные, включая твой `test_reused_node`
- [ ] `train.py` печатает монотонно падающий loss, `zero_grad` реализован
- [ ] В `LOG.md` ответ своими словами: почему в `_backward` пишется `+=`, а не `=`
