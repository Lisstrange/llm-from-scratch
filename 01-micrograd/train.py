"""Training loop на toy-датасете из лекции. Запуск: uv run python 01-micrograd/train.py"""

import random

from nn import MLP

random.seed(1337)

xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(3, [4, 4, 1])
lr = 0.05

for step in range(50):
    # TODO:
    # 1. forward: предсказания и MSE loss
    # 2. model.zero_grad()
    # 3. loss.backward()
    # 4. SGD update: p.data -= lr * p.grad
    # 5. print(step, loss.data)
    raise NotImplementedError
