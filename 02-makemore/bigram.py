"""Bigram language model: сначала через подсчёт, потом как однослойная нейросеть."""

import torch


def count_bigrams(words: list[str], stoi: dict[str, int]) -> torch.Tensor:
    """Матрица N[V, V] (int): N[i, j] = сколько раз символ j шёл после символа i.
    Каждое имя обрамляется '.' с обеих сторон."""
    # TODO
    raise NotImplementedError


def counts_to_probs(N: torch.Tensor, smoothing: int = 1) -> torch.Tensor:
    """P[i, j] = P(next=j | cur=i), строки суммируются в 1. smoothing добавляется к каждой ячейке."""
    # TODO: осторожно с broadcasting при делении на сумму строк
    raise NotImplementedError


def nll(P: torch.Tensor, words: list[str], stoi: dict[str, int]) -> float:
    """Средний negative log-likelihood по всем биграммам датасета."""
    # TODO
    raise NotImplementedError


def make_xy(words: list[str], stoi: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Пары (текущий символ, следующий символ) как два 1D тензора индексов (dtype long)."""
    # TODO
    raise NotImplementedError


def train_bigram_nn(
    xs: torch.Tensor, ys: torch.Tensor, vocab_size: int = 27,
    steps: int = 100, lr: float = 50.0, reg: float = 0.01, seed: int = 2147483647,
) -> tuple[torch.Tensor, float]:
    """Обучает W[V, V]: logits = one_hot(xs) @ W, softmax, NLL + reg * (W**2).mean().
    Возвращает (W, финальный loss без регуляризации)."""
    # TODO: gradient descent руками: forward, W.grad = None, backward, W.data -= lr * W.grad
    raise NotImplementedError


@torch.no_grad()
def sample(P: torch.Tensor, itos: dict[int, str], n: int = 5, seed: int = 2147483647) -> list[str]:
    """Генерирует n имён из матрицы вероятностей P."""
    # TODO: torch.multinomial, пока не выпадет '.'
    raise NotImplementedError
