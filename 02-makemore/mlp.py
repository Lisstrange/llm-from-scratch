"""MLP language model по Bengio et al., 2003: контекст из block_size символов -> следующий символ."""

import torch


def build_dataset(words: list[str], stoi: dict[str, int], block_size: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """X[n, block_size] — индексы контекста (слева дополнен нулями, т.е. '.'), Y[n] — следующий символ.
    На каждое имя приходится len(name) + 1 примеров."""
    # TODO
    raise NotImplementedError


def split(words: list[str], seed: int = 42) -> tuple[list[str], list[str], list[str]]:
    """Перемешать и разбить 80/10/10 на train/dev/test."""
    # TODO
    raise NotImplementedError


class MLP:
    """Embedding C[V, emb_dim] -> concat -> Linear + tanh (hidden) -> Linear -> logits[V]."""

    def __init__(self, vocab_size: int = 27, block_size: int = 3, emb_dim: int = 10, hidden: int = 200, seed: int = 2147483647):
        # TODO: C, W1, b1, W2, b2 с requires_grad=True
        raise NotImplementedError

    def parameters(self) -> list[torch.Tensor]:
        # TODO
        raise NotImplementedError

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        """X[B, block_size] -> logits[B, vocab_size]."""
        # TODO
        raise NotImplementedError


def train(model: MLP, Xtr: torch.Tensor, Ytr: torch.Tensor, steps: int = 200_000, batch_size: int = 32) -> list[float]:
    """Minibatch SGD с cross_entropy; lr 0.1, затем 0.01 во второй половине. Возвращает лог loss по шагам."""
    # TODO
    raise NotImplementedError


@torch.no_grad()
def evaluate(model: MLP, X: torch.Tensor, Y: torch.Tensor) -> float:
    # TODO: F.cross_entropy на всём сплите
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: загрузить данные, split, build_dataset, обучить, напечатать train/dev loss и 10 сгенерированных имён
    raise NotImplementedError
