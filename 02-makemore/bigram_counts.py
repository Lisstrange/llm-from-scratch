"""Bigram character-level LM через подсчёт частот.

Запуск: uv run python 02-makemore/bigram_counts.py
"""

from pathlib import Path

import torch

DATA = Path(__file__).parent / "names.txt"
SEED = 2147483647


def load_words() -> list[str]:
    return DATA.read_text().splitlines()


def build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    # TODO: stoi / itos; '.' — индекс 0, буквы a..z — 1..26
    raise NotImplementedError


def count_bigrams(words: list[str], stoi: dict[str, int]) -> torch.Tensor:
    # TODO: N[i, j] = сколько раз символ j шёл после i; каждое имя оборачивается в '.' с обеих сторон
    raise NotImplementedError


def to_probs(N: torch.Tensor, smoothing: int = 1) -> torch.Tensor:
    # TODO: P[i] = распределение следующего символа. Проверь broadcasting: keepdim=True — почему важен?
    raise NotImplementedError


def sample(P: torch.Tensor, itos: dict[int, str], n: int, g: torch.Generator) -> list[str]:
    # TODO: начиная с '.', сэмплировать torch.multinomial до возврата в '.'
    raise NotImplementedError


def avg_nll(P: torch.Tensor, words: list[str], stoi: dict[str, int]) -> float:
    # TODO: векторно: собрать тензоры индексов xs, ys, затем -P[xs, ys].log().mean()
    raise NotImplementedError


if __name__ == "__main__":
    words = load_words()
    stoi, itos = build_vocab(words)
    N = count_bigrams(words, stoi)
    P = to_probs(N)
    g = torch.Generator().manual_seed(SEED)
    print("\n".join(sample(P, itos, 10, g)))
    print(f"avg NLL: {avg_nll(P, words, stoi):.4f}")  # ожидание ≈ 2.45
