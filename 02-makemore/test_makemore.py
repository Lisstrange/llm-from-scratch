"""Тесты-спецификация для makemore. Эталонные числа посчитаны на names.txt."""

import pytest
import torch

from bigram import count_bigrams, counts_to_probs, make_xy, nll, train_bigram_nn
from data import build_vocab, load_words
from mlp import MLP, build_dataset, split

N_WORDS = 32_033
N_BIGRAMS = 228_146  # sum(len(w) + 1)
COUNTS_NLL = 2.4544  # bigram по частотам, smoothing=1


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def vocab(words):
    return build_vocab(words)


# --- data ---

def test_load_words(words):
    assert len(words) == N_WORDS
    assert words[0] == "emma"


def test_vocab(vocab):
    stoi, itos = vocab
    assert len(stoi) == 27
    assert stoi["."] == 0 and stoi["a"] == 1 and stoi["z"] == 26
    assert all(itos[i] == c for c, i in stoi.items())


# --- шаг 1: bigram через подсчёт ---

def test_count_bigrams(words, vocab):
    N = count_bigrams(words, vocab[0])
    assert N.shape == (27, 27)
    assert N.sum().item() == N_BIGRAMS
    assert N[0].sum().item() == N_WORDS  # каждое имя начинается с '.'
    assert N[:, 0].sum().item() == N_WORDS  # и заканчивается '.'
    assert N[0, 0].item() == 0


def test_counts_to_probs(words, vocab):
    P = counts_to_probs(count_bigrams(words, vocab[0]))
    assert torch.allclose(P.sum(dim=1), torch.ones(27), atol=1e-5)
    assert (P > 0).all()  # сглаживание убирает нули


def test_counts_nll(words, vocab):
    stoi = vocab[0]
    P = counts_to_probs(count_bigrams(words, stoi), smoothing=1)
    assert nll(P, words, stoi) == pytest.approx(COUNTS_NLL, abs=1e-3)


# --- шаг 2: bigram как нейросеть ---

def test_make_xy(words, vocab):
    xs, ys = make_xy(words, vocab[0])
    assert xs.shape == ys.shape == (N_BIGRAMS,)
    assert xs.dtype == ys.dtype == torch.long
    assert xs[:5].tolist() == [0, 5, 13, 13, 1]  # . e m m a
    assert ys[:5].tolist() == [5, 13, 13, 1, 0]  # e m m a .


def test_bigram_nn_matches_counts(words, vocab):
    xs, ys = make_xy(words, vocab[0])
    W, loss = train_bigram_nn(xs, ys, steps=200)
    assert W.shape == (27, 27)
    assert loss == pytest.approx(COUNTS_NLL, abs=0.02)


# --- шаг 3: MLP ---

def test_build_dataset(words, vocab):
    X, Y = build_dataset(words[:1], vocab[0], block_size=3)  # "emma"
    assert X.tolist() == [[0, 0, 0], [0, 0, 5], [0, 5, 13], [5, 13, 13], [13, 13, 1]]
    assert Y.tolist() == [5, 13, 13, 1, 0]
    X, Y = build_dataset(words, vocab[0], block_size=3)
    assert X.shape == (N_BIGRAMS, 3) and Y.shape == (N_BIGRAMS,)


def test_split(words):
    tr, dev, te = split(words)
    assert len(tr) + len(dev) + len(te) == N_WORDS
    assert len(tr) == int(0.8 * N_WORDS) and len(dev) == int(0.9 * N_WORDS) - int(0.8 * N_WORDS)


def test_mlp_shapes_and_init_loss(words, vocab):
    X, Y = build_dataset(words[:100], vocab[0])
    model = MLP(block_size=3, emb_dim=10, hidden=200)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 27 * 10 + (30 * 200 + 200) + (200 * 27 + 27)
    logits = model(X)
    assert logits.shape == (X.shape[0], 27)
    assert all(p.requires_grad for p in model.parameters())
