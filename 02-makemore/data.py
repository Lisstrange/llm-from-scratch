"""Загрузка имён и словарь символов."""

from pathlib import Path

NAMES_PATH = Path(__file__).parent / "names.txt"
SPECIAL = "."  # маркер начала и конца имени, индекс 0


def load_words(path: Path = NAMES_PATH) -> list[str]:
    # TODO: список имён, по одному на строку, без пустых строк
    raise NotImplementedError


def build_vocab(words: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Возвращает (stoi, itos). '.' -> 0, буквы a..z -> 1..26 по алфавиту."""
    # TODO
    raise NotImplementedError
