# llm-from-scratch

Путь от scalar autograd до собственной LLM-системы: pretraining → post-training (LoRA/DPO) → inference → agent harness.

## Прогресс

| # | Модуль | Статус | Ключевой результат |
|---|---|---|---|
| 01 | [micrograd](01-micrograd/) — scalar autograd + MLP | 🟡 in progress | — |
| 02 | makemore — bigram → MLP LM + эксперимент | ⚪ | — |
| 03 | GPT — decoder-only transformer | ⚪ | — |
| 04 | BPE tokenizer, KV cache, sampling | ⚪ | — |

## Запуск

```bash
uv sync            # или: python -m venv .venv && pip install -e ".[dev]"
uv run pytest      # все тесты
```
