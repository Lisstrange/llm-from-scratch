# llm-from-scratch

Путь от scalar autograd до собственной LLM-системы: pretraining → post-training (LoRA/DPO) → inference → agent harness.

## Прогресс

| # | Модуль | Статус | Ключевой результат |
|---|---|---|---|
| 01 | [micrograd](01-micrograd/) — scalar autograd + MLP | ⏸ отложен | ручной backprop разобран на бумаге |
| 02 | [makemore](02-makemore/) — bigram → MLP LM + эксперимент | 🟡 in progress | — |
| 03 | GPT — decoder-only transformer | ⚪ | — |
| 04 | BPE tokenizer, KV cache, sampling | ⚪ | — |

## Запуск

```bash
uv sync            # или: python -m venv .venv && pip install -e ".[dev]"
uv run pytest      # все тесты
```
