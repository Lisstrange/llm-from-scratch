# 02 · makemore

Character-level language model на датасете имён: bigram через подсчёт → bigram как нейросеть → MLP (Bengio et al., 2003).

| Шаг | Лекция | Файл |
|---|---|---|
| 1. Bigram через подсчёт | [makemore, первая половина](https://www.youtube.com/watch?v=PaCmpygFfXo) | `data.py`, `bigram.py` (`count_bigrams`, `counts_to_probs`, `nll`) |
| 2. Bigram как нейросеть | [makemore, вторая половина](https://www.youtube.com/watch?v=PaCmpygFfXo) | `bigram.py` (`make_xy`, `train_bigram_nn`) |
| 3. MLP language model | [makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) | `mlp.py` |

Датасет `names.txt` (32 033 имени) уже лежит в папке.

## Порядок работы

1. Смотришь фрагмент, закрываешь видео, заполняешь TODO по памяти.
2. `uv run pytest 02-makemore -x` — тесты служат спецификацией.
3. Torch можно и нужно: здесь autograd уже не пишем руками.

## Критерии приёмки
- [ ] Bigram по частотам: NLL на всём датасете ≈ 2.454 (со сглаживанием +1)
- [ ] Bigram-нейросеть выходит на тот же loss (± 0.02 за 200 шагов)
- [ ] MLP: dev loss ниже bigram (ориентир ≈ 2.2), генерирует правдоподобные имена
- [ ] В `LOG.md` своими словами: почему one-hot @ W это то же самое, что строка из таблицы подсчётов
