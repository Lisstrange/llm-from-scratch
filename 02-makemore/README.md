# 02 · makemore

Character-level language model на датасете имён: bigram (подсчёт) → bigram (нейросеть) → MLP (Bengio 2003).
Лекции: Karpathy, «Building makemore» (лекция 2) и «makemore Part 2: MLP» (лекция 3).

## Данные

```bash
curl -L -o 02-makemore/names.txt https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
```
(`names.txt` в `.gitignore` не попадает — 32K имён, ~230 KB, можно коммитить.)

## Шаги и критерии приёмки

### 1. `bigram_counts.py` — bigram через подсчёт (лекция 2, первая половина)
- [ ] Матрица `N[27, 27]` (26 букв + спецтокен `.` для начала/конца), heatmap сохранён в `bigram_counts.png`
- [ ] Генерация 10 имён через `torch.multinomial` с фиксированным `torch.Generator().manual_seed(...)`
- [ ] Average NLL по всему датасету ≈ 2.45, посчитан **векторно** (без python-цикла по биграммам)
- [ ] Model smoothing (`N + 1`): в `LOG.md` — зачем он нужен, что будет с NLL на биграмме, которой нет в данных

### 2. `bigram_nn.py` — та же модель как нейросеть (лекция 2, вторая половина)
- [ ] one-hot → `W[27, 27]` → softmax → NLL, gradient descent руками (без `torch.optim`)
- [ ] Loss сходится к ≈ 2.45–2.48
- [ ] `LOG.md`: почему `W.exp()` после обучения ≈ `N` (нормированные counts) и чему соответствует L2-регуляризация `W` в терминах подсчёта
- [ ] Задача 9: вывод ∂L/∂z = softmax(z) − onehot(y) в `derivation.md` + проверка `allclose` с `torch.autograd`

### 3. `mlp.py` — MLP LM (лекция 3) + эксперимент
- [ ] train/dev/test 80/10/10, dev loss < 2.2
- [ ] Эксперимент: гипотеза → 2 конфигурации × 2 seed → таблица → вывод (разница vs разброс seed)
