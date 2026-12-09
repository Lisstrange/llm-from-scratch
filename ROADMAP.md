# Roadmap: переход из DE/DS в LLM Engineering

*7 дек. 2026 г. · @Pavel*

> **Цель:** к апрелю 2027 выйти на собеседования на роль LLM / ML Engineer с фокусом на post-training и inference, с одним сквозным портфолио-проектом.

## Цель и рамки

| Параметр | Значение |
|---|---|
| Целевая роль | LLM / ML Engineer: fine-tuning, post-training, inference, agent harness |
| Бюджет | 1 ч/день, около 7 ч/нед, около 120 ч до апреля |
| Compute | Google Colab (бесплатный T4, при необходимости Colab Pro или аренда A100) |
| Старт собеседований | апрель 2027 (Q2) |

### Правила работы

- 6 дней практики по 1 часу, 1 день (воскресенье) на статью недели.
- Весь код в одном публичном GitHub-репо, коммит каждый день, даже маленький.
- После каждой сессии 2–3 строки в `LOG.md`: что сделал, что не понял. Это сырьё для write-up и ответов на собеседованиях.
- Код пишется руками, а не копируется из видео: сначала смотришь фрагмент, затем воспроизводишь по памяти.

## Roadmap до апреля 2027

Фазы 2 и 3 работают на один проект: small model, дообученная под tool calling, её сервинг и свой harness, всё измерено одним eval.

| Фаза | Артефакт в репо к концу фазы |
|---|---|
| **1. Фундамент** | GPT с нуля на PyTorch, обученный в Colab, плюс свой BPE tokenizer |
| **2. Post-training** | LoRA-адаптер под tool calling, DPO-версия, eval-скрипт с метриками до и после |
| **3. Inference** | Модель в vLLM или llama.cpp, замеры latency и throughput, минимальный harness без фреймворков |
| **4. Собеседования** | README с write-up проекта, заметки по ML system design |

## Неделя 1 (8–13 декабря): от autograd до языковой модели

К концу недели ты сам пишешь backprop и обучаешь character-level language model на MLP. Основа: лекции 1–3 курса [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) Андрея Карпатого ([код и ноутбуки](https://github.com/karpathy/nn-zero-to-hero)).

| Лекция | Видео |
|---|---|
| 1. micrograd | [The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0) |
| 2. makemore | [The spelled-out intro to language modeling](https://www.youtube.com/watch?v=PaCmpygFfXo) · [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) |
| 3. makemore Part 2 | [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) |

| День | Тема | Материал | Результат |
|---|---|---|---|
| Вт 8 дек | Setup + autograd, часть 1 | Создать репо, `LOG.md`, Colab; [лекция 1 (micrograd)](https://www.youtube.com/watch?v=VMj-3S1tku0) до класса `Value` и ручного backprop | `Value` с `+`, `*`, `tanh` и `backward()` |
| Ср 9 дек | Autograd, часть 2 | [Лекция 1](https://www.youtube.com/watch?v=VMj-3S1tku0): Neuron, MLP, training loop | MLP на micrograd обучается; градиенты совпадают с `torch.autograd` |
| Чт 10 дек | Bigram model через подсчёт | [Лекция 2 (makemore)](https://www.youtube.com/watch?v=PaCmpygFfXo), первая половина | Bigram по частотам, посчитан NLL на датасете имён |
| Пт 11 дек | Bigram model как нейросеть | [Лекция 2](https://www.youtube.com/watch?v=PaCmpygFfXo), вторая половина: one-hot, softmax, gradient descent | Нейросеть выходит на тот же loss, что и подсчёт |
| Сб 12 дек | MLP language model | [Лекция 3 (makemore Part 2: MLP)](https://www.youtube.com/watch?v=TCH_1BHY58I): embeddings, train/dev/test split, подбор learning rate | Dev loss ниже bigram, генерация имён |
| Вс 13 дек | 📄 Статья недели | [Bengio et al., 2003, *A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/v3/bengio03a.html) (на ней построена лекция 3) | Конспект на 1 страницу в репо |

> [!TIP]
> Если день не уложился в час, переноси хвост на следующий день, а не сокращай практику. Лекции 5–6 (Backprop Ninja, WaveNet) пропускаем: для твоей цели они не критичны.

## Неделя 2 (14–20 декабря): transformer с нуля

К концу недели у тебя свой decoder-only transformer на PyTorch, обученный в Colab на Tiny Shakespeare. Основа: [лекция 4](https://www.youtube.com/watch?v=P6sfmUTpUmc) (выборочно) и лекция 7, [*Let's build GPT*](https://www.youtube.com/watch?v=kCc8FmEb1nY). Датасет: [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).

| День | Тема | Материал | Результат |
|---|---|---|---|
| Пн 14 дек | Стабильность обучения | [Лекция 4](https://www.youtube.com/watch?v=P6sfmUTpUmc) (Activations & Gradients, BatchNorm): initialization, статистики активаций, нормализация. Смотреть на 1.5x | Заметка в `LOG.md`: зачем нужны init и LayerNorm |
| Вт 15 дек | Данные и baseline | Лекция 7: tokenization по символам, batching, bigram baseline | Bigram baseline на Tiny Shakespeare, зафиксирован val loss |
| Ср 16 дек | Self-attention | Лекция 7: weighted aggregation через матричное умножение, causal mask, одна attention head | Одна head работает, val loss ниже baseline |
| Чт 17 дек | Transformer block | Лекция 7: multi-head attention, feed-forward, residual connections, LayerNorm | Полный block, модель из нескольких block обучается |
| Пт 18 дек | Scale-up в Colab | Лекция 7: dropout, увеличение модели, обучение на T4 | Обученная модель генерирует текст, чекпоинт сохранён |
| Сб 19 дек | Закрепление | Без видео: нарисовать схему block своими словами, объяснить shapes тензоров на каждом шаге | README с описанием архитектуры и графиком loss |
| Вс 20 дек | 📄 Статья недели | [Vaswani et al., 2017, *Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | Конспект на 1 страницу: что из статьи ты уже реализовал, что нет |

> [!NOTE]
> Недели 3–5 (21 декабря – 10 января) закрывают фазу 1: [лекция 8 (BPE tokenizer)](https://www.youtube.com/watch?v=zduSFxRajkE), KV cache и стратегии sampling, статья про GPT-2. Детальную программу на них пришлю после недели 2, с поправкой на реальный темп.

## Чтение статей

Одна статья в неделю, всегда та, что связана с кодом этой недели. Так статья читается как описание того, что ты уже сделал руками.

**Метод трёх проходов** (S. Keshav, [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf)), укладывается в час:

1. **10 минут.** Abstract, introduction, заголовки разделов, conclusion, все рисунки. Итог: какую проблему решают и в чём главный вклад.
2. **35 минут.** Метод и эксперименты, без вывода формул. Внимание на baselines, метрики и ablations: что именно даёт прирост.
3. **15 минут.** Конспект по шаблону: проблема, идея в одном предложении, ключевой результат с цифрой, ограничения, что не понял.

Полный вывод формул на этом этапе не нужен. Возвращайся к нему только тогда, когда реализуешь метод в коде.

| Неделя | Статья | Зачем |
|---|---|---|
| 1 | [Bengio et al., 2003, *A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/v3/bengio03a.html) | Основа лекции 3, простая первая статья |
| 2 | [*Attention Is All You Need*, 2017](https://arxiv.org/abs/1706.03762) | Архитектура, которую ты пишешь на неделе 2 |
| 3–5 | [Radford et al., 2019, *Language Models are Unsupervised Multitask Learners* (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | Decoder-only LM, BPE, масштабирование |
| Фаза 2 | [LoRA, 2021](https://arxiv.org/abs/2106.09685) | Parameter-efficient fine-tuning |
| Фаза 2 | [QLoRA, 2023](https://arxiv.org/abs/2305.14314) | Fine-tuning на одной GPU через 4-bit quantization |
| Фаза 2 | [InstructGPT, 2022](https://arxiv.org/abs/2203.02155) | Классический post-training pipeline: SFT, reward model, RLHF |
| Фаза 2 | [DPO, 2023](https://arxiv.org/abs/2305.18290) | Preference optimization без отдельной reward model |
| Фаза 3 | [PagedAttention / vLLM, 2023](https://arxiv.org/abs/2309.06180) | Как устроено управление KV cache в inference-серверах |

> [!NOTE]
> Ссылки проверены 9 декабря 2026. Список для фаз 2–3 уточним, когда дойдём до них.

## Видеолекции по фазам

Лекции не добавляют часов, а заменяют часть практики внутри фазы: смотреть на 1.5x, сначала строки с приоритетом «основное». Курс Карпатого из недель 1–2 сюда не повторяется.

| Фаза | Курс | Что смотреть | Язык | Приоритет |
|---|---|---|---|---|
| 1. Фундамент | [girafe-ai, ml-course](https://github.com/girafe-ai/ml-course) (МФТИ, 2022) | Неделя 8: intro to DL, неделя 10: dropout и batchnorm, неделя 11: embeddings и seq2seq | RU | ⚪ по желанию, если Карпатый идёт слишком быстро |
| 1. Фундамент | [Stanford CS336, *Language Modeling from Scratch*](https://stanford-cs336.github.io/) ([плейлист 2025](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) | Лекции 1–3: tokenization, PyTorch и resource accounting, architectures и hyperparameters | EN | 🟢 основное, недели 3–5 |
| 2. Post-training | Stanford CS336 | Лекция 12: Evaluation; лекции 15–17: Alignment (SFT, RLHF, RL) | EN | 🟢 основное |
| 2. Post-training | [MIT 6.5940 (Han Lab), *Efficient ML*](https://hanlab.mit.edu/courses/2024-fall-65940) | Лекция 14: LLM Post Training, включая LoRA и QLoRA | EN | 🟢 основное |
| 2. Post-training | [Berkeley Agentic AI MOOC, осень 2025](https://agenticai-learning.org/f25) | Post-Training Verifiable Agents (Jiantao Jiao, NVIDIA); Challenges and Lessons from Training Agentic Models (Weizhu Chen, Microsoft) | EN | ⚪ по желанию |
| 3. Inference | MIT 6.5940 | Лекции 5–6: Quantization (часть I, часть II); лекция 13: Efficient LLM Deployment | EN | 🟢 основное |
| 3. Inference | Stanford CS336 | Лекция 10: Inference; лекции 5–6: GPUs, kernels и Triton | EN | 🟢 основное: 10, ⚪ по желанию: 5–6 |
| 3. Harness | Berkeley Agentic AI MOOC | LLM Agents Overview (Yann Dubois, OpenAI); Agent Evaluation; Practical Lessons from Deploying Real-World AI Agents (Clay Bavor, Sierra) | EN | 🟢 основное |

> [!NOTE]
> У girafe-ai есть также курсы natural-language-processing и reinforcement-learning (основы RL для RLHF). Их программу проверить не удалось: GitHub ограничил число запросов. Если курс NLP покрывает transformers и LLM, он заменит часть CS336 на русском.

## Setup и критерии готовности

На setup уходит первые 15 минут 8 декабря.

- [ ] Публичный GitHub-репо со структурой `01-micrograd/`, `02-makemore/`, `03-gpt/`, `papers/`, `LOG.md`
- [ ] Google Colab с GPU runtime (T4) и подключённым Google Drive для чекпоинтов
- [ ] Локально: Python 3.11+, uv или venv, torch (CPU достаточно для недели 1)

**Фаза 1 считается закрытой (к 10 января)**, если ты без подсказок можешь:

- [ ] Реализовать scaled dot-product attention с causal mask и назвать shape каждого тензора
- [ ] Объяснить, зачем нужны residual connections, LayerNorm и деление на √d_k
- [ ] Объяснить, как работает BPE и почему токенизация влияет на качество и стоимость
- [ ] Объяснить, что такое KV cache и почему он ускоряет генерацию
- [ ] Показать в репо обученную модель, график loss и 3 конспекта статей

## Источники

- [*Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html): список лекций и длительности, проверено 7 декабря 2026
- [Unsloth Notebooks](https://github.com/unslothai/notebooks): Colab-ноутбуки для fine-tuning в фазе 2
- [girafe-ai на GitHub](https://github.com/girafe-ai) и [ml-course](https://github.com/girafe-ai/ml-course): список курсов и видео, проверено 7 декабря 2026
- [Stanford CS336](https://stanford-cs336.github.io/): текущий запуск весна 2026, ссылка на плейлист; программа лекций по весне 2025
- [MIT 6.5940, осень 2024](https://hanlab.mit.edu/courses/2024-fall-65940): ссылки на видео; осень 2026 с теми же темами по LLM
- [Berkeley Agentic AI MOOC, осень 2025](https://agenticai-learning.org/f25): расписание и записи
