# ДЗ 4: DPO и GRPO для решения математических задач

**ФИО:** Морозов Кирилл Вадимович **Группа:** М05-512д

**Адаптеры:** [Скачать dpo.zip](https://github.com/kirillmor/mipt-hw04-dpo-grpo/releases/download/hw04/dpo.zip) · [Скачать grpo.zip](https://github.com/kirillmor/mipt-hw04-dpo-grpo/releases/download/hw04/grpo.zip)

На базе `Qwen/Qwen3.5-0.8B` обучены независимые LoRA-адаптеры для GSM8K.
Для каждого метода использованы одни и те же 80 задач и 320 генераций.
Для DPO удалось собрать 35 пар. В дополнительном запуске DPO коэффициент β увеличен с 0,1 до 0,5.

**Результаты:** на dev базовая модель и оба варианта DPO решили **124/300 (41,33%)**, GRPO — **125/300 (41,67%)**.
На единственной дополнительно засчитанной задаче база тоже вычислила верное число, но пропустила маркер `####`.
В обучении наблюдались нечисловые нормы градиента, особенно в абляции. Тестовые предсказания не получены.
Подробности и разбор пяти ошибок приведены в [report.md](report.md).

## Результаты экспериментов

- [Таблица экспериментов](experiments.csv) и [кривая награды GRPO](reward_curve.png)
- [Ответы четырёх моделей на dev](results/dev/) и [журналы обучения](results/logs/)

Для проверки сохранённых ответов достаточно Python и файла `data/dev.jsonl` из задания.

```bash
python score.py --pred results/dev/dev_answers_grpo.jsonl --ref data/dev.jsonl --base results/dev/dev_answers_base.jsonl
```

## Среда и установка

В Colab с T4 используйте предустановленный CUDA PyTorch. Поместите три исходных JSONL задания в data/ рядом со скриптами. Команды для bash выполняются в корне проекта.

```bash
python -m pip install -r requirements.txt
export HW_N=80 HW_DEV=300 HW_DIR=work
python run.py
```

По умолчанию тест пропущен. Для полного прогона с тестом используйте `HW_TEST=1 python run.py`. При повторном запуске используются готовые результаты в HW_DIR. Для другого эксперимента задайте новый каталог. После прерывания восстанавливаются последний отмеченный чекпоинт и готовые батчи генерации.

## Воспроизведение по шагам

После установки и команды `export` можно запустить отдельные этапы.

```bash
python run.py dev base
python run.py pairs base
python run.py train dpo
python run.py dev dpo
python run.py train grpo
python run.py dev grpo
python run.py train ablation
python run.py dev ablation
python -c "from report import package; package()"
```

При сокращении dev метрика считается на первых `HW_DEV` записях. Скрипт `report.py` формирует черновик отчёта в `work/submission`. Опубликованный отчёт в корне содержит ручную проверку примеров.

## Инференс с опубликованными адаптерами

Распакуйте архивы в каталоги `dpo/` и `grpo/` в корне проекта. В каждом каталоге должен лежать `adapter_config.json`. Используйте новый выходной файл для каждого сочетания входа и адаптера. Существующий файл продолжается по порядку id.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Для локально обученных адаптеров пути work/dpo и work/grpo. Кривая, таблица и отчёт формируются в work/submission. Время в CSV измеряет обучение без сбора пар и оценки. Для абляции указано число исходных генераций, повторно использованных без нового сэмплирования.
