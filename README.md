# ДЗ 4. Qwen3.5-0.8B на GSM8K

Морозов Кирилл Вадимович М05-512д

Адаптеры в [релизе hw04](../../releases/tag/hw04) в файлах [dpo.zip](../../releases/download/hw04/dpo.zip) и [grpo.zip](../../releases/download/hw04/grpo.zip). Распакуйте каждый в одноимённый каталог.

Результаты на полном dev приведены в [отчёте](report.md). Тестовые файлы не генерировались. Ограничения FP16 описаны в отчёте. При повторном запуске report.py создаёт автоматический черновик в work/submission, который требует ручной проверки.

## Запуск

В Colab с T4 используйте предустановленный CUDA PyTorch. Поместите три исходных JSONL задания в data/ рядом со скриптами. Команды для bash выполняются в корне проекта.

```bash
pip install -r requirements.txt
export HW_N=80 HW_DEV=300 HW_DIR=work
python run.py
```

По умолчанию тест пропущен. Для полного прогона с тестом используйте `HW_TEST=1 python run.py`. При повторном запуске используются готовые результаты в HW_DIR. Для другого эксперимента задайте новый каталог. После прерывания восстанавливаются последний отмеченный чекпоинт и готовые батчи генерации.

Отдельные шаги после export из предыдущего блока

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

В режиме сокращённого dev метрика считается на первых HW_DEV записях. Для полного dev возможна независимая проверка

```bash
python score.py --pred work/dev_answers_grpo.jsonl --ref data/dev.jsonl --base work/dev_answers_base.jsonl
```

## Инференс с опубликованными адаптерами

Используйте новый выходной файл для каждого сочетания входа и адаптера. Существующий файл продолжается по порядку id.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Для локально обученных адаптеров пути work/dpo и work/grpo. Кривая, таблица и отчёт формируются в work/submission. Время в CSV измеряет обучение без сбора пар и оценки. Для абляции указано число исходных генераций, повторно использованных без нового сэмплирования.
