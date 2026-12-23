import csv
import operator
import os
import re
import shutil
import zipfile
from statistics import mean
from predict import D, DEV, N, Path, read, subset, extract_answer
from score import score, compare, same_number

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
EQ = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*([+*/-])\s*(\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)(?![\d.]*\d|\s*[+*/-]\s*\d)")


def diagnose(row, ref):
    body = row["text"].split("####")[0].replace(",", "").replace("×", "*").replace("÷", "/")
    for m in EQ.finditer(body):
        a, op, b, result = m.groups()
        if op == "/" and float(b) == 0:
            continue
        x = OPS[op](float(a), float(b))
        if not same_number(x, result):
            return 0, f"Возможная арифметическая ошибка в «{m[0]}». Для этих операндов получается {x:g}. Проверить контекст и округление."
    if row["answer"] is None:
        return 2, "Парсер не нашёл число после ####. " + (
            "Достигнут лимит генерации." if row["tokens"] >= 256 else "Проверить итоговую строку.")
    expected = re.findall(r"<<([^>]+)>>", ref["solution"])
    return 1, "Проверить выбор операций и понимание условия. Эталонные вычисления " + ", ".join(expected)[:180]


def package():
    D.mkdir(parents=True, exist_ok=True)
    pub = D/"submission"
    pub.mkdir(exist_ok=True)
    for f in ["predict.py", "train.py", "run.py", "report.py", "score.py", "requirements.txt", "README.md"]:
        shutil.copyfile(f, pub/f)
    readme = (pub/"README.md").read_text(encoding="utf8")
    (pub/"README.md").write_text(readme.replace("ИМЯ И ГРУППА", os.getenv("HW_AUTHOR") or "ИМЯ И ГРУППА")
        .replace("HW_N=80 HW_DEV=300", f"HW_N={N} HW_DEV={DEV}"), encoding="utf8")
    refs = subset("dev")
    lines = ["# DPO и GRPO на GSM8K", "",
        f"Использованы Qwen3.5-0.8B, seed 42, случайные {N} задач train и первые {DEV} задач dev. "
        "Генерация на dev жадная, до 256 новых токенов. Метрика из score.py. Длина учитывает только новые токены без специальных.",
        "", "## Методика", "",
        "Независимые LoRA на q_proj и v_proj, r=8, α=16, LR 5e-6, FP16. "
        "DPO использует первую правильную и первую ошибочную генерации из каждой смешанной группы, β=0.1, эпоха одна, батч 4 пары. "
        "Для абляции β=0.5 с теми же парами. GRPO получает 1 за правильное число после #### и 0 иначе, β=0, 8 генераций на шаг. "
        "В обоих методах по четыре ответа на задачу, температура 0.8, top_p 0.95. "
        "Равенство бюджета относится к числу генераций. Затраты времени и количество токенов могут различаться.",
        "", "## Результаты", "", "|Модель|Генерации|Мин обучения|Accuracy|Токены|Формат|",
        "|---|---:|---:|---:|---:|---:|"]
    notes, cases, metrics = [], [], {}
    with (pub/"experiments.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("name method generations train_minutes dev_accuracy mean_answer_tokens".split())
        for name in ["base", "dpo", "grpo", "ablation"]:
            path = D/f"dev_answers_{name}.jsonl"
            info = D/name/"done.json"
            if name != "base" and not info.exists():
                continue
            minutes = 0
            if info.exists():
                m = read(info)[0]
                minutes = round(m["minutes"], 2)
                notes.append(f'{name} — {m["steps"]} шагов, {m["gpu"]}, пик выделенной памяти PyTorch {m["peak_gb"]:.2f} ГиБ.'
                             + (" Время только после восстановления." if m["resumed"] else ""))
                shutil.copyfile(D/f"{name}_log.jsonl", pub/f"{name}_log.jsonl")
                if name != "ablation":
                    shutil.make_archive(str(D/name), "zip", D/name)
            pred = read(path) if path.exists() else []
            budget = 0 if name == "base" else 4*N
            result = score(pred, refs)
            ready = not any(result[k] for k in ("missing","duplicates","extra_ids","field_mismatch"))
            acc = result["accuracy"] if ready else ""
            length = round(mean(r["tokens"] for r in pred), 2) if ready else ""
            writer.writerow([name, "DPO" if name=="ablation" else name, budget, minutes, acc, length])
            if not ready:
                continue
            shutil.copyfile(path, pub/path.name)
            metrics[name] = result
            lines.append(f'|{name}|{budget}|{minutes}|{acc:.2%}|{length}|{result["answer_share"]:.2%}|')
            if name != "base" and "base" in metrics:
                c = compare(result, metrics["base"])
                notes.append(f'{name} относительно базы — исправлено {c["only_new"]}, испорчено {c["only_base"]}, Макнемар p={c["p_value"]:.4g}.')
            short = [r for r in pred if result["correct"][r["id"]] and
                     not re.search(r"\d.*[+*/×÷=-]", r["text"].split("####")[0], re.S)]
            multi = sum(r["text"].count("####") > 1 for r in pred)
            notes.append(f"{name} — правильных без явной записи вычислений до маркера {len(short)}, ответов с несколькими маркерами {multi}.")
            for r, ref in zip(pred, refs):
                if not result["correct"][r["id"]]:
                    priority, comment = diagnose(r, ref)
                    cases.append((priority, name, r, ref, comment))
    if (D/"pairs.jsonl").exists():
        notes.append(f'Получено {len(read(D/"pairs.jsonl"))} пар из {N} групп. Абляция повторно использует бюджет DPO.')
    for a,b in [("grpo","dpo"),("ablation","dpo")]:
        if a in metrics and b in metrics:
            delta = metrics[a]["accuracy"]-metrics[b]["accuracy"]
            notes.append(f"Разность точностей {a} минус {b} составляет {100*delta:+.2f} п.п.")
    if (pub/"grpo_log.jsonl").exists():
        import matplotlib.pyplot as plt
        points = [(r["step"],r["reward"]) for r in read(pub/"grpo_log.jsonl") if "reward" in r]
        if points:
            plt.figure(figsize=(8,4))
            plt.plot(*zip(*points), marker=".", color="#007d78")
            plt.xlabel("GRPO step")
            plt.ylabel("Mean reward")
            plt.ylim(-.03,1.03)
            plt.grid(alpha=.25)
            plt.tight_layout()
            plt.savefig(pub/"reward_curve.png")
            plt.close()
            notes.append("![Награда GRPO](reward_curve.png)")
    lines += ["", *[n+"\n" for n in notes],
              "Минуты учитывают вызов train(), без предварительного сбора пар. Один seed и малая выборка ограничивают выводы о превосходстве методов. "
              "Проверка на взлом награды эвристическая. Отсутствие знаков операций само по себе не доказывает угадывание.",
              "", "## Пять ошибок (проверить вручную)", ""]
    seen, private = set(), []
    for _, name, r, ref, comment in sorted(cases, key=lambda x:x[0]):
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        lines.append(f'{len(seen)}. {name}, {r["id"]}. Получено {r["answer"]}, ожидается {ref["answer"]}. {comment}')
        private.append("\n\n".join([lines[-1],ref["question"],r["text"],ref["solution"]]))
        if len(seen)==5:
            break
    (D/"review.txt").write_text("\n\n-----------------\n".join(private), encoding="utf8")
    lines += ["", "## Помощь ИИ", "", "Codex помог с планированием, программированием, автоматической обработкой результатов и черновиком отчёта."]
    (pub/"report.md").write_text("\n".join(lines), encoding="utf8")
    for name in ("base","dpo","grpo"):
        path = D/f"test_answers_{name}.jsonl"
        if path.exists() and len(read(path)) == 1319:
            shutil.copyfile(path,pub/path.name)
    tmp = shutil.make_archive(str(D/"next"), "zip", pub)
    Path(tmp).replace(D/"submission.zip")
    with zipfile.ZipFile(D/"review.zip","w",zipfile.ZIP_DEFLATED) as z:
        for path in [D/"review.txt",D/"submission.zip",pub/"report.md",pub/"experiments.csv",pub/"reward_curve.png"]:
            if path.exists():
                z.write(path,path.name)
