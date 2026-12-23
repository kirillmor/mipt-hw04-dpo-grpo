import argparse
import json
import os
import random
import time
from pathlib import Path

from score import extract_answer, is_correct

MODEL = "Qwen/Qwen3.5-0.8B"
D = Path(os.getenv("HW_DIR", "work"))
N = int(os.getenv("HW_N", "80"))
DEV = int(os.getenv("HW_DEV", "300"))
BATCH = int(os.getenv("HW_BATCH", "16"))
SEED = 42


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    tmp.replace(path)


def subset(split):
    rows = read(f"data/{split}.jsonl")
    return random.Random(SEED).sample(rows, N) if split == "train" else rows[:DEV]


def load(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda()
    if str(adapter) != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    return model, tok


def prompt(tok, row):
    content = ("Solve the math problem briefly. Show the calculations. "
               "End with a separate line: #### <number>. No units on that line.\n"
               + row["question"])
    return tok.apply_chat_template([dict(role="user", content=content)],
                                   tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def generate(rows, path, adapter="none", sample=False):
    path = Path(path)
    out = read(path) if path.exists() else []
    if [r["id"] for r in out] != [r["id"] for r in rows[:len(out)]]:
        raise ValueError(f"Different input order in {path}")
    if len(out) == len(rows):
        return out
    import torch
    model, tok = load(adapter)
    model.eval()
    special = set(tok.all_special_ids)
    step = max(1, BATCH // 4) if sample else BATCH
    options = dict(do_sample=True, temperature=0.8, top_p=0.95,
                   num_return_sequences=4) if sample else dict(do_sample=False)
    for i in range(len(out), len(rows), step):
        batch = rows[i:i+step]
        enc = tok([prompt(tok, r) for r in batch], padding=True,
                  add_special_tokens=False, return_tensors="pt").to("cuda")
        if sample:
            torch.manual_seed(SEED + i)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            ids = model.generate(**enc, **options, max_new_tokens=256,
                                 num_beams=1, pad_token_id=tok.pad_token_id)
        ids = ids[:, enc.input_ids.shape[1]:].tolist()
        texts = tok.batch_decode(ids, skip_special_tokens=True)
        for j, r in enumerate(batch):
            if sample:
                out.append(dict(id=r["id"], prompt=prompt(tok, r),
                                samples=texts[4*j:4*j+4]))
            else:
                count = sum(t not in special for t in ids[j])
                out.append(dict(id=r["id"], text=texts[j],
                                answer=extract_answer(texts[j]), tokens=count))
        save(path, out)
        print(path.name, len(out), "/", len(rows), flush=True)
    return out


def collect():
    start = time.monotonic()
    rows = subset("train")
    samples = generate(rows, D/"samples.jsonl", sample=True)
    pairs = []
    for r, group in zip(rows, samples):
        good, bad = [], []
        for s in group["samples"]:
            (good if is_correct(s, r["answer"]) else bad).append(s)
        if good and bad:
            pairs.append(dict(prompt=group["prompt"], chosen=good[0], rejected=bad[0]))
    save(D/"pairs.jsonl", pairs)
    print("Pairs:", len(pairs), "elapsed minutes:", (time.monotonic()-start)/60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="none")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    generate(read(a.input), a.output, a.adapter)
