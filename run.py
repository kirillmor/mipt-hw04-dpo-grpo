"""Launch each GPU stage in a fresh process so CUDA memory is released."""
import os
import subprocess
import sys
import time
from predict import D, DEV, N, collect, generate, read, save, subset
from report import package


def stage(task, name):
    if task == "pairs":
        collect()
    elif task == "train":
        from train import train
        train(name)
    else:
        rows = subset("dev") if task == "dev" else read("data/test_inputs.jsonl")
        generate(rows, D/f"{task}_answers_{name}.jsonl",
                 "none" if name == "base" else D/name)


def run():
    assert 0 < N <= 1000 and N % 2 == 0 and 0 < DEV <= 300
    D.mkdir(parents=True, exist_ok=True)
    config = [dict(n=N, dev=DEV, seed=42)]
    if (D/"config.json").exists() and read(D/"config.json") != config:
        raise ValueError("Choose a new HW_DIR for changed settings")
    save(D/"config.json", config)
    steps = [("dev","base"), ("pairs","base"), ("train","dpo"),
             ("dev","dpo"), ("train","grpo"), ("dev","grpo")]
    if os.getenv("HW_ABLATION","1") == "1":
        steps += [("train","ablation"), ("dev","ablation")]
    if os.getenv("HW_TEST") == "1":
        steps += [("test",name) for name in ("base","dpo","grpo")]
    failures = []
    for task, name in steps:
        if task in ("dev","test") and name != "base" and not (D/name/"done.json").exists():
            continue
        if task=="train" and name!="grpo" and not (D/"pairs.jsonl").exists():
            continue
        if name=="ablation" and not (D/"dpo"/"done.json").exists():
            continue
        print(f"\n===== {task} {name} =====",flush=True)
        started = time.monotonic()
        cmd = [sys.executable,"-u","run.py",task,name]
        result = subprocess.run(cmd)
        if result.returncode == 42 and task != "train":
            print("Повтор с меньшим батчем", flush=True)
            result = subprocess.run(cmd, env=dict(os.environ, HW_BATCH="4"))
        if result.returncode:
            failures.append((task,name))
            if task=="dev" and name=="base":
                break
        else:
            print(f"{(time.monotonic()-started)/60:.1f} min",flush=True)
            package()
            print((D/"submission"/"experiments.csv").read_text(),flush=True)
    print("Drive:", D, flush=True)
    if failures:
        raise RuntimeError(f"Failed stages {failures}. See first traceback above.")


if __name__ == "__main__":
    if len(sys.argv)>1:
        try:
            stage(*sys.argv[1:])
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                print(err, flush=True)
                sys.exit(42)
            raise
    else:
        run()
