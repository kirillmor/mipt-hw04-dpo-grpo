import sys
import time
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer
from predict import D, N, SEED, load, prompt, read, save, subset, is_correct


def reward(completions, answer, **kwargs):
    return [float(is_correct(c, a)) for c, a in zip(completions, answer)]


class MarkComplete(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        from pathlib import Path
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if folder.is_dir():
            (folder/"complete").touch()


def train(name):
    if (D/name/"done.json").exists():
        return
    model, tok = load()
    folder = D/"checkpoints"/name
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                      task_type="CAUSAL_LM")
    common = dict(output_dir=str(folder), seed=SEED, learning_rate=5e-6,
                  fp16=True, bf16=False, logging_steps=1, save_total_limit=2,
                  report_to="none", gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False},
                  num_train_epochs=1, gradient_accumulation_steps=1,
                  dataloader_num_workers=0)
    init = dict(model=model, processing_class=tok, peft_config=lora,
                callbacks=[MarkComplete()])
    if name == "grpo":
        data = Dataset.from_list([dict(prompt=prompt(tok, r), answer=str(r["answer"]))
                                  for r in subset("train")])
        args = GRPOConfig(**common, beta=0., num_generations=4,
                          max_completion_length=256, max_steps=N//2,
                          temperature=0.8, top_p=0.95,
                          per_device_train_batch_size=8, save_steps=5)
        trainer = GRPOTrainer(**init, args=args, train_dataset=data, reward_funcs=reward)
    else:
        pairs = read(D/"pairs.jsonl")
        if not pairs:
            raise RuntimeError("No mixed groups in DPO samples")
        args = DPOConfig(**common, beta=0.5 if name == "ablation" else 0.1,
                         per_device_train_batch_size=4, save_steps=4, max_length=1024)
        trainer = DPOTrainer(**init, args=args, train_dataset=Dataset.from_list(pairs))
    checkpoints = [p.parent for p in folder.glob("checkpoint-*/complete")]
    last = max(checkpoints, key=lambda p: int(p.name.split("-")[-1]), default=None)
    start = time.monotonic()
    trainer.train(resume_from_checkpoint=str(last) if last else None)
    elapsed = time.monotonic()-start
    trainer.save_model(str(D/name))
    save(D/f"{name}_log.jsonl", trainer.state.log_history)
    save(D/name/"done.json", [dict(minutes=elapsed/60, resumed=bool(last),
         gpu=torch.cuda.get_device_name(), peak_gb=torch.cuda.max_memory_allocated()/2**30,
         steps=trainer.state.global_step)])


if __name__ == "__main__":
    train(sys.argv[1])
