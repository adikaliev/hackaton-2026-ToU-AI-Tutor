"""Дообучение Qwen3.5-0.8B (LoRA) для репетитора, оценка на GPU и сборка GGUF.

Запускается из Kaggle-ноутбука kaggle/tutor_train.ipynb, из корня репозитория:
    python kaggle/train_lora.py --run full --model-dir <папка модели HF>
    python kaggle/train_lora.py --run heldout --hold-out --model-dir <...>

Что делает:
1. Строит обучающие примеры тем же кодом, что и сервис (app/prompting.py): промпт —
   шаблон чата модели с enable_thinking=False, цель — строки ответа и <|im_end|>.
   Ошибка считается только по токенам цели.
2. Учит LoRA-адаптер на всех линейных слоях блоков (внимание, линейное внимание, MLP).
   Веса модели — fp32, вычисления — fp16 (у T4 нет bf16).
3. После каждой эпохи считает ошибку на отложенных записях и генерирует ответы на
   data/check.csv (и на отложенных темах), проверяя их тем же кодом, что и сервис:
   формат, язык, утечка ответа; плюс близость к эталону (chrF).
4. Вливает адаптер в исходный чекпойнт (остальные тензоры не трогает) и конвертирует
   его llama.cpp в GGUF.

data/check.csv в обучение не попадает никогда: только в оценку.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import os

# память GPU дробится из-за пачек разной длины; так её меньше теряется
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.prompting import build_messages, language_of, student_is_right, target_text  # noqa: E402
from app.tutor import check_output  # noqa: E402

# Девять тем, отложенных для измерения обобщения на новые темы (выбраны один раз
# случайно с зерном 2026; см. README). Сдаваемая модель учится на всех темах.
HELD_OUT_TOPICS = {
    "интегрирование по частям", "определённый интеграл степенной функции",
    "сумма геометрической прогрессии", "дальность полёта тела, брошенного под углом",
    "уравнение Менделеева — Клапейрона", "законы Фарадея", "разбавление растворов",
    "таблица истинности с импликацией", "число обменов в сортировке пузырьком",
}
# Линейные слои блоков: полное внимание (6 слоёв), линейное внимание (18), MLP (24)
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                "out_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- данные

def prompt_ids(tok, row: dict) -> list[int]:
    text = tok.apply_chat_template(build_messages(row), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def encode(tok, row: dict, end_id: int) -> tuple[list[int], list[int]]:
    target = tok(target_text(row) + END, add_special_tokens=False)["input_ids"]
    assert target[-1] == end_id, "цель должна кончаться токеном <|im_end|>"
    return prompt_ids(tok, row), target


def batches(examples: list, size: int, rng: random.Random | None):
    order = list(range(len(examples)))
    if rng:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        yield [examples[j] for j in order[i:i + size]]


def collate(batch: list, pad_id: int, device) -> tuple[torch.Tensor, ...]:
    length = max(len(p) + len(t) for p, t in batch)
    ids = torch.full((len(batch), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.long)
    labels = torch.full((len(batch), length), -100, dtype=torch.long)
    for i, (p, t) in enumerate(batch):  # дополнение справа: на прошлые позиции не влияет
        n = len(p) + len(t)
        ids[i, :n] = torch.tensor(p + t)
        mask[i, :n] = 1
        labels[i, len(p):n] = torch.tensor(t)
    return ids.to(device), mask.to(device), labels.to(device)


def target_loss(model, ids, mask, labels) -> tuple[torch.Tensor, int]:
    """Ошибка только по токенам цели. Логиты считаем лишь на этих позициях:
    словарь — 248 тыс. токенов, логиты всех позиций заняли бы гигабайты."""
    hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, :-1]
    gold = labels[:, 1:]
    keep = gold != -100
    logits = model.lm_head(hidden[keep]).float()
    return F.cross_entropy(logits, gold[keep]), int(keep.sum())


@torch.no_grad()
def eval_loss(model, examples, pad_id, device, size=8) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in batches(examples, size, None):
        with torch.autocast("cuda", dtype=torch.float16):
            loss, n = target_loss(model, *collate(batch, pad_id, device))
        total += float(loss) * n
        count += n
    model.train()
    return total / max(count, 1)


# ---------------------------------------------------------------- генерация и метрики

def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF (символьные n-граммы без пробелов), 0–100."""
    hyp, ref = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    precisions, recalls = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        match = sum((h & r).values())
        precisions.append(match / sum(h.values()))
        recalls.append(match / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = statistics.mean(precisions), statistics.mean(recalls)
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def masked(text: str) -> str:
    return re.sub(r"\d+([.,]\d+)?", "N", text.lower()).strip()


@torch.no_grad()
def generate(model, tok, rows, device, eos_ids, max_new=240, size=16) -> list[tuple[str, str, int]]:
    """Жадная генерация пачками (дополнение слева). Возвращает (текст, причина конца, токены)."""
    model.eval()
    tok.padding_side = "left"
    order = sorted(range(len(rows)), key=lambda i: len(prompt_ids(tok, rows[i])))
    out_by_index = {}
    for start in range(0, len(order), size):
        chunk = order[start:start + size]
        texts = [tok.apply_chat_template(build_messages(rows[i]), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
                 for i in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                                 eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        for row_index, seq in zip(chunk, gen[:, enc["input_ids"].shape[1]:].tolist()):
            ended = [k for k, t in enumerate(seq) if t in eos_ids]
            n = ended[0] + 1 if ended else len(seq)
            text = tok.decode(seq[:n], skip_special_tokens=True)
            out_by_index[row_index] = (text, "stop" if ended else "length", n)
    tok.padding_side = "right"
    model.train()
    return [out_by_index[i] for i in range(len(rows))]


def score(rows, outputs) -> tuple[dict, list[dict]]:
    samples, problems = [], Counter()
    for row, (text, reason, n_tokens) in zip(rows, outputs):
        checked = check_output(text, row, reason)
        problems.update(checked.problems)
        reference = target_text(row)
        first = text.strip().splitlines()[0] if text.strip() else ""
        samples.append({
            "id": row.get("id"), "language": language_of(row), "right": student_is_right(row),
            "topic": row.get("topic"), "tokens": n_tokens, "problems": checked.problems,
            "chrf": round(chrf(text, reference), 1),
            "diagnosis_match": masked(first) == masked(row["ref_diagnosis"]),
            "output": text, "reference": reference})
    n = max(len(samples), 1)

    def mean_of(key, subset=None):
        values = [s[key] for s in (subset if subset is not None else samples)]
        return round(statistics.mean(values), 2) if values else None

    metrics = {
        "rows": len(samples),
        "clean": round(sum(not s["problems"] for s in samples) / n, 3),
        "problems": dict(problems),
        "chrf": mean_of("chrf"),
        "chrf_kk": mean_of("chrf", [s for s in samples if s["language"] == "kk"]),
        "chrf_ru": mean_of("chrf", [s for s in samples if s["language"] == "ru"]),
        "diagnosis_match": round(sum(s["diagnosis_match"] for s in samples) / n, 3),
        "tokens_mean": mean_of("tokens"),
        "tokens_kk": mean_of("tokens", [s for s in samples if s["language"] == "kk"]),
        "tokens_ru": mean_of("tokens", [s for s in samples if s["language"] == "ru"]),
    }
    return metrics, samples


# ---------------------------------------------------------------- слияние и GGUF

def checkpoint_key(module_name: str) -> str:
    """Имя слоя в модели с адаптером -> имя веса в исходном чекпойнте
    (base_model.model.model.layers.N.x -> model.language_model.layers.N.x.weight)."""
    key = module_name.split("base_model.model.", 1)[1]
    return "model.language_model." + key[len("model."):] + ".weight"


def lora_modules(peft_model):
    from peft.tuners.lora import LoraLayer

    for name, module in peft_model.named_modules():
        if isinstance(module, LoraLayer) and "default" in getattr(module, "lora_A", {}):
            yield name, module


def checkpoint_shapes(model_dir: Path) -> dict[str, tuple]:
    from safetensors import safe_open

    shapes = {}
    for shard in model_dir.glob("*.safetensors"):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():
                shapes[key] = tuple(f.get_slice(key).get_shape())
    return shapes


def merge_into_checkpoint(peft_model, model_dir: Path, merged_dir: Path) -> int:
    """Прибавляет B·A·scale к весам исходного чекпойнта. Остальные тензоры (зрение, MTP)
    и config.json остаются как есть: конвертер llama.cpp видит тот же формат, что у базовой
    модели (он проверен). Влитые веса пишем в fp32, чтобы не округлять дважды."""
    from safetensors.torch import load_file, save_file

    deltas = {}
    for name, module in lora_modules(peft_model):
        a = module.lora_A["default"].weight.detach().float()
        b = module.lora_B["default"].weight.detach().float()
        deltas[checkpoint_key(name)] = (b @ a * module.scaling["default"]).cpu()
    merged_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for shard in sorted(model_dir.glob("*.safetensors")):
        tensors = load_file(str(shard))
        for key in list(tensors):
            if key in deltas:
                delta = deltas.pop(key)
                assert tensors[key].shape == delta.shape, key
                tensors[key] = (tensors[key].float() + delta).contiguous()
                count += 1
        save_file(tensors, str(merged_dir / shard.name), metadata={"format": "pt"})
    assert not deltas, f"не нашлись в чекпойнте: {list(deltas)[:5]}"
    for item in model_dir.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, merged_dir / item.name)
    return count


def convert(llama_dir: Path, merged_dir: Path, target: Path, outtype: str) -> dict:
    start = time.time()
    proc = subprocess.run(
        [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir),
         "--outfile", str(target), "--outtype", outtype, "--no-mtp"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log(proc.stdout[-1500:])
    return {"ok": proc.returncode == 0, "seconds": round(time.time() - start),
            "size_mb": round(target.stat().st_size / 1e6, 1) if target.exists() else None}


# ---------------------------------------------------------------- главное

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", default=Path("/kaggle/working"), type=Path)
    ap.add_argument("--tmp", default=Path("/kaggle/tmp"), type=Path)
    ap.add_argument("--llama-dir", default=None, type=Path)
    ap.add_argument("--hold-out", action="store_true", help="убрать 9 тем из обучения")
    ap.add_argument("--synth", action="store_true", help="добавить data/synth.csv")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-rows", type=int, default=100, help="сколько отложенных записей генерировать")
    ap.add_argument("--gguf", default="q8_0,f16", help="типы GGUF через запятую или none")
    ap.add_argument("--max-new", type=int, default=240)
    ap.add_argument("--limit", type=int, default=0, help="пробный прогон: столько записей обучения")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = args.out / args.run
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    report: dict = {"run": args.run, "args": {k: str(v) for k, v in vars(args).items()},
                    "gpu": torch.cuda.get_device_name(0), "epochs": []}

    def save_report():
        (out / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                          encoding="utf-8")

    # данные
    rows = read_csv(ROOT / "data" / "train.csv")
    if args.synth and (ROOT / "data" / "synth.csv").exists():
        synth = read_csv(ROOT / "data" / "synth.csv")
        report["synth_rows"] = len(synth)
        rows += synth
    held = [r for r in rows if r.get("topic") in HELD_OUT_TOPICS] if args.hold_out else []
    train_rows = [r for r in rows if not (args.hold_out and r.get("topic") in HELD_OUT_TOPICS)]
    check_rows = read_csv(ROOT / "data" / "check.csv")
    if args.limit:  # пробный прогон всех шагов на малых данных
        train_rows, held, check_rows = train_rows[:args.limit], held[:8], check_rows[:8]
    rng = random.Random(args.seed)
    held_gen = rng.sample(held, min(args.eval_rows, len(held))) if held else []
    report.update(train_rows=len(train_rows), held_rows=len(held), check_rows=len(check_rows))

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    end_id = tok.convert_tokens_to_ids(END)
    eos_ids = [end_id] + ([tok.eos_token_id] if tok.eos_token_id not in (None, end_id) else [])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    train_ex = [encode(tok, r, end_id) for r in train_rows]
    check_ex = [encode(tok, r, end_id) for r in check_rows]
    held_ex = [encode(tok, r, end_id) for r in held]
    lengths = [len(p) + len(t) for p, t in train_ex]
    report["train_tokens"] = {"max": max(lengths), "mean": round(statistics.mean(lengths), 1),
                              "target_mean": round(statistics.mean(len(t) for _, t in train_ex), 1)}
    log("данные:", report["train_rows"], "обучение,", len(held), "отложено,", report["train_tokens"])
    (out / "prompt_example.txt").write_text(
        tok.decode(train_ex[0][0]) + "⟦цель⟧" + tok.decode(train_ex[0][1]), encoding="utf-8")

    # модель
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.float32).to(device)
    model.config.use_cache = False
    # Без пакетов flash-linear-attention и causal-conv1d (на T4 их нет) линейное внимание
    # считается эталонным кодом PyTorch, который хранит много промежуточных тензоров:
    # 4 записи по ~500 токенов не помещались в 15 ГБ. Пересчёт слоёв на обратном проходе
    # экономит память ценой ~30% времени.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report["trainable_params_m"] = round(trainable / 1e6, 2)
    log("обучаемых параметров, млн:", report["trainable_params_m"])
    base = model.get_base_model()
    # до обучения: каждый слой с адаптером должен найтись в исходном чекпойнте, иначе слить не выйдет
    shapes = checkpoint_shapes(args.model_dir)
    names, missing = [], []
    for name, module in lora_modules(model):
        key = checkpoint_key(name)
        names.append(key)
        if shapes.get(key) != tuple(module.get_base_layer().weight.shape):
            missing.append((key, shapes.get(key), tuple(module.get_base_layer().weight.shape)))
    assert names and not missing, f"нет в чекпойнте или другая форма: {missing[:5]}"
    report["lora_layers"] = len(names)
    log("слоёв с адаптером:", len(names), Counter(n.split(".")[-2] for n in names))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_ex) / (args.micro_batch * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * args.warmup))

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    step, bad_losses, started = 0, 0, time.time()

    def evaluate(epoch: int) -> None:
        entry: dict = {"epoch": epoch, "step": step, "minutes": round((time.time() - started) / 60, 1)}
        entry["check_loss"] = round(eval_loss(base, check_ex, pad_id, device), 4)
        if held_ex:
            entry["held_loss"] = round(eval_loss(base, held_ex, pad_id, device), 4)
        sets = [("check", check_rows)] + ([("held", held_gen)] if held_gen else [])
        for name, set_rows in sets:
            t0 = time.time()
            outputs = generate(model, tok, set_rows, device, eos_ids, args.max_new)
            metrics, samples = score(set_rows, outputs)
            metrics["gen_seconds"] = round(time.time() - t0)
            entry[name] = metrics
            with (out / f"samples_{name}_epoch{epoch}.jsonl").open("w", encoding="utf-8") as f:
                for s in samples:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
        report["epochs"].append(entry)
        save_report()
        log("оценка:", json.dumps(entry, ensure_ascii=False))

    if args.epochs == 0:
        evaluate(0)
    for epoch in range(1, args.epochs + 1):
        rng_epoch = random.Random(args.seed + epoch)
        running = []
        micro = list(batches(train_ex, args.micro_batch, rng_epoch))
        for i, batch in enumerate(micro):
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = target_loss(base, *collate(batch, pad_id, device))
            if not torch.isfinite(loss):
                bad_losses += 1
            scaler.scale(loss / args.accum).backward()
            running.append(float(loss.detach()))
            if (i + 1) % args.accum == 0 or i + 1 == len(micro):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                if step % 10 == 0:
                    log(f"эпоха {epoch} шаг {step}/{total_steps} loss {statistics.mean(running[-40:]):.4f} "
                        f"lr {scheduler.get_last_lr()[0]:.2e} нефинитных {bad_losses} "
                        f"память {torch.cuda.max_memory_allocated() / 1e9:.1f} ГБ")
        report["bad_losses"] = bad_losses
        report["train_loss_last"] = round(statistics.mean(running[-40:]), 4)
        evaluate(epoch)

    model.save_pretrained(str(out / "adapter"))

    # слияние в исходный чекпойнт и проверка: ошибка влитой модели = ошибке модели с адаптером
    if args.gguf != "none":
        merged_dir = args.tmp / f"merged-{args.run}"
        report["merged_tensors"] = merge_into_checkpoint(model, args.model_dir, merged_dir)
        probe = check_ex[:16]
        peft_loss = eval_loss(base, probe, pad_id, device)
        del model, base, optimizer
        torch.cuda.empty_cache()
        merged = AutoModelForCausalLM.from_pretrained(merged_dir, dtype=torch.float32).to(device)
        report["merge_check"] = {"peft_loss": round(peft_loss, 4),
                                 "merged_loss": round(eval_loss(merged, probe, pad_id, device), 4)}
        log("проверка слияния:", report["merge_check"])
        del merged
        torch.cuda.empty_cache()
        save_report()
        if args.llama_dir:
            report["gguf"] = {}
            for outtype in [t.strip() for t in args.gguf.split(",") if t.strip()]:
                target = out / f"model-{outtype}.gguf"
                report["gguf"][outtype] = convert(args.llama_dir, merged_dir, target, outtype)
        shutil.rmtree(merged_dir, ignore_errors=True)
    report["total_minutes"] = round((time.time() - started) / 60, 1)
    save_report()
    log("готово:", json.dumps({k: report[k] for k in ("run", "total_minutes")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
