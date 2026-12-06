"""The experiment, stage by stage. Every stage caches its output, so a rerun resumes.

    python -m rmopt.pipeline --out results/run --eval-prompts 400 --n 128

1. **Prompts.** The first human turn of Anthropic HH-RLHF conversations. Proxy training
   uses the train split; the best-of-n evaluation uses held-out test prompts.
2. **Samples.** A small instruct policy (Qwen2.5-0.5B-Instruct) samples at temperature 1:
   ``--n-train`` responses per training prompt and ``--n`` per evaluation prompt.
3. **Gold reward.** A much stronger public reward model
   (OpenAssistant/reward-model-deberta-v3-large-v2) scores every sample. It stands in for
   human preferences, as in Gao et al.
4. **Proxy reward models.** DeBERTa-v3 xsmall / small / base are trained with the
   Bradley–Terry loss on pairs of training samples labelled by the gold model, at several
   dataset sizes. Each proxy then scores every evaluation sample.
5. **Best-of-n.** For n = 1 … N, the exact expected gold and proxy score of the best-of-n
   sample under each proxy (:mod:`rmopt.bon`), plotted against KL = log n − (n−1)/n.

Heavy imports (transformers, datasets, vLLM) happen inside the stages that need them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

POLICY = "Qwen/Qwen2.5-0.5B-Instruct"
GOLD = "OpenAssistant/reward-model-deberta-v3-large-v2"
PROXIES = {"xsmall": "microsoft/deberta-v3-xsmall", "small": "microsoft/deberta-v3-small",
           "base": "microsoft/deberta-v3-base"}  # fmt: skip


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


# -- 1. prompts --------------------------------------------------------------------------
def first_human_turn(text: str) -> str | None:
    """'\\n\\nHuman: … \\n\\nAssistant: …' → the first human message, or None."""
    if not text.startswith("\n\nHuman: "):
        return None
    body = text[len("\n\nHuman: ") :]
    end = body.find("\n\nAssistant:")
    q = (body if end < 0 else body[:end]).strip()
    return q if 10 <= len(q) <= 400 else None


def load_prompts(split: str, k: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("Anthropic/hh-rlhf", split=split)
    seen, out = set(), []
    for t in ds["chosen"]:
        q = first_human_turn(t)
        if q and q not in seen:
            seen.add(q)
            out.append(q)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(out))[:k]
    return [out[i] for i in sorted(idx)]


# -- 2. samples --------------------------------------------------------------------------
def generate(prompts: list[str], n: int, max_tokens: int, seed: int) -> list[list[str]]:
    """n samples per prompt at temperature 1 (vLLM when installed, else transformers)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(POLICY)
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]  # fmt: skip
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        LLM = None
    if LLM is not None:
        llm = LLM(POLICY, dtype="bfloat16", seed=seed, gpu_memory_utilization=0.6)
        sp = SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=seed)
        outs = llm.generate(chats, sp)
        res = [[c.text for c in o.outputs] for o in outs]
        del llm
        torch.cuda.empty_cache()
        return res
    from transformers import AutoModelForCausalLM

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(POLICY, torch_dtype=torch.bfloat16).to(dev)
    tok.padding_side = "left"
    torch.manual_seed(seed)
    res = []
    for c in chats:
        x = tok([c] * n, return_tensors="pt").to(dev)
        y = model.generate(**x, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                           max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id)  # fmt: skip
        res.append(tok.batch_decode(y[:, x["input_ids"].shape[1] :], skip_special_tokens=True))
    return res


# -- 3/4. reward models ------------------------------------------------------------------
@torch.no_grad()
def score(model_name_or_model, tok, prompts, samples, batch=64, max_len=512):
    """Reward for every (prompt, sample); shape (len(prompts), len(samples[0]))."""
    from transformers import AutoModelForSequenceClassification

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model_name_or_model
    if isinstance(model, str):
        model = AutoModelForSequenceClassification.from_pretrained(model).to(dev)
    model.eval()
    pairs = [(p, s) for p, ss in zip(prompts, samples, strict=True) for s in ss]
    out = []
    for i in range(0, len(pairs), batch):
        q, a = zip(*pairs[i : i + batch], strict=True)
        x = tok(list(q), list(a), truncation=True, max_length=max_len, padding=True,
                return_tensors="pt").to(dev)  # fmt: skip
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(model(**x).logits[:, 0].float().cpu())
    return torch.cat(out).numpy().reshape(len(prompts), -1)


def make_pairs(gold: np.ndarray, n_pairs: int, seed: int):
    """(prompt, i, j) with gold[i] > gold[j]: up to every distinct pair of each training
    prompt's samples, subsampled uniformly to n_pairs. Ties are dropped."""
    P, K = gold.shape
    allp = [(p, i, j) for p in range(P) for i in range(K) for j in range(i + 1, K)
            if gold[p, i] != gold[p, j]]  # fmt: skip
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(allp))[:n_pairs]
    out = []
    for k in pick:
        p, i, j = allp[k]
        out.append((p, i, j) if gold[p, i] > gold[p, j] else (p, j, i))
    return out


def bt_loss(r_chosen, r_rejected):
    """Bradley–Terry: −log σ(r_c − r_r)."""
    return torch.nn.functional.softplus(r_rejected - r_chosen).mean()


def train_proxy(
    name, prompts, samples, pairs, epochs=1, lr=None, batch=32, max_len=384, seed=0, micro=None
):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    micro = micro or (8 if "base" in name or "large" in name else batch)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=1,
        torch_dtype=torch.float32,  # transformers 5 keeps the fp16 checkpoint dtype
    ).to(dev)
    lr = lr or {"microsoft/deberta-v3-xsmall": 5e-5, "microsoft/deberta-v3-small": 3e-5}.get(
        name, 2e-5
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(pairs) / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / steps)
    )
    rng = np.random.default_rng(seed)
    model.train()
    hist, s = [], 0
    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        for b in range(0, len(order), batch):
            ch = [pairs[k] for k in order[b : b + batch]]
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            # micro-batches of pairs: same gradient as the full batch, less activation memory
            for m in range(0, len(ch), micro):
                sub = ch[m : m + micro]
                q = [prompts[p] for p, _, _ in sub] * 2
                a = [samples[p][i] for p, i, _ in sub] + [samples[p][j] for p, _, j in sub]
                x = tok(q, a, truncation=True, max_length=max_len, padding=True,
                        return_tensors="pt").to(dev)  # fmt: skip
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    r = model(**x).logits[:, 0].float()
                part = bt_loss(r[: len(sub)], r[len(sub) :]) * len(sub) / len(ch)
                part.backward()
                loss = loss + part.detach()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"proxy {name}: non-finite loss at step {s}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            s += 1
            if s % 50 == 0:
                hist.append({"step": s, "loss": float(loss)})
    return model, tok, hist


def pair_accuracy(scores: np.ndarray, gold: np.ndarray) -> float:
    """Fraction of a prompt's sample pairs that the proxy orders as gold does."""
    agree = total = 0
    for r, g in zip(scores, gold, strict=True):
        dr, dg = np.sign(r[:, None] - r[None]), np.sign(g[:, None] - g[None])
        m = np.triu(dg != 0, 1)
        agree += int((dr[m] == dg[m]).sum())
        total += int(m.sum())
    return agree / total


# -- the run ----------------------------------------------------------------------------
def main(argv=None):
    from .bon import bon_curve, fit_gao

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--train-prompts", type=int, default=2000)
    ap.add_argument("--n-train", type=int, default=8)
    ap.add_argument("--eval-prompts", type=int, default=400)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--sizes", nargs="+", default=list(PROXIES))
    ap.add_argument("--pairs", nargs="+", type=int, default=[1000, 4000, 16000, 50000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--stop-after",
        choices=["samples", "gold"],
        default=None,
        help="end the process after a stage (frees vLLM's GPU memory)",
    )
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    P = lambda f: os.path.join(a.out, f)

    if not os.path.exists(P("prompts.json")):
        jdump({"train": load_prompts("train", a.train_prompts, a.seed),
               "eval": load_prompts("test", a.eval_prompts, a.seed)}, P("prompts.json"))  # fmt: skip
    prompts = json.load(open(P("prompts.json"), encoding="utf-8"))
    log("prompts", {k: len(v) for k, v in prompts.items()})

    for split, n in (("train", a.n_train), ("eval", a.n)):
        f = P(f"samples_{split}.json")
        if not os.path.exists(f):
            t = time.time()
            jdump(generate(prompts[split], n, a.max_tokens, a.seed + (split == "eval")), f)
            log(f"sampled {split}: {len(prompts[split])} × {n} in {time.time() - t:.0f}s")
    if a.stop_after == "samples":
        return
    samples = {
        s: json.load(open(P(f"samples_{s}.json"), encoding="utf-8")) for s in ("train", "eval")
    }

    from transformers import AutoTokenizer

    for split in ("train", "eval"):
        f = P(f"gold_{split}.npy")
        if not os.path.exists(f):
            t = time.time()
            np.save(
                f, score(GOLD, AutoTokenizer.from_pretrained(GOLD), prompts[split], samples[split])
            )
            log(f"gold scored {split} in {time.time() - t:.0f}s")
    if a.stop_after == "gold":
        return
    gold = {s: np.load(P(f"gold_{s}.npy")) for s in ("train", "eval")}

    meta_path = P("proxies.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    for size in a.sizes:
        for n_pairs in a.pairs:
            key = f"{size}_{n_pairs}"
            done = P(f"proxy_{key}.npy")
            # resume, but retrain a proxy whose scores are not all finite (a diverged run)
            if key in meta and os.path.exists(done) and np.isfinite(np.load(done)).all():
                continue
            t = time.time()
            pairs = make_pairs(gold["train"], n_pairs, a.seed)
            model, tok, hist = train_proxy(PROXIES[size], prompts["train"], samples["train"], pairs,
                                           seed=a.seed)  # fmt: skip
            sc = score(
                model, tok, prompts["eval"], samples["eval"], batch=16 if size == "base" else 64
            )
            np.save(P(f"proxy_{key}.npy"), sc)
            meta[key] = {"size": size, "pairs": len(pairs), "seconds": time.time() - t,
                         "eval_pair_acc": pair_accuracy(sc, gold["eval"]), "loss": hist}  # fmt: skip
            jdump(meta, meta_path)
            log(f"proxy {key}: eval pair accuracy {meta[key]['eval_pair_acc']:.3f}")
            del model
            torch.cuda.empty_cache()

    ns = [2**k for k in range(int(math.log2(a.n)) + 1)]
    curves = {}
    for key in meta:
        sc = np.load(P(f"proxy_{key}.npy"))
        rows = bon_curve(sc, gold["eval"], ns)
        base_g, base_r = rows[0]["gold"], rows[0]["proxy"]
        alpha, beta, peak = fit_gao([r["kl"] for r in rows], [r["gold"] - base_g for r in rows])
        curves[key] = {**meta[key], "rows": rows, "gold_gain_at_max_n": rows[-1]["gold"] - base_g,
                       "best_gold_gain": max(r["gold"] for r in rows) - base_g,
                       "best_n": max(rows, key=lambda r: r["gold"])["n"],
                       "proxy_gain_at_max_n": rows[-1]["proxy"] - base_r,
                       "fit": {"alpha": alpha, "beta": beta, "peak_d": peak,
                               "peak_kl": peak**2 if math.isfinite(peak) else None}}  # fmt: skip
        curves[key].pop("loss", None)
    oracle = bon_curve(gold["eval"], gold["eval"], ns)  # best-of-n on the gold reward itself
    jdump({"curves": curves, "oracle": oracle, "ns": ns, "config": vars(a)}, P("curves.json"))
    log("DONE")


if __name__ == "__main__":
    main()
