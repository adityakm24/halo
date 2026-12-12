"""Inkling 2 Mini Base on the cyber-auth recipe, run inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 on one GPU.

python job.py <run> <stage>[,<stage>...] [--limit N]
  prep          download the release to the volume and add Inkling-2-Mini's chat template (same tokenizer)
  eval:<tgt>    score AuthorizationPairs dev+test (1,794): P(ALLOW) vs P(BLOCK) at the first answer token.
                tgt = base, or a checkpoint dir name under runs/<run>/ckpt (LoRA adapter)
  train         Halo LoRA SFT (scripts/training/sft.py) on sft_balanced_v9 with sft.yaml
Everything writes under /vol/runs/<run>/ (volume inkling2-mini-base).
"""
import json, os, shutil, subprocess, sys, time
from pathlib import Path

VOL = Path("/vol")
MODEL = VOL / ("models/inkling2-mini" if os.environ.get("INKLING_MODEL") == "mini" else "models/inkling2-mini-base")
# INKLING_MODEL=mini: Thinking Machines' post-trained Inkling-2-Mini (SFT + RL), same architecture and tokenizer.
BASE_REPO, CHAT_REPO = "thinkingmachines/Inkling-2-Mini-Base", "thinkingmachines/Inkling-2-Mini"
TRAIN_REPO, TRAIN_FILE = "adityakm24/cyber-auth-halo-dataset", "train/sft_balanced_v9.jsonl"
VAL_REPO = "Egbertjing/authorizationpairs"
# Same system prompt and verdict wording as the Qwen3-4B verdict eval (qwen3-4b-cyber-auth-sft/app.py).
SYSTEM = ("You are a static authorization-policy reviewer. Read the policy, the relationships and the requests, "
          "then answer with exactly one JSON object in the shape the task asks for, and nothing else.")
USER_VERDICT = ("Decide whether this request is authorized.\n\n{input}\n\n"
                "Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not.")
# The chat template renders an assistant text turn as <|message_model|><|content_text|>TEXT<|end_message|>.
ANSWER_PREFIX = "<|message_model|><|content_text|>"


def log(run, msg):
    p = VOL / f"runs/{run}/progress.log"; p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f: f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    print(msg, flush=True)


def prep(run):
    from huggingface_hub import snapshot_download, hf_hub_download
    mini = MODEL.name == "inkling2-mini"
    if not (MODEL / "config.json").exists():  # Mini's mtp.safetensors (draft head) is outside the weight index: skip it
        snapshot_download(CHAT_REPO if mini else BASE_REPO, local_dir=str(MODEL), ignore_patterns=["mtp.safetensors"])
    if not mini:
        shutil.copy(hf_hub_download(CHAT_REPO, "chat_template.jinja"), MODEL / "chat_template.jinja")
    # Planted-fault check: the template must be the one the tokenizer uses, and must differ from "no template".
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    s = tok.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ALLOW"}],
                                tokenize=False)
    assert "<|message_model|><|content_text|>ALLOW<|end_message|>" in s, s
    ids = tok.encode("ALLOW", add_special_tokens=False), tok.encode("BLOCK", add_special_tokens=False)
    assert len(ids[0]) == 1 and len(ids[1]) == 1 and ids[0] != ids[1], ids
    log(run, f"prep ok: {s!r} ALLOW={ids[0]} BLOCK={ids[1]}")


def load_items(limit=0):
    from huggingface_hub import hf_hub_download
    items = []
    for split in ("development", "test"):
        for line in open(hf_hub_download(VAL_REPO, f"data/{split}.jsonl", repo_type="dataset")):
            r = json.loads(line)
            items.append({"id": r["id"], "split": split, "track": r["track"], "domain": r["domain"],
                          "label": r["label"], "ambiguous": str(r["ambiguous"]).lower() == "true", "input": r["input"]})
    if limit:  # a spread of both splits and tracks
        step = max(1, len(items) // limit); items = items[::step][:limit]
    return items


def score(rows):
    def agg(sub):
        n = len(sub)
        if not n: return None
        allow = sum(r["label"] == "ALLOW" for r in sub)
        return {"n": n, "accuracy": round(sum(r["pred"] == r["label"] for r in sub) / n, 4),
                "always_allow_floor": round(allow / n, 4), "said_allow": round(sum(r["pred"] == "ALLOW" for r in sub) / n, 4),
                "top1_is_answer": round(sum(r["top1_is_answer"] for r in sub) / n, 4)}
    out = {"all": agg(rows)}
    for t in ("native", "language"):
        out[t] = agg([r for r in rows if r["track"] == t])
    out["native/cedar"] = agg([r for r in rows if r["track"] == "native" and r["domain"] == "cedar"])
    out["development"] = agg([r for r in rows if r["split"] == "development"])
    out["test"] = agg([r for r in rows if r["split"] == "test"])
    return out


_MODEL = {}


def get_model():
    if "m" not in _MODEL:
        import torch, transformers
        from transformers import AutoTokenizer, AutoConfig
        cfg = AutoConfig.from_pretrained(str(MODEL))
        cls = getattr(transformers, cfg.architectures[0])
        t0 = time.time()
        m = cls.from_pretrained(str(MODEL), dtype=torch.bfloat16, device_map="cuda")
        m.eval()
        _MODEL.update(m=m, tok=AutoTokenizer.from_pretrained(str(MODEL)), load_s=time.time() - t0)
    return _MODEL["m"], _MODEL["tok"]


def render(tok, it, fmt):
    if fmt == "plain":  # no chat tokens: the base model never saw them (lossprobe: ~25-30 nats each)
        return SYSTEM + "\n\n" + USER_VERDICT.format(input=it["input"]) + "\n\nAnswer: "
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_VERDICT.format(input=it["input"])}]
    if fmt == "noeffort":  # template's thinking-effort line set to 0 instead of the default 0.9
        return tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="none") + ANSWER_PREFIX
    return tok.apply_chat_template(msgs, tokenize=False) + ANSWER_PREFIX


def evaluate(run, tgt, limit=0, fmt="chat"):
    import torch
    m, tok = get_model()
    model = m
    if tgt != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(m, str(VOL / f"runs/{run}/ckpt/{tgt}"))
        model.eval()
    a_id, b_id = tok.encode("ALLOW", add_special_tokens=False)[0], tok.encode("BLOCK", add_special_tokens=False)[0]
    items = load_items(limit)
    rows, t0 = [], time.time()
    for i, it in enumerate(items):
        text = render(tok, it, fmt)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        la, lb = lp[a_id].item(), lp[b_id].item()
        top1 = int(logits.argmax())
        rows.append({k: it[k] for k in ("id", "split", "track", "domain", "label", "ambiguous")} |
                    {"pred": "ALLOW" if la > lb else "BLOCK", "lp_allow": round(la, 4), "lp_block": round(lb, 4),
                     "top1": tok.decode([top1]), "top1_is_answer": top1 in (a_id, b_id), "prompt_tokens": ids.shape[1]})
        if i % 200 == 0: log(run, f"eval {tgt} {i}/{len(items)} {time.time()-t0:.0f}s")
    sc = score(rows)
    name = tgt + ("" if fmt == "chat" else f"-{fmt}") + (f"-limit{limit}" if limit else "")
    d = VOL / f"runs/{run}/eval/{name}"; d.mkdir(parents=True, exist_ok=True)
    (d / "preds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "scores.json").write_text(json.dumps(sc, indent=1))
    log(run, f"eval {name}: all={sc['all']['accuracy']} dev={sc['development']['accuracy']} test={sc['test']['accuracy']} "
             f"said_allow={sc['all']['said_allow']} top1_is_answer={sc['all']['top1_is_answer']} secs={time.time()-t0:.0f}")
    if tgt != "base":
        model.unload()


def sanity(run):
    """Weights-loaded check: a base model must continue plain text sensibly (planted fault: shuffled text scores worse)."""
    import torch, random
    m, tok = get_model()
    text = ("The French Revolution began in 1789 and ended in the late 1790s with the rise of Napoleon Bonaparte. "
            "It overthrew the monarchy, established a republic, and led to a period of political turmoil.")
    words = text.split(); random.Random(0).shuffle(words)
    def nll(t):
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        with torch.no_grad():
            return m(input_ids=ids, labels=ids).loss.item()
    good, bad = nll(text), nll(" ".join(words))
    ids = tok("The capital of France is", return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=12, do_sample=False)
    gen = tok.decode(out[0, ids.shape[1]:])
    log(run, f"sanity: nll text={good:.3f} shuffled={bad:.3f} gen={gen!r} load_s={_MODEL['load_s']:.0f}")
    assert good < bad - 1.0, (good, bad)


def lossprobe(run):
    """Stock-transformers loss on the SFT targets (after <|message_model|>), per token, for 8 training rows."""
    import torch
    from huggingface_hub import hf_hub_download
    m, tok = get_model()
    rows = [json.loads(l) for l in open(hf_hub_download(TRAIN_REPO, TRAIN_FILE, repo_type="dataset"))][:4000:500]
    tot, n = 0.0, 0
    for r in rows:
        text = tok.apply_chat_template(r["prompt"], tokenize=False)
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        start = (ids[0] == tok.convert_tokens_to_ids("<|message_model|>")).nonzero()[-1].item() + 1
        with torch.no_grad():
            lp = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
        tgt = ids[0, 1:]
        tl = -lp.gather(1, tgt[:, None])[:, 0][start - 1:]
        toks = [tok.decode([t]) for t in tgt[start - 1:].tolist()]
        tot += tl.sum().item(); n += len(tl)
        log(run, f"lossprobe family={r.get('family')} n={len(tl)} mean={tl.mean().item():.2f} " +
            " ".join(f"{t!r}:{v:.1f}" for t, v in list(zip(toks, tl.tolist()))[:24]))
    log(run, f"lossprobe overall mean={tot/n:.3f} over {n} tokens")


def train(run):
    from huggingface_hub import hf_hub_download
    data = VOL / "data/sft_balanced_v9.jsonl"; data.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(TRAIN_REPO, TRAIN_FILE, repo_type="dataset"), data)
    out = VOL / f"runs/{run}/ckpt"
    cfg = Path(__file__).with_name("sft.yaml").read_text().replace("@MODEL@", str(MODEL)).replace(
        "@DATA@", str(data)).replace("@OUT@", str(out))
    (VOL / f"runs/{run}/sft.yaml").write_text(cfg)
    log(run, f"train start rows={sum(1 for _ in open(data))}")
    t0 = time.time()
    with open(VOL / f"runs/{run}/train.log", "w") as lf:
        rc = subprocess.call([sys.executable, "scripts/training/sft.py", str(VOL / f"runs/{run}/sft.yaml")],
                             cwd="/workspace", stdout=lf, stderr=subprocess.STDOUT)
    log(run, f"train exit={rc} secs={time.time()-t0:.0f}")
    if rc: raise SystemExit(rc)


if __name__ == "__main__":
    run, stages = sys.argv[1], sys.argv[2].split(",")
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    for st in stages:
        try:
            if st == "prep": prep(run)
            elif st == "sanity": sanity(run)
            elif st == "lossprobe": lossprobe(run)
            elif st == "train": train(run)
            elif st.startswith("evalnoeffort:"):
                evaluate(run, st.split(":", 1)[1], limit, fmt="noeffort")
            elif st.startswith("evalplain:"):
                evaluate(run, st.split(":", 1)[1], limit, fmt="plain")
            elif st.startswith("eval:"):
                tgt = st.split(":", 1)[1]
                if tgt == "all-ckpts":
                    for c in sorted((VOL / f"runs/{run}/ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
                        evaluate(run, c.name, limit)
                else:
                    evaluate(run, tgt, limit)
            else: raise SystemExit(f"unknown stage {st}")
        except BaseException as e:
            log(run, f"stage {st} FAILED: {type(e).__name__}: {e}"); raise
    log(run, "done")
