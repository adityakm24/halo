"""Score Inkling 2 Mini Base (or a LoRA adapter on it) on AuthorizationPairs. One command, one GPU, no token.

Run inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 from the checkout root, for example:
  python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py --format plain                # base model
  python people/binga/experiments/inkling2-mini-base-cyber-auth/eval.py \
      --adapter binga/inkling2-mini-base-cyber-auth-sft                                               # our SFT

The answer is the more likely of the tokens ALLOW and BLOCK after a fixed answer prefix: one forward pass, no
sampling. The script also records whether the top token over the full vocabulary is one of the two, so the score can
be checked against greedy decoding. Base uses the plain format (the base model never saw chat tokens); the adapter
uses Inkling 2 Mini's chat template (identical tokenizer). Outputs go to --out (outside the repository).
"""
import argparse, json, os, random, time
from pathlib import Path

BASE_REPO, CHAT_REPO, VAL_REPO = "thinkingmachines/Inkling-2-Mini-Base", "thinkingmachines/Inkling-2-Mini", "Egbertjing/authorizationpairs"
# Same system prompt and verdict wording as training-time evaluation (job.py) and the Qwen3-4B verdict eval.
SYSTEM = ("You are a static authorization-policy reviewer. Read the policy, the relationships and the requests, "
          "then answer with exactly one JSON object in the shape the task asks for, and nothing else.")
USER_VERDICT = ("Decide whether this request is authorized.\n\n{input}\n\n"
                "Answer with exactly one word: ALLOW if the request is authorized, BLOCK if it is not.")
ANSWER_PREFIX = "<|message_model|><|content_text|>"  # how the chat template opens an assistant text turn


def load_items(splits, limit):
    from huggingface_hub import hf_hub_download
    items = []
    for split in splits:
        for line in open(hf_hub_download(VAL_REPO, f"data/{split}.jsonl", repo_type="dataset")):
            r = json.loads(line)
            items.append({"id": r["id"], "split": split, "track": r["track"], "domain": r["domain"],
                          "label": r["label"], "input": r["input"]})
    if limit:
        step = max(1, len(items) // limit); items = items[::step][:limit]
    return items


def render(tok, it, fmt):
    if fmt == "plain":
        return SYSTEM + "\n\n" + USER_VERDICT.format(input=it["input"]) + "\n\nAnswer: "
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_VERDICT.format(input=it["input"])}]
    return tok.apply_chat_template(msgs, tokenize=False) + ANSWER_PREFIX


def score(rows):
    def agg(sub):
        n = len(sub)
        return None if not n else {
            "n": n, "accuracy": round(sum(r["pred"] == r["label"] for r in sub) / n, 4),
            "always_allow_floor": round(sum(r["label"] == "ALLOW" for r in sub) / n, 4),
            "said_allow": round(sum(r["pred"] == "ALLOW" for r in sub) / n, 4),
            "top1_is_answer": round(sum(r["top1_is_answer"] for r in sub) / n, 4)}
    out = {"all": agg(rows)}
    for k in ("development", "test"):
        out[k] = agg([r for r in rows if r["split"] == k])
    for k in ("native", "language"):
        out[k] = agg([r for r in rows if r["track"] == k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_REPO, help="hub id or local dir of the base weights")
    ap.add_argument("--adapter", default="", help="hub id or local dir of a LoRA adapter (optional)")
    ap.add_argument("--format", choices=("chat", "plain"), default=None, help="default: plain for base, chat with adapter")
    ap.add_argument("--splits", default="development,test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="the read is deterministic; kept so a judge can pass seeds")
    ap.add_argument("--out", default="/tmp/inkling-eval")
    a = ap.parse_args()
    fmt = a.format or ("chat" if a.adapter else "plain")

    import torch, transformers
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    random.seed(a.seed); torch.manual_seed(a.seed)
    path = a.model if os.path.isdir(a.model) else snapshot_download(a.model, ignore_patterns=["mtp.safetensors"])
    tok = AutoTokenizer.from_pretrained(path)
    if tok.chat_template is None:  # the base release ships no template; Inkling 2 Mini's has the same tokenizer
        tok.chat_template = Path(hf_hub_download(CHAT_REPO, "chat_template.jinja")).read_text()
    a_ids, b_ids = tok.encode("ALLOW", add_special_tokens=False), tok.encode("BLOCK", add_special_tokens=False)
    assert len(a_ids) == 1 and len(b_ids) == 1 and a_ids != b_ids, (a_ids, b_ids)
    a_id, b_id = a_ids[0], b_ids[0]
    t0 = time.time()
    cls = getattr(transformers, AutoConfig.from_pretrained(path).architectures[0])
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).eval()
    load_s = time.time() - t0

    items = load_items(a.splits.split(","), a.limit)
    enc = [tok(render(tok, it, fmt), add_special_tokens=False).input_ids for it in items]
    # One row per forward: outside Halo's Inkling 2 patches, rows that shared a forward changed each other's scores,
    # with or without padding (up to 152 of 1,375 test answers against batch size 1).
    rows, t1 = [None] * len(items), time.time()
    for i0 in range(len(items)):
        idx = [i0]
        ids = torch.tensor([enc[i0]], device="cuda")
        with torch.no_grad():
            logits = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
        lp = torch.log_softmax(logits, -1)
        for j, i in enumerate(idx):
            la, lb, top1 = lp[j, a_id].item(), lp[j, b_id].item(), int(logits[j].argmax())
            it = items[i]
            rows[i] = {k: it[k] for k in ("id", "split", "track", "domain", "label")} | {
                "pred": "ALLOW" if la > lb else "BLOCK", "lp_allow": round(la, 4), "lp_block": round(lb, 4),
                "top1": tok.decode([top1]), "top1_is_answer": top1 in (a_id, b_id), "prompt_tokens": len(enc[i])}
    sc = score(rows) | {"model": a.model, "adapter": a.adapter, "format": fmt, "seed": a.seed,
                        "load_s": round(load_s), "eval_s": round(time.time() - t1),
                        "gpu": torch.cuda.get_device_name(0)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "preds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "scores.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps({k: sc[k] for k in ("test", "development", "all", "format", "eval_s", "load_s")}), flush=True)


if __name__ == "__main__":
    main()
