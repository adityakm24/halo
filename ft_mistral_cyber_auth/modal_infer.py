"""Greedy vLLM inference of Mistral-7B-Instruct-v0.3 (optionally + a LoRA adapter) on the shipped tasks.

    modal run modal_infer.py --run base
    modal run modal_infer.py --run sft --lora /vol/adapters/<run>
    modal volume get mistral-cyber-auth preds/<run>.jsonl results/

Writes /vol/preds/<run>.jsonl: task_id, family, split, answer (expected), output, output_tokens, finish_reason.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

app = modal.App("mistral-cyber-auth-infer")
volume = modal.Volume.from_name("mistral-cyber-auth", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_python_source("prompting")
)


@app.function(image=image, gpu="L40S", volumes={"/vol": volume}, secrets=[modal.Secret.from_name("hf-read")],
              timeout=2 * 3600)
def infer(run: str, splits: list[str], lora: str, max_tokens: int, limit: int) -> dict:
    from huggingface_hub import hf_hub_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    import prompting

    path = hf_hub_download(prompting.DATASET, prompting.TASKS_FILE, repo_type="dataset",
                           revision=prompting.REVISION)
    tasks = [t for t in map(json.loads, open(path)) if t["split"] in splits]
    if limit:
        tasks = tasks[:limit]

    from transformers import AutoTokenizer
    from vllm.inputs import TokensPrompt

    # Render with the HF chat template, as Halo's SFT does, rather than vLLM's mistral_common path.
    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts = [TokensPrompt(prompt_token_ids=tok.apply_chat_template(prompting.task_messages(t["prompt"]),
                                                                     add_generation_prompt=True, tokenize=True,
                                                                     return_dict=False))
               for t in tasks]
    print("rendered prompt 0:", repr(tok.decode(prompts[0]["prompt_token_ids"])[:200]))

    llm = LLM(MODEL, max_model_len=8192, dtype="bfloat16", seed=0, enable_lora=bool(lora), max_lora_rank=128,
              gpu_memory_utilization=0.9)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    lora_req = LoRARequest("sft", 1, lora) if lora else None
    outs = llm.generate(prompts, params, lora_request=lora_req, use_tqdm=True)

    Path("/vol/preds").mkdir(parents=True, exist_ok=True)
    with open(f"/vol/preds/{run}.jsonl", "w") as f:
        for t, o in zip(tasks, outs):
            c = o.outputs[0]
            f.write(json.dumps({"task_id": t["task_id"], "family": t["family"], "split": t["split"],
                                "answer": t["answer"], "output": c.text, "output_tokens": len(c.token_ids),
                                "finish_reason": c.finish_reason, "model": MODEL, "lora": lora or None}) + "\n")
    volume.commit()
    return {"run": run, "n": len(tasks), "path": f"/vol/preds/{run}.jsonl"}


@app.local_entrypoint()
def main(run: str, splits: str = "eval,heldout,cedar_probe,train", lora: str = "", max_tokens: int = 1024,
         limit: int = 0) -> None:
    print(infer.remote(run, splits.split(","), lora, max_tokens, limit))
