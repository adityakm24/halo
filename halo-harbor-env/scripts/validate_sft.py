"""Check the SFT config and data before paying for a GPU (runs in the Halo image, CPU only):

    python scripts/validate_sft.py configs/gemma4-26b-a4b-harbor-sft.yaml data/sft/sft_rows.jsonl

1. parses the YAML with Halo's own SFT dataclasses (unknown/invalid keys raise, as at launch);
2. renders a few rows with the Gemma 4 effort template (tools + reasoning), checks that the TARGET turn's reasoning
   is rendered and earlier turns carry none, and that the assistant marker exists for completions-only loss;
3. tokenizes every row and reports the real token counts (rows over max_length would be dropped).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


def main(cfg_path: str, rows_path: str) -> int:
    from transformers import AutoTokenizer
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments

    values = yaml.safe_load(Path(cfg_path).read_text())
    values["dataset"] = [rows_path]
    values["use_cpu"] = True     # check-only: TrainingArguments refuses bf16 on CPU otherwise
    values.pop("bf16", None)
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    args, sft, model, dist = parser.parse_dict(values)
    print(f"[PASS] parsed by Halo: lr={sft.learning_rate} epochs={sft.num_train_epochs} max_length={sft.max_length} "
          f"lora r={model.lora_r} targets={model.lora_target_modules}")

    tmpl = Path("/workspace") / values["chat_template"] if not Path(values["chat_template"]).is_file() else Path(values["chat_template"])
    tok = AutoTokenizer.from_pretrained(values["model_name_or_path"])
    template = tmpl.read_text()
    rows = [json.loads(line) for line in open(rows_path)]
    marker = values["assistant_message_template"]
    lengths, over = [], 0
    for i, row in enumerate(rows):
        text = tok.apply_chat_template(row["messages"], tools=row["tools"], chat_template=template, tokenize=False,
                                       reasoning_effort=row.get("reasoning_effort"))
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        lengths.append(n)
        over += n > sft.max_length
        if i < 2:
            target_reasoning = row["messages"][-1].get("reasoning_content", "")
            last = text.rsplit(marker, 1)[-1]
            print(f"--- row {i} ({n} tokens, {len(row['messages'])} messages): marker present {marker in text}; "
                  f"target reasoning rendered {bool(target_reasoning) and target_reasoning[:60] in last}; "
                  f"thought channels in history {text.rsplit(marker, 1)[0].count('<|channel>thought')}")
            print("    ...", last[:400].replace("\n", "\\n"), "...")
    lengths.sort()
    print(f"[PASS] rendered {len(rows)} rows: tokens median {lengths[len(lengths) // 2]}, p90 {lengths[int(len(lengths) * .9)]}, "
          f"max {lengths[-1]}, total {sum(lengths) / 1e6:.2f}M per epoch; {over} rows over max_length")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
