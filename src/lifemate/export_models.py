"""Merge the fine-tuned adapters into plain checkpoints for the offline solution.

    python -m lifemate.export_models --out models --llm-adapter auto:full --asr-model vinai/PhoWhisper-medium --asr-adapter auto:full

The LLM is saved as the text model only, in half precision, so the vision tower of the checkpoint neither ships nor counts.
"""
import argparse
import json
from pathlib import Path

import torch

from . import data, models


def find_adapter(spec: str) -> str:
    if not spec.startswith("auto"):
        return spec
    wanted = spec[5:]
    found = [str(d) for d in data.walk_input("adapter_config.json") if not wanted or f"/{wanted}/" in str(d) + "/"]
    print(spec, "->", found, flush=True)
    if not found:
        raise SystemExit(f"no adapter matches {spec}")
    return found[0]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--llm", default=models.DEFAULT_LLM)
    ap.add_argument("--llm-adapter", required=True)
    ap.add_argument("--asr-model", default="vinai/PhoWhisper-medium")
    ap.add_argument("--asr-adapter", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)

    tokenizer, llm = models.load_llm(args.llm, find_adapter(args.llm_adapter))
    llm_params = models.count_parameters(llm)
    llm.half().save_pretrained(out / "llm", safe_serialization=True)
    tokenizer.save_pretrained(out / "llm")
    del llm
    torch.cuda.empty_cache()

    from peft import PeftModel
    from transformers import AutoProcessor, WhisperForConditionalGeneration
    adapter = find_adapter(args.asr_adapter)
    whisper = WhisperForConditionalGeneration.from_pretrained(args.asr_model, dtype=torch.float16)
    whisper = PeftModel.from_pretrained(whisper, adapter).merge_and_unload()
    asr_params = sum(p.numel() for p in whisper.parameters())
    whisper.save_pretrained(out / "asr", safe_serialization=True)
    AutoProcessor.from_pretrained(adapter).save_pretrained(out / "asr")

    summary = {"llm": llm_params, "asr": asr_params, "total": llm_params["total"] + asr_params}
    (out / "parameters.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if summary["total"] >= 6e9 or llm_params["total"] >= 5e9:
        raise SystemExit("over the parameter limit")


if __name__ == "__main__":
    main()
