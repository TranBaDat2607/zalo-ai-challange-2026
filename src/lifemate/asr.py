"""ASR backends behind one interface: ``Backend(name).transcribe(paths, batch_size) -> list[str]``.

Decoding is always greedy so that re-runs give the same text.
"""
import numpy as np
import soundfile as sf
import torch


def read_audio(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:
        raise ValueError(f"{path}: expected 16 kHz, found {rate}")
    return audio


def _batches(items: list, size: int):
    """Longest first within the list so padding stays small; callers restore the order."""
    order = sorted(range(len(items)), key=lambda i: -len(items[i]))
    for start in range(0, len(order), size):
        yield order[start:start + size]


class Whisper:
    """Any Whisper checkpoint, including fine-tuned adapters merged into it."""

    def __init__(self, name: str, adapter: str = None):
        from transformers import AutoProcessor, WhisperForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(adapter or name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.generation_config.language = "vi"
        self.model.generation_config.task = "transcribe"
        self.model.generation_config.forced_decoder_ids = None
        self.model.generation_config.suppress_tokens = []

    @torch.inference_mode()
    def transcribe(self, paths: list, batch_size: int = 16) -> list:
        audio = [read_audio(p) for p in paths]
        out = [""] * len(paths)
        for index in _batches(audio, batch_size):
            feats = self.processor([audio[i] for i in index], sampling_rate=16000, return_tensors="pt")
            feats = feats.input_features.to("cuda", dtype=torch.float16)
            ids = self.model.generate(input_features=feats, do_sample=False, num_beams=1, max_new_tokens=220)
            for i, text in zip(index, self.processor.batch_decode(ids, skip_special_tokens=True)):
                out[i] = text.strip()
        return out


class QwenAsr:
    """Qwen3-ASR native transformers checkpoints (0.6B-hf, 1.7B-hf)."""

    def __init__(self, name: str):
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForMultimodalLM.from_pretrained(name, dtype=torch.float16, device_map={"": "cuda"}).eval()

    @torch.inference_mode()
    def transcribe(self, paths: list, batch_size: int = 16) -> list:
        audio = [read_audio(p) for p in paths]
        out = [""] * len(paths)
        for index in _batches(audio, batch_size):
            inputs = self.processor.apply_transcription_request(
                audio=[audio[i] for i in index], language="vi").to(self.model.device, self.model.dtype)
            ids = self.model.generate(**inputs, max_new_tokens=220, do_sample=False)
            new = ids[:, inputs["input_ids"].shape[1]:]
            for i, text in zip(index, self.processor.decode(new, return_format="transcription_only")):
                out[i] = text.strip()
        return out


class Ctc:
    """Transformers CTC checkpoints, e.g. a BF16 conversion of Parakeet."""

    def __init__(self, name: str):
        from transformers import AutoModelForCTC, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForCTC.from_pretrained(name, dtype=torch.float32).to("cuda").eval()

    @torch.inference_mode()
    def transcribe(self, paths: list, batch_size: int = 16) -> list:
        audio = [read_audio(p) for p in paths]
        out = [""] * len(paths)
        for index in _batches(audio, batch_size):
            inputs = self.processor([audio[i] for i in index], sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = inputs.to("cuda", dtype=torch.float32)
            ids = self.model.generate(**inputs)
            for i, text in zip(index, self.processor.batch_decode(ids, skip_special_tokens=True)):
                out[i] = text.strip()
        return out


def load(name: str):
    return load_with_adapter(name, None)


def load_with_adapter(name: str, adapter: str = None):
    low = name.lower()
    if "qwen3-asr" in low or "qwen3_asr" in low:
        return QwenAsr(name)
    if "parakeet" in low:
        return Ctc(name)
    return Whisper(name, adapter)
