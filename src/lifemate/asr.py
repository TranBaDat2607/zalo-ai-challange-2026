"""ASR backends behind one interface: ``Backend(name).transcribe(paths, batch_size) -> list[str]``.

Decoding is always greedy so that re-runs give the same text.
"""
import contextlib

import numpy as np
import soundfile as sf
import torch

TAIL_FRAMES = 200  # silence after the longest clip of a batch: with less, some clips never decode an end token
TOKENS_PER_SECOND = 14  # generous for Vietnamese speech; anything longer is the decoder repeating itself
PROMPT_TOKENS = 160  # most context-prompt tokens; Whisper's decoder has 448 positions for prompt and text together


def read_audio(path: str) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != 16000:  # every train and public clip is 16 kHz; a different test clip is resampled rather than lost
        n = int(round(len(audio) * 16000 / rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def _batches(items: list, size: int):
    """Longest first within the list so padding stays small; callers restore the order."""
    order = sorted(range(len(items)), key=lambda i: -len(items[i]))
    for start in range(0, len(order), size):
        yield order[start:start + size]


def enable_short_context(model) -> None:
    """Let the Whisper encoder take mel features shorter than 30 s.

    Clips here average 5 s, and encoding 30 s of padding is most of the cost of a step. The encoder only insists on the
    full length through a config check and the size of its position table, so both follow the batch length.
    """
    encoder = model.get_encoder()
    if getattr(encoder, "_full_positions", None) is not None:
        return
    encoder._full_positions = encoder.embed_positions
    encoder._full_length = encoder.config.max_source_positions

    def pre_hook(module, args, kwargs):
        features = args[0] if args else kwargs["input_features"]
        n = features.shape[-1] // 2
        if module.embed_positions.num_embeddings != n:
            full = module._full_positions.weight
            module.embed_positions = torch.nn.Embedding(n, full.shape[1], _weight=full[:n].detach(), _freeze=True)
        module.config.max_source_positions = n

    encoder.register_forward_pre_hook(pre_hook, with_kwargs=True)


def restore_full_context(model) -> None:
    """Put the original position table back, so that a saved model is a normal Whisper checkpoint."""
    encoder = model.get_encoder()
    encoder.embed_positions = encoder._full_positions
    encoder.config.max_source_positions = encoder._full_length


def log_mel(feature_extractor, audio: list) -> torch.Tensor:
    """Batch of log-mel features padded to the longest clip plus a short tail, with an even frame count."""
    tail = np.zeros(TAIL_FRAMES * 160, dtype=np.float32)
    feats = feature_extractor([np.concatenate([a, tail]) for a in audio], sampling_rate=16000, padding="longest",
                              truncation=False, return_tensors="pt").input_features
    frames = min(feats.shape[-1], 3000)
    frames -= frames % 2
    return feats[..., :frames]


def token_limits(audio: list) -> list:
    """Most tokens a clip of this length can honestly need, which stops a decoder stuck repeating itself."""
    return [int(len(a) / 16000 * TOKENS_PER_SECOND) + 10 for a in audio]


@torch.inference_mode()
def greedy_decode(model, features: torch.Tensor, prompt: list, eos: int, limits: list) -> list:
    """Plain greedy loop on the decoder. Whisper's own generate() pads everything back to 30 s.

    ``prompt`` is one token list for the whole batch, or one list per clip (a context prompt). Lists of different
    lengths are padded on the left and masked, with positions counted from each clip's first real token, so a clip
    decodes the same in a batch as alone.
    """
    device = features.device
    encoded = model.get_encoder()(features).last_hidden_state
    batch = encoded.shape[0]
    rows = [list(p) for p in prompt] if prompt and isinstance(prompt[0], (list, tuple)) else [list(prompt)] * batch
    width = max(len(r) for r in rows)
    mask = positions = None
    if any(len(r) != width for r in rows):
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        rows = [[eos] * (width - len(r)) + r for r in rows]
    room = getattr(model.config, "max_target_positions", 448) - width  # the decoder has 448 positions in all
    limits = [max(1, min(n, room)) for n in limits]
    tokens = torch.tensor(rows, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    caps = torch.tensor(limits, device=device)
    out, cache, step = [], None, tokens
    decoder, head = model.get_decoder(), model.proj_out
    for count in range(max(limits)):
        extra = {} if mask is None else {"attention_mask": mask, "position_ids": positions}
        result = decoder(input_ids=step, encoder_hidden_states=encoded, past_key_values=cache, use_cache=True, **extra)
        cache = result.past_key_values
        next_id = head(result.last_hidden_state[:, -1]).argmax(-1)
        next_id = next_id.masked_fill(finished, eos)
        out.append(next_id)
        finished |= (next_id == eos) | (count + 1 >= caps)
        if finished.all():
            break
        step = next_id[:, None]
        if mask is not None:
            mask = torch.cat([mask, mask.new_ones(batch, 1)], dim=1)
            positions = positions[:, -1:] + 1
    return torch.stack(out, dim=1).tolist()


def merge_adapters(model, adapters: list):
    """``model`` with one LoRA adapter merged in, or with the mean of several adapters' deltas (an average of
    independently trained readers, log.md 5 Nov 2026), exactly as ``export_models.merge_mean`` makes the LLM soup."""
    if not adapters:
        return model
    if len(adapters) == 1:
        from peft import PeftModel
        return PeftModel.from_pretrained(model, adapters[0]).merge_and_unload().eval()
    from .export_models import merge_mean
    return merge_mean(model, adapters).eval()


class Whisper:
    """Any Whisper checkpoint, optionally with a fine-tuned LoRA adapter merged into it. ``adapter`` may join several
    adapters of the same base with "+": their deltas are averaged into one model of the same size."""

    def __init__(self, name: str, adapter: str = None):
        from transformers import AutoProcessor, WhisperForConditionalGeneration
        # GPU: float16 as everywhere else. CPU (only a smoke test of the offline package): the LLM's CPU dtype, float32 unless
        # LIFEMATE_CPU_DTYPE says otherwise (bfloat16 lets both models fit in 16 GB of RAM).
        from .models import device_and_dtype
        self.device, self.dtype = device_and_dtype()
        adapters = [a for a in (adapter or "").split("+") if a]
        self.processor = AutoProcessor.from_pretrained(adapters[0] if adapters else name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=self.dtype).to(self.device).eval()
        self.model = merge_adapters(self.model, adapters)
        enable_short_context(self.model)
        tok = self.processor.tokenizer
        tok.set_prefix_tokens(language="vi", task="transcribe")
        self.prompt = tok.prefix_tokens
        self.eos = tok.eos_token_id

    def prompt_tokens(self, text: str = "") -> list:
        """Decoder start for one clip: Whisper's previous-text prompt when there is a context text, then the usual prefix."""
        if not text:
            return list(self.prompt)
        tok = self.processor.tokenizer
        ids = tok.encode(" " + text.strip(), add_special_tokens=False)[:PROMPT_TOKENS]
        return [tok.convert_tokens_to_ids("<|startofprev|>")] + ids + list(self.prompt)

    def transcribe(self, paths: list, batch_size: int = 16, prompts: list = None) -> list:
        """``prompts``: an optional context text per clip ("" for none)."""
        audio = [read_audio(p) for p in paths]
        starts = [self.prompt_tokens(t) for t in prompts] if prompts else None
        out = [""] * len(paths)
        for index in _batches(audio, batch_size):
            part = [audio[i] for i in index]
            feats = log_mel(self.processor.feature_extractor, part).to(self.device, dtype=self.dtype)
            start = [starts[i] for i in index] if starts else self.prompt
            with torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else contextlib.nullcontext():
                ids = greedy_decode(self.model, feats, start, self.eos, token_limits(part))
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
