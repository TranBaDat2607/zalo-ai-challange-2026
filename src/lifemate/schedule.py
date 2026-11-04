"""Learning-rate schedules that also finish their decay at the deadline when --max-hours ends a run before its last step.

``time_frac`` is the share of the time limit already used. exp9 hit its limit at 81% of the planned steps, with the rate
still at a tenth of its peak, so the last update was never annealed.
"""
import math


def progress(step: int, total: int, time_frac: float = 0.0) -> float:
    """Share of the decay done: by steps, or by time if that is further along."""
    return min(1.0, max(step / max(1, total), time_frac))


def cosine(step: int, warmup: int, total: int, peak: float, time_frac: float = 0.0) -> float:
    """Linear warmup, then cosine down to zero (the LLM)."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * progress(step - warmup, total - warmup, time_frac)))


def linear(step: int, warmup: int, total: int, peak: float, time_frac: float = 0.0, floor: float = 0.05) -> float:
    """Linear warmup, then linear decay to ``floor`` times the peak (Whisper)."""
    return peak * min(1.0, (step + 1) / warmup) * max(floor, 1 - progress(step, total, time_frac))
