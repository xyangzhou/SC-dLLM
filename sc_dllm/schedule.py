"""Branch ordering and learning-rate schedules for the SC-dLLM recipes."""

import math
import random


def branches(cfg):
    seed = cfg["curriculum_seed"]
    rng = random.Random(seed)
    result = ["D"] * 1000
    for size in ((2000, 3000) if cfg["parallel"] == "fsdp" else (5000,)):
        tail = ["D"] * (size // 2) + ["BB_IID"] * (size // 2)
        rng.shuffle(tail)
        result.extend(tail)
    fraction = cfg.get("d_fraction", 0.5)
    interval_size = 250
    for interval, start in enumerate(range(6000, cfg["max_updates"], interval_size)):
        positions = list(range(interval_size))
        random.Random(seed + interval).shuffle(positions)
        count = int((interval + 1) * interval_size * fraction) - int(interval * interval_size * fraction)
        discrete = set(positions[:count])
        result.extend("D" if i in discrete else "BB_IID"
                      for i in range(min(interval_size, cfg["max_updates"] - start)))
    return result


def learning_rate(cfg, step):
    rate = cfg["learning_rate"]
    if cfg["parallel"] == "fsdp":
        if step <= 500:
            return rate * step / 500
        if step > 3000:
            return 1e-6 + 0.5 * (rate - 1e-6) * (1 + math.cos(math.pi * (step - 3000) / 3000))
    warmup = cfg.get("warmup_updates", 0)
    return rate * step / warmup if step < warmup else rate
