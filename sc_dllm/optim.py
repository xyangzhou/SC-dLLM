"""Same-position CE updates with one globally seeded corruption plan."""

from contextlib import nullcontext
from functools import partial
import random

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.fsdp import BackwardPrefetch, FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from .corruption import _eligible_response, prepare_full_bb_plan, prepare_plan
from .model import SCDLLMTimeConditioner, exact_ce
from .schedule import learning_rate


def make_plan(batch, step, branch):
    ids, labels, segments = (batch[name] for name in ("input_ids", "labels", "segment_ids"))
    hybrid = torch.Generator().manual_seed(84242 + step * 1013)
    if branch == "BB_IID":
        return prepare_full_bb_plan(ids, labels, segments, hybrid)
    if branch != "D":
        raise ValueError(f"Unknown training branch: {branch}")
    if not _eligible_response(ids, labels, segments, 151665).any():
        raise ValueError("The packed batch has no training labels")
    base = torch.Generator().manual_seed(42 + step * 1009)
    while True:
        plan = prepare_plan(ids, labels, segments, "D", base, hybrid)
        if plan["count"]:
            return plan


def microplans(plan, original_rows, microbatch, branch):
    views = 2 if branch == "D" else 1
    expanded = original_rows * views
    for start in range(0, original_rows, microbatch):
        stop = min(start + microbatch, original_rows)
        indices = torch.cat([torch.arange(start + view * original_rows, stop + view * original_rows)
                             for view in range(views)])
        part = {key: (value[indices] if isinstance(value, torch.Tensor) and value.ndim
                      and value.shape[0] == expanded else value)
                for key, value in plan.items()}
        part["count"] = int(part["prediction_mask"].sum())
        yield part


class SCDLLMTrainingObjective(nn.Module):
    def __init__(self, student, chunk_size):
        super().__init__()
        self.student = student
        self.chunk_size = chunk_size

    def forward(self, part):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.student.prepared_hidden(part)
            return exact_ce(self.student, hidden, part, self.chunk_size)


def build_sc_dllm_objective(model, cfg):
    objective = SCDLLMTrainingObjective(model, cfg["exact_ce_chunk_size"])
    if cfg["parallel"] == "fsdp":
        strategy = ShardingStrategy.FULL_SHARD if dist.get_world_size() > 1 else ShardingStrategy.NO_SHARD
        return FSDP(objective, sharding_strategy=strategy,
                    auto_wrap_policy=partial(transformer_auto_wrap_policy,
                        transformer_layer_cls={type(model.model.layers[0]), SCDLLMTimeConditioner}),
                    device_id=torch.cuda.current_device(), limit_all_gathers=True,
                    backward_prefetch=BackwardPrefetch.BACKWARD_POST, forward_prefetch=False,
                    use_orig_params=False, sync_module_states=True)
    return DistributedDataParallel(
        objective,
        device_ids=[torch.cuda.current_device()], find_unused_parameters=True,
        broadcast_buffers=False, gradient_as_bucket_view=True,
    )


def optimizer_for(model, cfg):
    return torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                             betas=tuple(cfg["betas"]), eps=cfg["eps"],
                             weight_decay=cfg["weight_decay"], fused=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_sc_dllm(objective, optimizer, batch, step, branch, cfg):
    """Accumulate the global loss denominator across all labels and D views."""
    rank, world = dist.get_rank(), dist.get_world_size()
    objective.train()
    plan = make_plan(batch, step, branch)
    denominator = int(plan["count"])
    if not denominator:
        raise ValueError("The packed batch has no training labels")
    parts = list(microplans(plan, len(batch["input_ids"]), cfg["microbatch"], branch))[rank::world]
    optimizer.zero_grad(set_to_none=True)
    sharded = isinstance(objective, FSDP)
    rate = learning_rate(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = rate
    keys = ("hard_ce_sum", "soft_ce_sum", "hard_count", "soft_count", "count")
    totals = dict.fromkeys(keys, 0)
    for index, part in enumerate(parts):
        sync = objective.no_sync() if not sharded and index < len(parts) - 1 else nullcontext()
        with sync:
            loss_sum, metrics = objective(part)
            (world * loss_sum / denominator).backward()
        for key in keys:
            totals[key] += metrics[key]
        del loss_sum, metrics
    if sharded:
        grad = objective.clip_grad_norm_(cfg["max_grad_norm"])
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient at update {step}")
    else:
        grad = torch.nn.utils.clip_grad_norm_(objective.module.student.parameters(),
                                              cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    if sharded:
        optimizer.zero_grad(set_to_none=True)
    reduced = torch.tensor(list(totals.values()), dtype=torch.float64, device=grad.device)
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    totals = dict(zip(keys, reduced.cpu().tolist()))
    for key in ("hard_count", "soft_count", "count"):
        totals[key] = int(totals[key])
    return dict(step=step, branch=branch, **totals,
                loss=(totals["hard_ce_sum"] + totals["soft_ce_sum"]) / denominator,
                denominator=denominator, grad_norm=float(grad), learning_rate=rate)
