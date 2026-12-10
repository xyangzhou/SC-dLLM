"""Train SC-dLLM or continue from an existing checkpoint."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from . import checkpoint
from .data import SCDLLMPackedDataset
from .model import load_sc_dllm_from_qwen
from .optim import build_sc_dllm_objective, optimizer_for, seed_all, update_sc_dllm
from .schedule import branches


def train_sc_dllm(cfg, qwen, data, output, resume=None, stop_step=None):
    output = Path(output)
    if resume is None and cfg.get("start_update", 0):
        raise ValueError("This continuation recipe requires --resume")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        rows_per_update = cfg["global_batch"]
        if rows_per_update % (cfg["microbatch"] * world):
            raise ValueError("Global batch must divide evenly into microbatches across ranks")
        rows = SCDLLMPackedDataset(data)
        model = load_sc_dllm_from_qwen(qwen, device=f"cuda:{local_rank}")
        model.config.history_conditioning = cfg["history_conditioning"]
        objective = build_sc_dllm_objective(model, cfg)
        sharded = cfg["parallel"] == "fsdp"
        optimizer = optimizer_for(objective if sharded else model, cfg)
        seed_all(cfg["training_seed"])
        step, cursor = 0, 0
        if resume is not None:
            if sharded:
                step, cursor, rng = checkpoint.restore_sharded(resume, objective, optimizer)
            else:
                step, cursor, rng = checkpoint.restore_dense(resume, model, optimizer)
            checkpoint.restore_rng(rng)
        if step < cfg.get("start_update", 0):
            raise ValueError("Checkpoint precedes the start of this continuation recipe")
        end = cfg["max_updates"] if stop_step is None else stop_step
        curriculum = branches(cfg)
        if end > cfg["max_updates"] or end <= step:
            raise ValueError("Stop step must follow the starting step and fit the recipe")
        if cursor + (end - step) * rows_per_update > rows.count:
            raise ValueError("The packed data ends before the requested stop step")
        for step in range(step + 1, end + 1):
            record = update_sc_dllm(objective, optimizer, rows.batch_at(cursor, rows_per_update),
                                    step, curriculum[step - 1], cfg)
            cursor += rows_per_update
            if rank == 0:
                print(json.dumps(dict(record, data_cursor=cursor)), flush=True)
            if step % cfg["save_every"] == 0 or step == end:
                if sharded:
                    checkpoint.save_sharded(output / f"step-{step:05d}.json",
                                            objective, optimizer, step, cursor)
                elif rank == 0:
                    checkpoint.save_dense(output / f"step-{step:05d}.pt",
                                          model, optimizer, step, cursor)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--qwen", required=True, help="Local Qwen weights directory")
    parser.add_argument("--data", type=Path, required=True, help="Packed .npy arrays directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-step", type=int)
    args = parser.parse_args()
    train_sc_dllm(json.loads(args.recipe.read_text()), args.qwen, args.data, args.output,
                  args.resume, args.stop_step)


if __name__ == "__main__":
    main()
