"""Pack pretokenized training records into block-aligned NumPy rows."""

import argparse
from pathlib import Path

import numpy as np


LAYOUT = {"input_ids": (np.int32, 151665), "labels": (np.int32, -100),
          "segment_ids": (np.int16, -1), "nonpad": (np.bool_, False)}


def pack_sc_dllm_records(records, output, rows):
    """Keep examples whole and preserve their token IDs and loss masks."""
    if rows < 1:
        raise ValueError("Pack at least one row")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    arrays = {name: np.lib.format.open_memmap(output / f"{name}.npy", mode="w+",
                                             dtype=dtype, shape=(rows, 2048))
              for name, (dtype, _) in LAYOUT.items()}
    buffers = {name: np.full(2048, fill, dtype=dtype) for name, (dtype, fill) in LAYOUT.items()}

    def finish_row(index):
        for name, (_, fill) in LAYOUT.items():
            arrays[name][index] = buffers[name]
            buffers[name].fill(fill)

    row = start = segment = 0
    for record in records:
        ids = np.asarray(record["input_ids"], dtype=np.int32)
        mask = np.asarray(record["loss_mask"], dtype=np.bool_)
        if not 0 < len(ids) <= 2048:
            raise ValueError("An example must fit in one packed row")
        padded = (len(ids) + 31) // 32 * 32
        if start + padded > 2048:
            finish_row(row)
            row += 1
            if row == rows:
                break
            start = segment = 0
        end = start + len(ids)
        buffers["input_ids"][start:end] = ids
        buffers["labels"][start:end] = np.where(mask, ids, -100)
        buffers["nonpad"][start:end] = True
        buffers["segment_ids"][start:start + padded] = segment
        start += padded
        segment += 1
    else:
        if row != rows - 1 or start == 0:
            raise ValueError("The record stream ended before filling the requested row count")
        finish_row(row)
    for array in arrays.values():
        array.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset")
    parser.add_argument("--revision")
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_dataset

    records = load_dataset(args.dataset, split="train", revision=args.revision, streaming=True)
    pack_sc_dllm_records(records.select_columns(["input_ids", "loss_mask"]), args.output, args.rows)


if __name__ == "__main__":
    main()
