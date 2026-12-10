"""Contiguous batches of pretokenized, packed training rows."""

from pathlib import Path

import numpy as np
import torch


class SCDLLMPackedDataset:
    def __init__(self, directory):
        directory = Path(directory)
        self.arrays = {
            name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("input_ids", "labels", "segment_ids", "nonpad")
        }
        self.count = len(self.arrays["input_ids"])

    def batch_at(self, cursor, count):
        if cursor < 0 or count <= 0 or cursor + count > self.count:
            raise IndexError("Packed-row batch extends beyond the dataset")
        return {
            name: torch.from_numpy(np.array(array[cursor:cursor + count], copy=True)).to(
                dtype=torch.bool if name == "nonpad" else torch.long)
            for name, array in self.arrays.items()
        }
