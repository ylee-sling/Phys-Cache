"""``Dataset`` / ``DataLoader`` pipelines for training and evaluation splits.

All splits - simulated trajectories and ERA5 windows alike - reach the model
through a ``torch.utils.data.DataLoader`` built by ``make_loader``:

* ``num_workers`` worker processes read and collate batches,
* on CUDA the batches are collated into pinned (page-locked) host memory
  (``pin_memory=True``) and the workers stay alive between epochs
  (``persistent_workers=True``),
* ``to_device`` moves a batch with ``non_blocking=True``, so the copy overlaps
  with the kernels that are still running.

On the CPU, pinning is switched off (PyTorch would only warn that there is no
accelerator to pin for).
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from .runtime import to_device

Tensor = torch.Tensor


class TrajectoryDataset(Dataset):
    """Map-style dataset over stored trajectories.

    ``split`` maps names to tensors with a common leading trajectory axis, e.g.
    ``{"fields": [n, T, C, H, W], "vel": [n, T, 2, h, w]}``; item ``i`` is the
    dict of the i-th slices.
    """

    def __init__(self, split: Dict[str, Tensor]):
        self.split = {k: v for k, v in split.items() if isinstance(v, torch.Tensor)}
        sizes = {v.shape[0] for v in self.split.values()}
        if len(sizes) != 1:
            raise ValueError(f"all tensors of a split must share the leading axis, got sizes {sorted(sizes)}")
        self.n = sizes.pop()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> Dict[str, Tensor]:
        return {k: v[i] for k, v in self.split.items()}


class ReplacementBatchSampler:
    """Endless stream of index batches drawn with replacement from a given generator.

    The training loop shares this generator with its other host-side draws
    (augmentation, prefix lengths).  With ``num_workers=0`` an index batch is
    drawn exactly when the loop asks for the next batch, which reproduces the
    sampling order of the original in-memory training loop bit for bit; with
    worker processes the indices are drawn ahead of time (prefetching), which is
    still deterministic but a different random stream.
    """

    def __init__(self, n: int, batch_size: int, generator: torch.Generator):
        self.n, self.batch_size, self.generator = n, batch_size, generator

    def __iter__(self) -> Iterator[List[int]]:
        while True:
            yield torch.randint(0, self.n, (self.batch_size,), generator=self.generator).tolist()


def make_loader(dataset: Dataset, batch_size: Optional[int] = None, shuffle: bool = False, drop_last: bool = False,
                batch_sampler: Optional[Any] = None, num_workers: int = 0,
                device: Optional[torch.device] = None, seed: int = 0) -> DataLoader:
    """DataLoader with pinned memory and persistent workers where they apply.

    ``device`` is where the batches will be moved; pinning is enabled for CUDA
    targets only.  The loader owns a private generator (shuffling, worker
    seeds), so creating or iterating it never advances the global RNG.
    """
    pin = device is not None and device.type == "cuda"
    kwargs: Dict[str, Any] = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0,
                                  generator=torch.Generator().manual_seed(seed))
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler, **kwargs)
    return DataLoader(dataset, batch_size=batch_size or len(dataset), shuffle=shuffle, drop_last=drop_last, **kwargs)


def endless(loader: DataLoader) -> Iterator[Any]:
    """Iterate a loader forever (a new epoch starts when the previous one is exhausted)."""
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            raise ValueError("the DataLoader produced no batch (dataset smaller than the batch size?)")


def split_to_device(split: Dict[str, Tensor], device: torch.device, num_workers: int = 0,
                    batch_size: Optional[int] = None) -> Dict[str, Tensor]:
    """Load a whole evaluation split through a DataLoader and return it on ``device``.

    Used for splits that are small enough to stay on the accelerator for the
    whole evaluation (the simulated benchmark): the cache policies are then
    compared on identical device tensors without any further host traffic.
    """
    loader = make_loader(TrajectoryDataset(split), batch_size=batch_size, num_workers=num_workers, device=device)
    parts: Dict[str, List[Tensor]] = {}
    for batch in loader:
        for k, v in to_device(batch, device).items():
            parts.setdefault(k, []).append(v)
    out = {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in parts.items()}
    out.update({k: v for k, v in split.items() if not isinstance(v, torch.Tensor)})
    return out
