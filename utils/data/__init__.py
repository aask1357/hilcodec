import typing as tp
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torch.utils.data.distributed import DistributedSampler

from .audio import Dataset, DatasetPreprocessed, collate
from .directories import DirectoriesDataset

from utils import HParams


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataset_dataloader(
    hps: HParams,
    mode: str,
    keys: tp.List[str],
    textprocessor = None,
    n_gpus: int = 1,
    rank: int = 0,
) -> tp.Tuple[TorchDataset, DataLoader]:
    _collate = None
    dataset = hps.data.dataset
    if isinstance(dataset, HParams) or isinstance(dataset, dict):
        dataset = dataset[mode]
    
    if dataset == "Dataset":
        _Dataset, _collate = Dataset, collate
    elif dataset == "DatasetPreprocessed":
        _Dataset, _collate = DatasetPreprocessed, collate
    elif dataset == "DirectoriesDataset":
        _Dataset = DirectoriesDataset
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    hp = hps.train
    batch_size = getattr(hp, "batch_size", -1)
    num_workers = getattr(hp, "num_workers", -1)
    drop_last = getattr(hp, f"drop_last", False)
    persistent_workers = getattr(hp, "persistent_workers", False)
    if mode == "valid":
        hp_valid = getattr(hps, "valid", {})
        batch_size = getattr(hp_valid, "batch_size", batch_size)
        num_workers = getattr(hp_valid, "num_workers", num_workers)
        drop_last = getattr(hp_valid, "drop_last", drop_last)
    elif mode == "infer":
        hp_infer = getattr(hps, "infer", {})
        batch_size = getattr(hp_infer, "batch_size", 1)
        num_workers = getattr(hp_infer, "num_workers", 0)     # Since we don't infer many samples at once, set num_workers=0
        drop_last = False
        # set segment_size to None
        segment_size = getattr(hps.data, "segment_size", None)
        hps.data["segment_size"] = None
    elif mode == "pesq":
        hp_pesq = getattr(hps, "pesq", {})
        batch_size = getattr(hp_pesq, "batch_size", getattr(hp, "pesq_batch_size", -1))
        num_workers = getattr(hp_pesq, "num_workers", num_workers)
        drop_last = False
        persistent_workers = getattr(hp_pesq, "persistent_workers", persistent_workers)
        # set segment_size to None
        segment_size = getattr(hps.data, "segment_size", None)
        hps.data["segment_size"] = None
    elif mode != "train":
        raise ValueError(f"Unknown dataset mode: {mode}")

    if num_workers <= 0:
        persistent_workers = False      # DataLoader raises an error otherwise
    if mode == "train" and _Dataset is not DirectoriesDataset:
        # Persistent workers keep their own copy of the dataset, so they wouldn't see
        # dataset.shuffle() and every epoch would have the same order.
        # DirectoriesDataset draws files at random and doesn't need shuffle().
        persistent_workers = False

    dataset = _Dataset(hps.data, keys, textprocessor=textprocessor,
                       mode=mode, batch_size=batch_size*n_gpus, verbose=(rank==0))
    # Workers are seeded from this generator. Every rank sets the same global seed,
    # so without a rank-dependent generator DirectoriesDataset (which ignores the
    # sampler's index and draws files at random) returns the same clips on all GPUs.
    generator = torch.Generator()
    generator.manual_seed(getattr(hp, "seed", 0) * n_gpus + rank)
    sampler = DistributedSampler(
        dataset, num_replicas=n_gpus, rank=rank, shuffle=False,
        drop_last=drop_last)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, sampler=sampler,
        num_workers=num_workers, collate_fn=_collate, worker_init_fn=seed_worker,
        persistent_workers=persistent_workers, generator=generator,
        pin_memory=getattr(hp, "pin_memory", False)
    )

    if mode == "pesq" or mode == "infer":
        # restore segment_size, in case of using segment_size in other modes
        hps.data["segment_size"] = segment_size
    
    return dataset, dataloader
