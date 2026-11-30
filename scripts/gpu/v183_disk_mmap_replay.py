"""Opt-in V183 exact FP32 replay on a disk-backed memory map.

RAM replay remains the default. This is a storage experiment for RAM-constrained
Kaggle sessions, not an algorithm change and not a performance guarantee.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil

from scripts.gpu.v140_training_recipe import available_host, replay_bytes
from scripts.gpu.v141_cpu_only_replay import CPUOnlyReplay

_GIB = 1024**3


def _filesystem_type(root:Path)->str|None:
    """Find underlying Linux mount type; never mistake tmpfs RAM for disk."""
    root=Path(root).resolve()
    candidate=None
    try:
        entries=Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    for row in entries:
        if " - " not in row:
            continue
        left,right=row.split(" - ",1)
        fields=left.split()
        fstype=right.split()[0] if right.split() else None
        if len(fields)<5 or not fstype:
            continue
        path=fields[4].replace("\\040"," ")
        mount=Path(path)
        if root==mount or mount in root.parents:
            if candidate is None or len(path)>len(candidate[0]):
                candidate=(path,fstype)
    return candidate[1] if candidate else None


def mmap_preflight(*, capacity: int, obs_dim: int, root: Path,
                   other_reserved_bytes: int = 6 * _GIB) -> dict:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Disk replay directory missing: {root}")
    if other_reserved_bytes < 0:
        raise ValueError("Negative disk reserve")
    if _filesystem_type(root) in {"tmpfs","ramfs","devtmpfs"}:
        raise OSError("V183 disk replay refuses RAM-backed tmpfs/ramfs mount")
    required = replay_bytes(capacity, obs_dim, compact=True)
    host = available_host()
    host_reserve = 4 * _GIB
    free_disk = shutil.disk_usage(root).free
    if host < host_reserve:
        raise MemoryError(f"V183 needs >= 4 GiB host RAM for transient minibatches, available {host/_GIB:.2f} GiB RAM")
    if free_disk < required + other_reserved_bytes:
        raise OSError(f"V183 disk replay needs {required/_GIB:.2f} GiB plus {other_reserved_bytes/_GIB:.1f} GiB disk reserve, available {free_disk/_GIB:.2f} GiB on disk {root}")
    return dict(backend="disk_mmap", capacity=capacity, obs_dim=obs_dim,
                required_gib=required/_GIB, host_available_gib=host/_GIB,
                host_reserve_gib=4, disk_free_gib=free_disk/_GIB,
                disk_reserve_gib=other_reserved_bytes/_GIB, memory_pass=True, disk_pass=True,
                root=str(root))


class MMapReplay(CPUOnlyReplay):
    """Exact same tensor API, dtype, ring updates and sampling as V141 CPUReplay.

    Every tensor is a writable file-backed CPU mapping; `sample()` inherited
    from CPUOnlyReplay loads only the selected batch into CPU/pinned GPU memory.
    Files are scratch space and are not full-state checkpoints.
    """
    def __init__(self, capacity, observation_shape, state_dim, seed=44,
                 device="cpu", continuous_dim=2, *, backing_dir: Path):
        import numpy as np
        import torch
        from uav_network.algorithms.core.replay import transition_shapes

        if str(device) != "cpu":
            raise ValueError("MMapReplay is disk-backed CPU storage, not GPU")
        if state_dim != math.prod(observation_shape):
            raise ValueError("state must equal flatten(obs)")
        if capacity < 1 or any(dim < 1 for dim in observation_shape):
            raise ValueError("invalid replay shape")
        self.capacity = int(capacity)
        self.index = self.size = 0
        self.device = torch.device("cpu")
        self.rng = torch.Generator(device="cpu").manual_seed(seed)
        self.pin_memory = False
        self._validated = False
        self.storage_location = "cpu_disk_mmap"
        self.backing_dir = Path(backing_dir).resolve()
        self.backing_dir.mkdir(parents=True, exist_ok=False)
        self.data = {}
        self._mapped = []
        self.backing_bytes = 0
        try:
            for name, shape in transition_shapes(observation_shape, state_dim, continuous_dim).items():
                if name in ("state", "next_state"):
                    continue
                dtype = np.int64 if name == "destination" else np.float32
                dims = (self.capacity, *shape)
                size_bytes = math.prod(dims) * np.dtype(dtype).itemsize
                path = self.backing_dir / f"{name}.bin"
                # Reserve physical disk blocks up front: lazy sparse files can
                # fail several hours into training as they become populated.
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                try:
                    os.posix_fallocate(fd, 0, size_bytes)
                finally:
                    os.close(fd)
                mapping = np.memmap(path, dtype=dtype, mode="r+", shape=dims)
                self._mapped.append(mapping)
                self.data[name] = torch.from_numpy(mapping)
                self.backing_bytes += size_bytes
        except BaseException:
            self._mapped.clear()
            self.data.clear()
            shutil.rmtree(self.backing_dir, ignore_errors=True)
            raise
        if self.backing_bytes != self.allocated_bytes:
            raise RuntimeError("Disk replay layout mismatch")

    def close(self):
        """Flush mapped data; caller may remove scratch files after the trainer exits."""
        for mapping in self._mapped:
            mapping.flush()


def replay_budget_for_backend(args,capacity:int,obs_dim:int)->dict:
    """Keep V140 RAM preflight untouched unless disk mmap is selected."""
    if getattr(args,"replay_backend","cpu_ram")=="disk_mmap":
        return mmap_preflight(capacity=capacity,obs_dim=obs_dim,
            root=args.replay_mmap_dir.parent,other_reserved_bytes=6*_GIB)
    from scripts.gpu.v140_training_recipe import replay_preflight
    return replay_preflight(capacity=capacity,obs_dim=obs_dim,
        device=args.replay_device,compact=args.compact_replay)


def make_replay_for_backend(args,capacity:int,obs_dim:int,state_dim:int):
    """Same transition storage contract, selectable RAM or disk-backed CPU."""
    if getattr(args,"replay_backend","cpu_ram")=="disk_mmap":
        return MMapReplay(capacity,(6,obs_dim),state_dim,seed=args.seed,
            device="cpu",continuous_dim=2,backing_dir=args.replay_mmap_dir)
    return CPUOnlyReplay(capacity,(6,obs_dim),state_dim,seed=args.seed,
        device="cpu",continuous_dim=2)
