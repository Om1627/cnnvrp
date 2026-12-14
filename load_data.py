from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def split_depot_sequence(seq: np.ndarray) -> list[list[int]]:
    """Split a depot-separated sequence [0, c1, c2, 0, c3, ..., 0] into non-empty customer routes."""
    valid = seq[seq >= 0]
    routes = []
    current = []
    for node in valid.tolist():
        if node == 0:
            if current:
                routes.append(current)
                current = []
        else:
            current.append(node)
    if current:
        routes.append(current)
    return routes


def augment_route_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Apply ViAR Section 2.3 route-equivalence augmentation:
    randomly shuffle route order and reverse each route with probability 0.5.
    """
    routes = split_depot_sequence(seq)
    order = rng.permutation(len(routes))
    augmented = [0]
    for idx in order:
        route = routes[idx]
        if rng.random() < 0.5:
            route = route[::-1]
        augmented.extend(route)
        augmented.append(0)
    return np.asarray(augmented, dtype=np.int64)


def verify_sequence_feasible(
    seq: np.ndarray,
    norm_demands: np.ndarray,
    num_customers: int,
) -> tuple[bool, str]:
    """Verify a depot-separated route sequence visits every customer once within capacity 1.0."""
    routes = split_depot_sequence(seq)
    visited = []
    for r_idx, route in enumerate(routes):
        load = float(norm_demands[route].sum())
        if load > 1.0 + 1e-5:
            return False, f"Route {r_idx} exceeds normalized capacity: {load:.4f} > 1.0"
        visited.extend(route)

    if len(visited) != num_customers:
        return False, f"Visited {len(visited)} customers, expected {num_customers}"
    if set(visited) != set(range(1, num_customers + 1)):
        return False, "Visited set does not match 1..N exactly"
    return True, "ok"


class ViARInstanceDataset(Dataset):
    """
    Memory-safe Dataset for ViAR instances (scales cleanly to 100, 1,000, or more instances).
    Reads raw instance arrays lazily via memmap and pairs them with 5-channel 128x128 images.
    """

    def __init__(
        self,
        npz_path: str | Path,
        channel_source: str | Path,
        indices: Optional[np.ndarray] = None,
        augment_routes: bool = False,
        seed: int = 42,
    ):
        self.npz_path = Path(npz_path)
        self.channel_source = Path(channel_source)
        self.augment_routes = augment_routes
        self.rng = np.random.default_rng(seed)

        self._npz = np.load(self.npz_path, mmap_mode="r", allow_pickle=False)
        required = {"depot", "locations", "demands", "capacities"}
        missing = required - set(self._npz.files)
        if missing:
            raise KeyError(f"Missing keys in {self.npz_path}: {sorted(missing)}")

        self.depots = self._npz["depot"]
        self.locations = self._npz["locations"]
        self.demands = self._npz["demands"]
        self.capacities = self._npz["capacities"]
        self.has_labels = "sequences" in self._npz.files
        self.sequences = self._npz["sequences"] if self.has_labels else None
        self.seq_lengths = self._npz["seq_lengths"] if "seq_lengths" in self._npz.files else None
        self.costs = self._npz["costs"] if "costs" in self._npz.files else None

        total_instances = len(self.depots)
        self.indices = (
            np.arange(total_instances, dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )

        self._channels_mmap = None
        self._channel_files = None
        if self.channel_source.is_file() and self.channel_source.suffix.lower() == ".npy":
            self._channels_mmap = np.load(self.channel_source, mmap_mode="r")
            if len(self._channels_mmap) != total_instances:
                raise ValueError(
                    f"Mismatch: {self.channel_source} has {len(self._channels_mmap)} images, "
                    f"but {self.npz_path} has {total_instances} instances."
                )
        elif self.channel_source.is_dir():
            combined_candidate = self.channel_source / "channels_dataset.npy"
            if combined_candidate.is_file():
                arr = np.load(combined_candidate, mmap_mode="r")
                if len(arr) == total_instances:
                    self._channels_mmap = arr

            if self._channels_mmap is None:
                files = sorted(
                    self.channel_source.glob("instance_*_channels.npy"),
                    key=lambda p: (
                        int(p.stem.split("_")[1])
                        if len(p.stem.split("_")) >= 2 and p.stem.split("_")[1].isdigit()
                        else p.stem
                    ),
                )
                if len(files) != total_instances:
                    raise ValueError(
                        f"Expected {total_instances} instance_*_channels.npy files in "
                        f"'{self.channel_source}', found {len(files)}."
                    )
                self._channel_files = files
        else:
            raise FileNotFoundError(
                f"Channel source '{self.channel_source}' must be a .npy file or directory."
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[pos])

        if self._channels_mmap is not None:
            image = np.array(self._channels_mmap[idx], dtype=np.float32, copy=True)
        else:
            image = np.load(self._channel_files[idx]).astype(np.float32)

        depot = np.asarray(self.depots[idx], dtype=np.float32).reshape(1, 2)
        customers = np.asarray(self.locations[idx], dtype=np.float32)
        coords = np.vstack((depot, customers))

        cap = float(self.capacities[idx]) if self.capacities.ndim > 0 else float(self.capacities)
        cust_demands = np.asarray(self.demands[idx], dtype=np.float32) / cap
        norm_demands = np.concatenate(([0.0], cust_demands)).astype(np.float32)

        item = {
            "index": torch.tensor(idx, dtype=torch.long),
            "image": torch.from_numpy(image),
            "coords": torch.from_numpy(coords),
            "norm_demands": torch.from_numpy(norm_demands),
        }

        if self.has_labels:
            raw_seq = np.asarray(self.sequences[idx], dtype=np.int64)
            if self.seq_lengths is not None:
                raw_seq = raw_seq[: int(self.seq_lengths[idx])]
            else:
                raw_seq = raw_seq[raw_seq >= 0]

            seq = augment_route_sequence(raw_seq, self.rng) if self.augment_routes else raw_seq
            item["sequence"] = torch.from_numpy(seq.astype(np.int64))
            if self.costs is not None:
                item["expert_cost"] = torch.tensor(float(self.costs[idx]), dtype=torch.float32)

        return item


def collate_viar_batch(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate ViAR instances, padding variable-length route sequences with -1."""
    out = {
        "index": torch.stack([b["index"] for b in batch]),
        "image": torch.stack([b["image"] for b in batch]),
        "coords": torch.stack([b["coords"] for b in batch]),
        "norm_demands": torch.stack([b["norm_demands"] for b in batch]),
    }

    if "sequence" in batch[0]:
        max_len = max(len(b["sequence"]) for b in batch)
        padded = torch.full((len(batch), max_len), -1, dtype=torch.long)
        for i, b in enumerate(batch):
            seq = b["sequence"]
            padded[i, : len(seq)] = seq
        out["sequence"] = padded

    if "expert_cost" in batch[0]:
        out["expert_cost"] = torch.stack([b["expert_cost"] for b in batch])

    return out
