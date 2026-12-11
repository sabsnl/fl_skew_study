import copy
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision.transforms import functional as TF


class MixedFeatureSubset(Dataset):
    """Wraps a dataset subset with per-sample rotation angles (e.g., majority angle + mixed others)."""

    def __init__(
        self,
        base_dataset: Dataset,
        indices: List[int],
        angles_deg: List[float],
        dominant_angle: float = 0.0,
        majority_ratio: float = 0.8,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.angles_deg = [float(a) for a in angles_deg]
        self.dominant_angle = float(dominant_angle)
        self.majority_ratio = float(majority_ratio)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x, y = self.base_dataset[self.indices[idx]]
        angle = self.angles_deg[idx]
        if angle != 0.0:
            x = TF.rotate(x, angle=angle)
        return x, int(y)


def _get_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, "targets"):
        t = dataset.targets
        if isinstance(t, torch.Tensor):
            return t.cpu().numpy()
        return np.asarray(t)
    return np.array([int(dataset[i][1]) for i in range(len(dataset))])


def _default_angle_pool(max_angle_deg: float, num_regimes: int = 4) -> List[float]:
    if max_angle_deg == 0.0:
        return [0.0]
    regimes = max(2, num_regimes)
    return [float(a) for a in np.linspace(0.0, float(max_angle_deg), regimes)]


def _assign_majority_mixed_angles(
    count: int,
    dominant_angle: float,
    angle_pool: List[float],
    majority_ratio: float,
    rng: np.random.Generator,
) -> List[float]:
    assert 0.0 < majority_ratio <= 1.0, f"majority_ratio must be in (0, 1], got {majority_ratio}"
    other_angles = [a for a in angle_pool if not np.isclose(a, dominant_angle)]

    n_majority = int(round(count * majority_ratio))
    n_majority = min(max(n_majority, 0), count)
    n_other = count - n_majority

    assigned = [float(dominant_angle)] * n_majority
    if n_other > 0:
        if len(other_angles) > 0:
            chosen = rng.choice(other_angles, size=n_other, replace=True)
            assigned.extend(float(a) for a in chosen)
        else:
            assigned.extend([float(dominant_angle)] * n_other)

    rng.shuffle(assigned)
    return assigned


def split_iid_balanced(
    dataset: Dataset, num_clients: int = 10, seed: int = 42
) -> Dict[int, Dataset]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)

    samples_per_client = len(dataset) // num_clients
    trimmed = indices[: samples_per_client * num_clients]
    chunks = np.split(trimmed, num_clients)
    return {cid: Subset(dataset, chunk.tolist()) for cid, chunk in enumerate(chunks)}


def split_label_skew_balanced(
    dataset: Dataset,
    num_clients: int = 10,
    alpha: float = 0.5,
    seed: int = 42,
) -> Dict[int, Dataset]:
    """Dirichlet Dir(alpha) label skew while enforcing equal sample counts per client."""
    rng = np.random.default_rng(seed)
    targets = _get_targets(dataset)
    classes = np.unique(targets)
    num_classes = len(classes)

    per_class_indices = [
        rng.permutation(np.where(targets == c)[0]).tolist() for c in classes
    ]

    class_priors = rng.dirichlet(alpha=np.full(num_classes, alpha), size=num_clients)
    client_pools: List[List[int]] = [[] for _ in range(num_clients)]

    for c_idx in range(num_classes):
        pool = per_class_indices[c_idx]
        proportions = class_priors[:, c_idx]
        proportions = proportions / proportions.sum()
        counts = rng.multinomial(len(pool), proportions)

        start = 0
        for cid in range(num_clients):
            take = int(counts[cid])
            if take > 0:
                client_pools[cid].extend(pool[start : start + take])
                start += take

    target_size = min(len(p) for p in client_pools)
    for cid in range(num_clients):
        rng.shuffle(client_pools[cid])
        if len(client_pools[cid]) > target_size:
            excess = client_pools[cid][target_size:]
            client_pools[cid] = client_pools[cid][:target_size]
            for idx_item in excess:
                for other_cid in range(num_clients):
                    if len(client_pools[other_cid]) < target_size:
                        client_pools[other_cid].append(idx_item)
                        break

    final_size = min(len(p) for p in client_pools)
    return {
        cid: Subset(dataset, client_pools[cid][:final_size])
        for cid in range(num_clients)
    }


def split_feature_skew_balanced(
    dataset: Dataset,
    num_clients: int = 10,
    max_angle_deg: float = 45.0,
    majority_ratio: float = 0.8,
    num_regimes: int = 4,
    seed: int = 42,
) -> Dict[int, Dataset]:
    """Balanced client subsets where each client has a majority of one rotation regime + mixed others."""
    rng = np.random.default_rng(seed)
    base_splits = split_iid_balanced(dataset, num_clients=num_clients, seed=seed)
    angle_pool = _default_angle_pool(max_angle_deg=max_angle_deg, num_regimes=num_regimes)

    result: Dict[int, Dataset] = {}
    for cid in range(num_clients):
        dom_angle = angle_pool[cid % len(angle_pool)]
        idxs = base_splits[cid].indices
        angles = _assign_majority_mixed_angles(
            count=len(idxs),
            dominant_angle=dom_angle,
            angle_pool=angle_pool,
            majority_ratio=majority_ratio,
            rng=rng,
        )
        result[cid] = MixedFeatureSubset(
            base_dataset=dataset,
            indices=idxs,
            angles_deg=angles,
            dominant_angle=dom_angle,
            majority_ratio=majority_ratio,
        )
    return result


def split_quantity_skew_powerlaw(
    dataset: Dataset,
    num_clients: int = 10,
    exponent: float = 1.5,
    min_samples: int = 300,
    seed: int = 42,
) -> Dict[int, Dataset]:
    """Power-law client dataset sizes with a minimum sample floor per client."""
    total_n = len(dataset)
    assert min_samples * num_clients <= total_n, (
        f"min_samples * num_clients ({min_samples * num_clients}) exceeds dataset size ({total_n})."
    )

    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_clients + 1, dtype=np.float64)
    weights = ranks ** (-float(exponent))
    weights /= weights.sum()

    remaining = total_n - min_samples * num_clients
    extra_counts = rng.multinomial(remaining, weights)
    sizes = [int(min_samples + extra_counts[i]) for i in range(num_clients)]
    rng.shuffle(sizes)

    perm = rng.permutation(total_n).tolist()
    splits: Dict[int, Dataset] = {}
    cursor = 0
    for cid, sz in enumerate(sizes):
        splits[cid] = Subset(dataset, perm[cursor : cursor + sz])
        cursor += sz
    return splits


def apply_feature_shift_to_splits(
    splits: Dict[int, Dataset],
    max_angle_deg: float = 45.0,
    majority_ratio: float = 0.8,
    num_regimes: int = 4,
    seed: int = 42,
) -> Dict[int, Dataset]:
    """Apply majority-plus-mixed feature shifts on top of an existing split (e.g., for combined skew)."""
    rng = np.random.default_rng(seed)
    angle_pool = _default_angle_pool(max_angle_deg=max_angle_deg, num_regimes=num_regimes)
    num_clients = len(splits)

    shifted: Dict[int, Dataset] = {}
    for cid, ds in splits.items():
        dom_angle = angle_pool[cid % len(angle_pool)]
        if isinstance(ds, Subset):
            angles = _assign_majority_mixed_angles(
                count=len(ds.indices),
                dominant_angle=dom_angle,
                angle_pool=angle_pool,
                majority_ratio=majority_ratio,
                rng=rng,
            )
            shifted[cid] = MixedFeatureSubset(
                base_dataset=ds.dataset,
                indices=ds.indices,
                angles_deg=angles,
                dominant_angle=dom_angle,
                majority_ratio=majority_ratio,
            )
        elif isinstance(ds, MixedFeatureSubset):
            extra_angles = _assign_majority_mixed_angles(
                count=len(ds.indices),
                dominant_angle=dom_angle,
                angle_pool=angle_pool,
                majority_ratio=majority_ratio,
                rng=rng,
            )
            combined_angles = [a + b for a, b in zip(ds.angles_deg, extra_angles)]
            shifted[cid] = MixedFeatureSubset(
                base_dataset=ds.base_dataset,
                indices=ds.indices,
                angles_deg=combined_angles,
                dominant_angle=ds.dominant_angle + dom_angle,
                majority_ratio=majority_ratio,
            )
        else:
            shifted[cid] = copy.deepcopy(ds)
    return shifted