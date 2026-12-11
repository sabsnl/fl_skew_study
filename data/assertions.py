from typing import Dict, List
import numpy as np
from torch.utils.data import Dataset, Subset
from data.splitters import MixedFeatureSubset, _get_targets


def assert_client_splits(
    splits: Dict[int, Dataset],
    base_dataset: Dataset,
    skew_type: str,
    expect_balanced_size: bool = True,
    ratio_tol: float = 0.05,
) -> None:
    """Validate sample counts, index bounds, label preservation, and majority feature proportions."""
    assert len(splits) > 0, "Client splits dictionary is empty."
    sizes = [len(ds) for ds in splits.values()]
    assert all(s > 0 for s in sizes), f"Found empty client split: {sizes}"

    if expect_balanced_size:
        assert len(set(sizes)) == 1, f"Expected equal client sizes for {skew_type}, got {sizes}"

    all_indices: List[int] = []
    targets = _get_targets(base_dataset)

    for cid, ds in splits.items():
        if isinstance(ds, Subset):
            idxs = ds.indices
        elif isinstance(ds, MixedFeatureSubset):
            idxs = ds.indices
            assert len(ds.angles_deg) == len(idxs), (
                f"Client {cid} angle count ({len(ds.angles_deg)}) != sample count ({len(idxs)})."
            )
            # Verify majority feature share on each client
            dom_matches = sum(
                1 for a in ds.angles_deg if np.isclose(a, ds.dominant_angle)
            )
            actual_ratio = dom_matches / max(len(ds.angles_deg), 1)
            expected_ratio = ds.majority_ratio
            assert abs(actual_ratio - expected_ratio) <= ratio_tol, (
                f"Client {cid} majority feature ratio {actual_ratio:.3f} outside "
                f"{expected_ratio:.3f} +/- {ratio_tol:.3f} (dom={ds.dominant_angle}°)."
            )
        else:
            idxs = list(range(len(ds)))

        assert len(idxs) > 0, f"Client {cid} has no indices."
        assert min(idxs) >= 0 and max(idxs) < len(base_dataset), (
            f"Client {cid} has out-of-bounds indices."
        )
        all_indices.extend(idxs)

        # Check label preservation on feature / combined skew
        if isinstance(ds, MixedFeatureSubset):
            sample_check = min(len(ds), 20)
            for i in range(sample_check):
                _, y_out = ds[i]
                y_orig = int(targets[ds.indices[i]])
                assert int(y_out) == y_orig, (
                    f"Label mismatch on client {cid} sample {i}: got {y_out}, expected {y_orig}"
                )

    print(
        f"[Assertion Passed] skew={skew_type} | clients={len(splits)} | "
        f"sizes={sizes if not expect_balanced_size else f'{sizes[0]} each'} | "
        f"total_assigned={len(all_indices)}"
    )