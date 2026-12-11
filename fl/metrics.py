from typing import Dict, List
import numpy as np
import torch


def _flatten_state(state: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten floating-point model parameters into a single 1D CPU vector."""
    vecs = [
        v.detach().cpu().float().view(-1)
        for v in state.values()
        if v.is_floating_point()
    ]
    return torch.cat(vecs)


def compute_weight_divergence_l2(
    new_global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
) -> float:
    """Mean L2 distance ||w_k - w_global_new||_2 across participating clients."""
    global_vec = _flatten_state(new_global_state)
    distances = [
        torch.norm(_flatten_state(state) - global_vec, p=2).item()
        for state in client_states
    ]
    return float(np.mean(distances))


def compute_update_cosine_similarity(
    old_global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
    eps: float = 1e-12,
) -> float:
    """Mean pairwise cosine similarity across client weight updates delta_w_k = w_k - w_old."""
    num_clients = len(client_states)
    if num_clients < 2:
        return 1.0

    old_vec = _flatten_state(old_global_state)
    updates = []
    for state in client_states:
        delta = _flatten_state(state) - old_vec
        norm = torch.norm(delta, p=2).clamp_min(eps)
        updates.append(delta / norm)

    # Stack normalized update vectors: shape (K, D) -> Gram matrix (K, K)
    mat = torch.stack(updates, dim=0)
    sim_matrix = mat @ mat.T

    # Extract strictly upper-triangular off-diagonal pairs (i < j)
    triu_indices = torch.triu_indices(num_clients, num_clients, offset=1)
    pairwise_sims = sim_matrix[triu_indices[0], triu_indices[1]]
    return float(pairwise_sims.mean().item())