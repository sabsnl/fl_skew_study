from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def aggregate_fedavg(
    client_states: List[Dict[str, torch.Tensor]],
    client_sizes: List[int],
) -> Dict[str, torch.Tensor]:
    total_samples = sum(client_sizes)
    agg_state: Dict[str, torch.Tensor] = {}

    for key in client_states[0].keys():
        first_val = client_states[0][key]
        if not first_val.is_floating_point():
            # Preserve integer buffers such as BatchNorm num_batches_tracked
            agg_state[key] = first_val.clone()
            continue

        agg_tensor = torch.zeros_like(first_val, dtype=torch.float32)
        for state, n_k in zip(client_states, client_sizes):
            weight = n_k / total_samples
            agg_tensor += state[key].float() * weight
        agg_state[key] = agg_tensor.to(first_val.dtype)

    return agg_state


@torch.no_grad()
def evaluate_global(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total