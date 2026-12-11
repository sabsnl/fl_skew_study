import copy
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def train_client_one_round(
    global_model: nn.Module,
    client_dataset: Dataset,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], float, int]:
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    loader = DataLoader(client_dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0

    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = local_model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    cpu_state = {k: v.detach().cpu() for k, v in local_model.state_dict().items()}
    return cpu_state, avg_loss, len(client_dataset)