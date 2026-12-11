import copy
import csv
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# 1. Reproducibility
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 2. Data Partitioner (Member A baseline contract)
def split_iid_balanced(
    dataset: Dataset, num_clients: int = 10, seed: int = 42
) -> Dict[int, Subset]:
    """Randomly partition dataset into equal-sized, class-unbiased client subsets."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(dataset))
    rng.shuffle(indices)

    samples_per_client = len(dataset) // num_clients
    trimmed = indices[: samples_per_client * num_clients]
    chunks = np.split(trimmed, num_clients)
    return {cid: Subset(dataset, chunk.tolist()) for cid, chunk in enumerate(chunks)}


def assert_iid_split(
    splits: Dict[int, Subset], dataset_len: int, num_clients: int
) -> None:
    """Pre-training sanity check catching index overlap and size bugs early."""
    sizes = [len(sub) for sub in splits.values()]
    assert len(set(sizes)) == 1, f"Expected equal client sizes, got {sizes}"

    all_indices: List[int] = []
    for sub in splits.values():
        all_indices.extend(sub.indices)

    assert len(all_indices) == len(set(all_indices)), "Duplicate sample indices across clients!"
    assert min(all_indices) >= 0 and max(all_indices) < dataset_len, "Index out of bounds!"
    print(f"[Assertion Passed] {num_clients} clients, {sizes[0]} unique samples each.")


# 3. Model Definition (Member B baseline contract)
class SmallCNN(nn.Module):
    """Compact normalization-free CNN for 28x28 grayscale MNIST."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# 4. Local Training, FedAvg Aggregation & Drift Metric
def flatten_params(model: nn.Module) -> torch.Tensor:
    """Concatenate all trainable parameters into a single 1D vector on CPU."""
    return torch.cat([p.detach().cpu().view(-1) for p in model.parameters()])


def train_client_one_round(
    global_model: nn.Module,
    client_subset: Subset,
    local_epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], float, int]:
    """Train a local copy of global_model for E epochs and return state_dict, loss, n_k."""
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()

    loader = DataLoader(client_subset, batch_size=batch_size, shuffle=True)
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
    return cpu_state, avg_loss, len(client_subset)


def aggregate_fedavg(
    client_states: List[Dict[str, torch.Tensor]],
    client_sizes: List[int],
) -> Dict[str, torch.Tensor]:
    """Weighted parameter average: sum_k (n_k / n) * w_k (supports unequal n_k for quantity skew)."""
    total_samples = sum(client_sizes)
    agg_state: Dict[str, torch.Tensor] = {}

    for key in client_states[0].keys():
        agg_tensor = torch.zeros_like(client_states[0][key], dtype=torch.float32)
        for state, n_k in zip(client_states, client_sizes):
            weight = n_k / total_samples
            agg_tensor += state[key].float() * weight
        agg_state[key] = agg_tensor.to(client_states[0][key].dtype)

    return agg_state


def compute_weight_divergence_l2(
    global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
) -> float:
    """Mean L2 distance between each client's post-local weights and the new global weights."""
    global_vec = torch.cat([v.float().view(-1) for v in global_state.values()])
    distances: List[float] = []
    for state in client_states:
        client_vec = torch.cat([v.float().view(-1) for v in state.values()])
        dist = torch.norm(client_vec - global_vec, p=2).item()
        distances.append(dist)
    return float(np.mean(distances))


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


# 5. End-to-End Baseline Runner
def run_iid_baseline(
    num_clients: int = 10,
    num_rounds: int = 15,
    local_epochs: int = 1,
    batch_size: int = 64,
    lr: float = 0.01,
    seed: int = 42,
    csv_path: str = "results/mnist_iid_e1_s42.csv",
) -> None:
    set_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Running on device: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root="./data_raw", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data_raw", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    client_splits = split_iid_balanced(train_dataset, num_clients=num_clients, seed=seed)
    assert_iid_split(client_splits, len(train_dataset), num_clients)

    global_model = SmallCNN(num_classes=10).to(device)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "round", "skew_type", "skew_param", "local_epochs", "seed",
        "train_loss", "test_loss", "test_acc", "weight_divergence_l2",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rnd in range(1, num_rounds + 1):
            client_states: List[Dict[str, torch.Tensor]] = []
            client_sizes: List[int] = []
            weighted_train_loss = 0.0

            for cid in range(num_clients):
                c_state, c_loss, n_k = train_client_one_round(
                    global_model=global_model,
                    client_subset=client_splits[cid],
                    local_epochs=local_epochs,
                    batch_size=batch_size,
                    lr=lr,
                    device=device,
                )
                client_states.append(c_state)
                client_sizes.append(n_k)
                weighted_train_loss += c_loss * n_k

            new_global_state = aggregate_fedavg(client_states, client_sizes)
            weight_div_l2 = compute_weight_divergence_l2(new_global_state, client_states)

            global_model.load_state_dict(new_global_state)
            global_model.to(device)

            round_train_loss = weighted_train_loss / sum(client_sizes)
            test_loss, test_acc = evaluate_global(global_model, test_loader, device)

            row = {
                "round": rnd,
                "skew_type": "iid",
                "skew_param": "balanced",
                "local_epochs": local_epochs,
                "seed": seed,
                "train_loss": round(round_train_loss, 5),
                "test_loss": round(test_loss, 5),
                "test_acc": round(test_acc, 5),
                "weight_divergence_l2": round(weight_div_l2, 5),
            }
            writer.writerow(row)
            f.flush()

            print(
                f"Round {rnd:02d}/{num_rounds} | "
                f"Train Loss: {round_train_loss:.4f} | "
                f"Test Acc: {test_acc * 100:.2f}% | "
                f"Weight Div (L2): {weight_div_l2:.4f}"
            )

    print(f"\nSaved baseline logs to: {csv_path}")


if __name__ == "__main__":
    run_iid_baseline()