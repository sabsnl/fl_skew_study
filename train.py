import argparse
import csv
import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from data.assertions import assert_client_splits
from data.splitters import (
    apply_feature_shift_to_splits,
    split_feature_skew_balanced,
    split_iid_balanced,
    split_label_skew_balanced,
    split_quantity_skew_powerlaw,
)
from fl.client import train_client_one_round
from fl.metrics import compute_update_cosine_similarity, compute_weight_divergence_l2
from fl.server import aggregate_fedavg, evaluate_global
from models.cnn import SmallCNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_splits(args: argparse.Namespace, train_dataset):
    if args.skew_type == "iid":
        splits = split_iid_balanced(train_dataset, num_clients=args.num_clients, seed=args.seed)
        assert_client_splits(splits, train_dataset, "iid", expect_balanced_size=True)
        return splits, "balanced"

    if args.skew_type == "label":
        splits = split_label_skew_balanced(
            train_dataset, num_clients=args.num_clients, alpha=args.alpha, seed=args.seed
        )
        assert_client_splits(splits, train_dataset, "label", expect_balanced_size=True)
        return splits, f"alpha={args.alpha}"

    if args.skew_type == "feature":
        splits = split_feature_skew_balanced(
            train_dataset,
            num_clients=args.num_clients,
            max_angle_deg=args.max_angle,
            majority_ratio=args.majority_ratio,
            seed=args.seed,
        )
        assert_client_splits(splits, train_dataset, "feature", expect_balanced_size=True)
        return splits, f"angle={args.max_angle}_maj={args.majority_ratio}"

    if args.skew_type == "quantity":
        splits = split_quantity_skew_powerlaw(
            train_dataset,
            num_clients=args.num_clients,
            exponent=args.power_exp,
            min_samples=args.min_samples,
            seed=args.seed,
        )
        assert_client_splits(splits, train_dataset, "quantity", expect_balanced_size=False)
        return splits, f"power={args.power_exp}"

    if args.skew_type == "combined":
        base = split_label_skew_balanced(
            train_dataset, num_clients=args.num_clients, alpha=args.alpha, seed=args.seed
        )
        splits = apply_feature_shift_to_splits(
            base,
            max_angle_deg=args.max_angle,
            majority_ratio=args.majority_ratio,
            seed=args.seed,
        )
        assert_client_splits(splits, train_dataset, "combined", expect_balanced_size=True)
        return splits, f"alpha={args.alpha}_angle={args.max_angle}_maj={args.majority_ratio}"

    raise ValueError(f"Unknown skew_type: {args.skew_type}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FedAvg Skew Experiments")
    parser.add_argument(
        "--skew_type",
        type=str,
        default="iid",
        choices=["iid", "label", "feature", "quantity", "combined"],
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--max_angle", type=float, default=45.0)
    parser.add_argument("--majority_ratio", type=float, default=0.8)
    parser.add_argument("--power_exp", type=float, default=1.5)
    parser.add_argument("--min_samples", type=int, default=300)
    parser.add_argument("--norm_type", type=str, default="none", choices=["none", "batchnorm", "groupnorm"])
    parser.add_argument("--num_clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_csv", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_dataset = datasets.MNIST(root="./data_raw", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data_raw", train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    client_splits, skew_tag = build_splits(args, train_dataset)
    global_model = SmallCNN(num_classes=10, norm_type=args.norm_type).to(device)

    if args.out_csv:
        csv_path = args.out_csv
    else:
        csv_path = f"results/mnist_{args.skew_type}_{skew_tag}_e{args.local_epochs}_s{args.seed}.csv"

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = [
        "round", "skew_type", "skew_param", "norm_type", "local_epochs", "seed",
        "train_loss", "test_loss", "test_acc", "weight_divergence_l2", "cosine_sim",
    ]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for rnd in range(1, args.rounds + 1):
            old_global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            client_states = []
            client_sizes = []
            weighted_train_loss = 0.0

            for cid in range(args.num_clients):
                c_state, c_loss, n_k = train_client_one_round(
                    global_model=global_model,
                    client_dataset=client_splits[cid],
                    local_epochs=args.local_epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    device=device,
                )
                client_states.append(c_state)
                client_sizes.append(n_k)
                weighted_train_loss += c_loss * n_k

            new_global_state = aggregate_fedavg(client_states, client_sizes)
            weight_div_l2 = compute_weight_divergence_l2(new_global_state, client_states)
            cos_sim = compute_update_cosine_similarity(old_global_state, client_states)

            global_model.load_state_dict(new_global_state)
            global_model.to(device)

            round_train_loss = weighted_train_loss / sum(client_sizes)
            test_loss, test_acc = evaluate_global(global_model, test_loader, device)

            writer.writerow({
                "round": rnd,
                "skew_type": args.skew_type,
                "skew_param": skew_tag,
                "norm_type": args.norm_type,
                "local_epochs": args.local_epochs,
                "seed": args.seed,
                "train_loss": round(round_train_loss, 5),
                "test_loss": round(test_loss, 5),
                "test_acc": round(test_acc, 5),
                "weight_divergence_l2": round(weight_div_l2, 5),
                "cosine_sim": round(cos_sim, 5),
            })
            f.flush()

            print(
                f"Round {rnd:02d}/{args.rounds} | "
                f"Loss: {round_train_loss:.4f} | "
                f"Acc: {test_acc * 100:.2f}% | "
                f"L2 Div: {weight_div_l2:.4f} | "
                f"CosSim: {cos_sim:.4f}"
            )

    print(f"Saved logs to {csv_path}")


if __name__ == "__main__":
    main()