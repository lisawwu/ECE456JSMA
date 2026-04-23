import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
import torch
from tqdm import tqdm

from data_utils import get_mnist_loaders
from jsma_attack import JSMAAttack
from model import SimpleCNN


def load_model(model_path: str, device: torch.device) -> SimpleCNN:
    model = SimpleCNN().to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def choose_target(true_label: int) -> int:
    candidates = list(range(10))
    candidates.remove(true_label)
    return random.choice(candidates)


def save_examples(examples: List[Dict], output_dir: Path, max_examples: int = 10) -> None:
    shown = examples[:max_examples]
    if not shown:
        return

    num_rows = len(shown)
    fig, axes = plt.subplots(num_rows, 3, figsize=(8, 2.5 * num_rows))
    if num_rows == 1:
        axes = [axes]

    for row_axes, ex in zip(axes, shown):
        orig = ex["original"].squeeze().numpy()
        adv = ex["adversarial"].squeeze().numpy()
        diff = adv - orig

        row_axes[0].imshow(orig, cmap="gray")
        row_axes[0].set_title(f"Original\ntrue={ex['true']} pred={ex['orig_pred']}")
        row_axes[1].imshow(adv, cmap="gray")
        row_axes[1].set_title(f"Adversarial\ntarget={ex['target']} pred={ex['final_pred']}")
        row_axes[2].imshow(diff, cmap="gray")
        row_axes[2].set_title(f"Perturbation\nL0={ex['pixels_changed']}")

        for ax in row_axes:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "jsma_examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    _, test_loader = get_mnist_loaders(batch_size=1)
    model = load_model(args.model_path, device)
    attacker = JSMAAttack(model=model, theta=args.theta, gamma=args.gamma, device=str(device))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    examples: List[Dict] = []
    attacked = 0
    successes = 0

    pbar = tqdm(total=args.num_samples, desc="Running JSMA")

    for image, label in test_loader:
        image = image.to(device)
        label = label.to(device)

        with torch.no_grad():
            clean_pred = int(model(image).argmax(dim=1).item())

        true_label = int(label.item())
        if clean_pred != true_label:
            continue

        target = choose_target(true_label)
        result = attacker.attack(image, y_true=true_label, target=target)

        attacked += 1
        successes += int(result.success)

        pbar.update(1)
        pbar.set_postfix(successes=successes, attacked=attacked, goal=args.num_samples)

        rows.append(
            {
                "true_label": true_label,
                "original_pred": result.original_pred,
                "target": target,
                "final_pred": result.final_pred,
                "success": result.success,
                "steps": result.steps,
                "pixels_changed": result.pixels_changed,
                "l0_fraction": result.l0_fraction,
                "target_confidence": result.final_target_confidence,
            }
        )

        if len(examples) < args.num_examples:
            examples.append(
                {
                    "original": image.detach().cpu(),
                    "adversarial": result.adversarial,
                    "true": true_label,
                    "orig_pred": result.original_pred,
                    "target": target,
                    "final_pred": result.final_pred,
                    "pixels_changed": result.pixels_changed,
                }
            )

        if attacked >= args.num_samples:
            break

    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "jsma_results.csv", index=False)
    save_examples(examples, output_dir, max_examples=args.num_examples)

    summary = {
        "attacked_samples": attacked,
        "successful_targeted_attacks": successes,
        "targeted_success_rate": (successes / attacked) if attacked else 0.0,
        "mean_pixels_changed": float(df["pixels_changed"].mean()) if not df.empty else 0.0,
        "mean_l0_fraction": float(df["l0_fraction"].mean()) if not df.empty else 0.0,
        "mean_target_confidence": float(df["target_confidence"].mean()) if not df.empty else 0.0,
        "theta": args.theta,
        "gamma": args.gamma,
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run targeted JSMA against the trained MNIST model.")
    parser.add_argument("--model-path", type=str, default="artifacts/mnist_cnn.pt")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--num-examples", type=int, default=10)
    parser.add_argument("--theta", type=float, default=1.0, help="Per-step pixel increase.")
    parser.add_argument("--gamma", type=float, default=0.15, help="Max fraction of pixels allowed to change.")
    parser.add_argument("--output-dir", type=str, default="attack_outputs")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())