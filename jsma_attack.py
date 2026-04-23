from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F


@dataclass
class JSMAResult:
    adversarial: torch.Tensor
    success: bool
    steps: int
    pixels_changed: int
    l0_fraction: float
    original_pred: int
    final_pred: int
    target: int
    final_target_confidence: float


class JSMAAttack:
    """
    Targeted JSMA attack for a single MNIST image.

    This implementation follows the saliency-map idea from Papernot et al.
    and perturbs pixel pairs upward toward 1.0. It is intentionally written
    for clarity over speed, which is appropriate for a course project.
    """

    def __init__(self, model: torch.nn.Module, theta: float = 1.0, gamma: float = 0.15, device: str = "cpu"):
        self.model = model
        self.theta = theta
        self.gamma = gamma
        self.device = torch.device(device)
        self.model.eval()

    def _forward_probs(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return F.softmax(logits, dim=1)

    def compute_jacobian(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Jacobian of class probabilities wrt flattened input pixels.

        Returns shape [10, 784].
        """
        x = x.clone().detach().to(self.device)
        x.requires_grad_(True)
        probs = self._forward_probs(x)[0]
        num_classes = probs.numel()
        jacobian_rows: List[torch.Tensor] = []

        for class_idx in range(num_classes):
            if x.grad is not None:
                x.grad.zero_()
            self.model.zero_grad(set_to_none=True)
            probs[class_idx].backward(retain_graph=True)
            jacobian_rows.append(x.grad.detach().clone().view(-1))

        return torch.stack(jacobian_rows, dim=0)

    @staticmethod
    def _search_domain(x_flat: torch.Tensor, saturated_threshold: float = 0.99) -> Set[int]:
        return {i for i, value in enumerate(x_flat.tolist()) if value < saturated_threshold}

    def _best_pixel_pair(self, jacobian: torch.Tensor, target: int, domain: Sequence[int]) -> Optional[Tuple[int, int]]:
        """
        Pick the pixel pair (p, q) maximizing the JSMA saliency score.

        alpha = dF_t/dx_p + dF_t/dx_q should be > 0
        beta  = sum_{j!=t} dF_j/dx_p + dF_j/dx_q should be < 0
        score = alpha * |beta|
        """
        if len(domain) < 2:
            return None

        domain_tensor = torch.tensor(list(domain), dtype=torch.long, device=jacobian.device)
        target_deriv = jacobian[target, domain_tensor]
        other_deriv = jacobian.sum(dim=0)[domain_tensor] - target_deriv

        best_score = -1.0
        best_pair: Optional[Tuple[int, int]] = None

        for idx_i in range(len(domain_tensor)):
            p = int(domain_tensor[idx_i].item())
            for idx_j in range(idx_i + 1, len(domain_tensor)):
                q = int(domain_tensor[idx_j].item())

                alpha = float(target_deriv[idx_i] + target_deriv[idx_j])
                beta = float(other_deriv[idx_i] + other_deriv[idx_j])

                if alpha <= 0 or beta >= 0:
                    continue

                score = alpha * abs(beta)
                if score > best_score:
                    best_score = score
                    best_pair = (p, q)

        return best_pair

    def attack(self, x: torch.Tensor, y_true: int, target: int) -> JSMAResult:
        x = x.clone().detach().to(self.device)
        adv = x.clone().detach()
        original_pred = int(self._forward_probs(x).argmax(dim=1).item())

        max_pixels = max(1, int(self.gamma * x.numel()))
        max_steps = max(1, max_pixels // 2)
        changed_pixels: Set[int] = set()

        for step in range(1, max_steps + 1):
            probs = self._forward_probs(adv)
            pred = int(probs.argmax(dim=1).item())
            if pred == target:
                break

            x_flat = adv.view(-1)
            domain = self._search_domain(x_flat)
            domain = domain.difference(changed_pixels) if len(domain) > 2 else domain
            if len(domain) < 2:
                break

            jacobian = self.compute_jacobian(adv)
            pair = self._best_pixel_pair(jacobian, target=target, domain=sorted(domain))
            if pair is None:
                break

            p, q = pair
            x_flat[p] = torch.clamp(x_flat[p] + self.theta, 0.0, 1.0)
            x_flat[q] = torch.clamp(x_flat[q] + self.theta, 0.0, 1.0)
            changed_pixels.update({p, q})

        final_probs = self._forward_probs(adv)
        final_pred = int(final_probs.argmax(dim=1).item())
        success = final_pred == target
        pixels_changed = len(changed_pixels)
        l0_fraction = pixels_changed / x.numel()

        return JSMAResult(
            adversarial=adv.detach().cpu(),
            success=success,
            steps=min(step, max_steps),
            pixels_changed=pixels_changed,
            l0_fraction=l0_fraction,
            original_pred=original_pred,
            final_pred=final_pred,
            target=target,
            final_target_confidence=float(final_probs[0, target].item()),
        )
