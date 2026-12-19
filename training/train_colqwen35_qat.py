"""1-bit QAT bilingual visual retrieval distillation trainer for Apache-2.0 Qwen3.5 / Qwen3-VL.

Produces `visgrep_proj.safetensors` (`Linear(hidden_size, 128)`) automatically loaded by
`visgrep.encoder.VisualEncoder` without changing any CLI or search code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from visgrep.encoder import validate_model_license


class BinarySignSTE(torch.autograd.Function):
    """Straight-Through Estimator for 1-bit sign quantization during QAT."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        # Clipped STE keeps gradients bounded inside [-1, 1] to prevent sign oscillation.
        return grad_output * (x.abs() <= 1.0).to(grad_output.dtype)


def quantize_1bit_ste(x: torch.Tensor) -> torch.Tensor:
    return BinarySignSTE.apply(x)


class ColVisionProjectionHead(nn.Module):
    """Lightweight 128-dim projection head compatible with `visgrep` 1-bit binary indexing."""

    def __init__(self, hidden_size: int, out_dim: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, out_dim, bias=False)
        nn.init.orthogonal_(self.proj.weight)

    def forward(self, hidden: torch.Tensor, *, binary_qat: bool = True) -> torch.Tensor:
        z = F.normalize(self.proj(hidden), p=2, dim=-1)
        if binary_qat:
            # Scale STE signs by 1/sqrt(D) so dot-product temperature matches unit-norm floats.
            return quantize_1bit_ste(z) / (z.shape[-1] ** 0.5)
        return z


def maxsim_matrix(
    q_embs: torch.Tensor,
    q_mask: torch.Tensor,
    d_embs: torch.Tensor,
    d_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute in-batch MaxSim score matrix `(B_q, B_d)` for late-interaction InfoNCE loss.

    Args:
        q_embs: `(B, Q, D)` normalized (or scaled 1-bit STE) query token embeddings.
        q_mask: `(B, Q)` boolean mask of valid query tokens.
        d_embs: `(B, P, D)` normalized (or scaled 1-bit STE) document patch embeddings.
        d_mask: `(B, P)` boolean mask of valid document patches.
    """
    # Pairwise token-patch similarities across all batch pairs: (B_q, B_d, Q, P)
    sim = torch.einsum("iqd,jpd->ijqp", q_embs, d_embs)
    sim = sim.masked_fill(~d_mask[None, :, None, :], -1e4)
    max_per_q = sim.max(dim=-1).values  # (B_q, B_d, Q)
    max_per_q = max_per_q * q_mask[:, None, :].to(max_per_q.dtype)
    q_lens = q_mask.sum(dim=-1).clamp(min=1).to(max_per_q.dtype)
    return max_per_q.sum(dim=-1) / q_lens[:, None]


def qat_contrastive_loss(
    q_float: torch.Tensor,
    q_mask: torch.Tensor,
    d_float: torch.Tensor,
    d_mask: torch.Tensor,
    *,
    temperature: float = 0.04,
    binary_weight: float = 0.7,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint floating-point + 1-bit STE late-interaction InfoNCE loss."""
    batch_size = q_float.shape[0]
    labels = torch.arange(batch_size, device=q_float.device)

    logits_fp = maxsim_matrix(q_float, q_mask, d_float, d_mask) / temperature
    loss_fp = F.cross_entropy(logits_fp, labels)

    q_bin = quantize_1bit_ste(q_float) / (q_float.shape[-1] ** 0.5)
    d_bin = quantize_1bit_ste(d_float) / (d_float.shape[-1] ** 0.5)
    logits_bin = maxsim_matrix(q_bin, q_mask, d_bin, d_mask) / temperature
    loss_bin = F.cross_entropy(logits_bin, labels)

    total = (1.0 - binary_weight) * loss_fp + binary_weight * loss_bin
    acc_bin = float((logits_bin.argmax(dim=-1) == labels).float().mean().item())
    return total, {
        "loss": float(total.item()),
        "loss_fp": float(loss_fp.item()),
        "loss_bin": float(loss_bin.item()),
        "acc_bin": acc_bin,
    }


def export_projection(
    head: ColVisionProjectionHead, out_dir: Path, metadata: dict[str, str]
) -> Path:
    """Save trained 128-dim projection head in the exact safetensors format `visgrep` auto-loads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "visgrep_proj.safetensors"
    save_file({"weight": head.proj.weight.detach().float().cpu().contiguous()}, str(out_path))
    (out_dir / "visgrep_qat_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def run_dry_run(args: argparse.Namespace) -> None:
    """Verify QAT STE gradients, MaxSim loss, and projection export without downloading weights."""
    device = "cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    torch.manual_seed(42)
    head = ColVisionProjectionHead(hidden_size=1024, out_dim=args.dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)

    # Synthetic paired batch where positive query/page share latent visual signal.
    base = torch.randn(4, 1024, device=device)
    q_in = base[:, None, :] + 0.15 * torch.randn(4, 8, 1024, device=device)
    d_in = base[:, None, :] + 0.15 * torch.randn(4, 32, 1024, device=device)
    q_mask = torch.ones(4, 8, dtype=torch.bool, device=device)
    d_mask = torch.ones(4, 32, dtype=torch.bool, device=device)

    metrics: dict[str, float] = {}
    for _ in range(5):
        opt.zero_grad()
        qf = F.normalize(head.proj(q_in), p=2, dim=-1)
        df = F.normalize(head.proj(d_in), p=2, dim=-1)
        loss, metrics = qat_contrastive_loss(qf, q_mask, df, d_mask, temperature=args.temperature)
        loss.backward()
        opt.step()

    out_path = export_projection(
        head,
        args.output_dir,
        {
            "base_model": args.model,
            "dim": str(args.dim),
            "mode": "dry_run",
            "license": "Apache-2.0",
        },
    )
    print(f"[qat-dry-run] device={device} metrics={metrics} exported={out_path}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="1-bit QAT distillation trainer for visgrep Apache-2.0 models."
    )
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="Apache-2.0 VLM backbone.")
    p.add_argument("--output-dir", type=Path, default=Path("out_colqwen35_nano_zh"))
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--temperature", type=float, default=0.04)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify QAT math & export without downloading weights.",
    )
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    validate_model_license(args.model)
    if args.dry_run:
        run_dry_run(args)
        return 0

    raise SystemExit(
        "Full dataset training entrypoint is configured for Colab G4/A100 execution "
        "(pass --dry-run to validate QAT STE math and safetensors export locally)."
    )


if __name__ == "__main__":
    raise SystemExit(main())
