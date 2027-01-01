"""Apache-2.0 visual multi-vector encoder wrapper with Turing sm_75 hardware adaptation."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visgrep.render import DEFAULT_PATCH_BUDGET, DEFAULT_PATCH_STRIDE
from visgrep.store import DEFAULT_EMBED_DIM

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
RECOMMENDED_APACHE_MODELS = (
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3-VL-2B-Instruct",
    "zzq980308/colqwen35-nano-zh-0.8b",
    "zzq980308/colqwen35-nano-zh-2b",
)

# Non-commercial research checkpoints explicitly excluded by project licensing policy.
FORBIDDEN_MODEL_PATTERNS = (
    "colqwen2.5",
    "colqwen25",
    "colqwen2-",
    "colqwen2_",
    "vidore/colqwen2",
    "vidore/colpali",
    "colpali",
    "byaldi",
)

PROJECTION_WEIGHT_FILES = (
    "visgrep_proj.safetensors",
    "custom_text_proj.safetensors",
    "projection.safetensors",
)


class LicenseViolationError(ValueError):
    """Raised when a user requests a non-commercial research-only checkpoint."""


class ModelAccessError(RuntimeError):
    """Raised when a Hugging Face Hub model cannot be loaded due to HTTP 401/404."""


def _detect_hub_status(exc: BaseException) -> int | None:
    """Walk an exception chain to classify Hugging Face Hub 401/404 load errors."""
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        status = getattr(getattr(curr, "response", None), "status_code", None)
        if status in (401, 404):
            return int(status)
        cls_name = type(curr).__name__
        if cls_name == "GatedRepoError":
            return 401
        if cls_name == "RepositoryNotFoundError":
            return 404
        msg = str(curr).lower()
        if "401 client error" in msg or "unauthorized" in msg or "gated repo" in msg:
            return 401
        if (
            "404 client error" in msg
            or "repository not found" in msg
            or "not a valid model identifier" in msg
        ):
            return 404
        curr = curr.__cause__ or curr.__context__
    return None


def format_hub_access_error(model_id: str, exc: BaseException) -> str | None:
    """Return an actionable message for Hub 401/404 errors, or None for other failures."""
    status = _detect_hub_status(exc)
    if status is None:
        return None
    if status == 401:
        reason = "authentication required or repository is private/gated (HTTP 401)"
        hint = " Run `hf auth login` (or set HF_TOKEN) if you have access to this repo."
    else:
        reason = "repository was not found on Hugging Face Hub (HTTP 404)"
        hint = " Check the model ID or local path."
    public_models = ", ".join(RECOMMENDED_APACHE_MODELS[:3])
    return (
        f"Cannot load model {model_id!r}: {reason}.{hint} "
        f"Use a public Apache-2.0 model instead: --model {DEFAULT_MODEL_ID} "
        f"(alternatives: {public_models})."
    )


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware-adapted inference configuration."""

    device: str
    dtype_name: str  # "bfloat16" | "float16" | "float32"
    attn_implementation: str  # "flash_attention_2" | "sdpa" | "eager"
    batch_size: int
    max_pixels: int
    compute_capability: tuple[int, int] | None = None
    reason: str = ""


@dataclass(frozen=True)
class EncodedPage:
    """Float32 L2-normalized multi-vector patch embeddings for one page."""

    embeddings: np.ndarray  # shape (num_patches, dim), float32
    grid_h: int
    grid_w: int


def validate_model_license(model_id: str) -> None:
    """Block non-commercial checkpoints (e.g. ColQwen2.5 / ColPali) before any download."""
    lowered = model_id.strip().lower()
    if not lowered:
        raise ValueError("model_id must not be empty.")
    for pattern in FORBIDDEN_MODEL_PATTERNS:
        if pattern in lowered:
            recommended = ", ".join(RECOMMENDED_APACHE_MODELS)
            raise LicenseViolationError(
                f"Refusing to load non-commercial checkpoint {model_id!r} "
                f"(matched restricted pattern {pattern!r}). "
                f"Use a commercial-safe Apache-2.0 model instead: {recommended}."
            )


def _has_flash_attn() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


def select_runtime_config(
    device: str | None = None,
    *,
    patch_budget: int = DEFAULT_PATCH_BUDGET,
    patch_stride: int = DEFAULT_PATCH_STRIDE,
    batch_size: int | None = None,
    capability: tuple[int, int] | None = None,
    vram_gb: float | None = None,
    flash_attn_available: bool | None = None,
) -> RuntimeConfig:
    """Choose precision, attention kernel, and batch size for the active accelerator.

    Enforces `float16 + sdpa` fallback on Turing / pre-Ampere GPUs (`sm < 80`, such as
    RTX 2080Ti `sm_75`) where native BF16 and FlashAttention-2 are unavailable.
    """
    max_pixels = patch_budget * patch_stride * patch_stride
    requested = (device or "auto").strip().lower()

    if requested == "auto":
        try:
            import torch

            if torch.cuda.is_available():
                requested = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                requested = "mps"
            else:
                requested = "cpu"
        except ImportError:
            requested = "cpu"

    if requested.startswith("cuda"):
        cap = capability
        mem_gb = vram_gb
        if cap is None or mem_gb is None:
            import torch

            dev_idx = 0
            if ":" in requested:
                dev_idx = int(requested.split(":", 1)[1])
            if cap is None:
                cap = tuple(int(x) for x in torch.cuda.get_device_capability(dev_idx))
            if mem_gb is None:
                props = torch.cuda.get_device_properties(dev_idx)
                mem_gb = props.total_memory / (1024**3)

        major, minor = cap
        fa2_ok = _has_flash_attn() if flash_attn_available is None else flash_attn_available

        if major >= 8:
            dtype_name = "bfloat16"
            attn = "flash_attention_2" if fa2_ok else "sdpa"
            default_bs = 2 if (mem_gb is not None and mem_gb < 12.0) else 4
            reason = f"CUDA sm_{major}{minor} (>=8.0): bfloat16 + {attn}"
        else:
            # Turing sm_75 (RTX 2080Ti) lacks native BF16 and FA2; cap batch size to keep VRAM <9GB.
            dtype_name = "float16"
            attn = "sdpa"
            default_bs = 2 if (mem_gb is None or mem_gb <= 16.0) else 4
            reason = f"CUDA sm_{major}{minor} (<8.0 fallback): float16 + sdpa"

        return RuntimeConfig(
            device=requested,
            dtype_name=dtype_name,
            attn_implementation=attn,
            batch_size=batch_size or default_bs,
            max_pixels=max_pixels,
            compute_capability=cap,
            reason=reason,
        )

    if requested == "mps":
        return RuntimeConfig(
            device="mps",
            dtype_name="float16",
            attn_implementation="sdpa",
            batch_size=batch_size or 2,
            max_pixels=max_pixels,
            reason="Apple Silicon MPS: float16 + sdpa",
        )

    return RuntimeConfig(
        device="cpu",
        dtype_name="float32",
        attn_implementation="sdpa",
        batch_size=batch_size or 1,
        max_pixels=max_pixels,
        reason="CPU fallback: float32",
    )


def build_orthogonal_projection(hidden_size: int, out_dim: int, seed_key: str) -> np.ndarray:
    """Build a deterministic orthonormal projection `(hidden_size, out_dim)` for SimHash.

    Preserves angular similarity under 1-bit sign quantization when a raw Apache-2.0
    backbone is used without a distilled ColVision projection head.
    """
    if hidden_size < out_dim:
        raise ValueError(f"hidden_size ({hidden_size}) must be >= out_dim ({out_dim})")
    seed = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((hidden_size, out_dim), dtype=np.float32)
    q, _ = np.linalg.qr(mat, mode="reduced")
    return np.ascontiguousarray(q, dtype=np.float32)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization in float32 with NaN/Inf and zero-norm protection."""
    arr = np.nan_to_num(
        np.asarray(vectors, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    # Guard against float16 overflow/underflow rows whose norm is zero or non-finite.
    valid = np.isfinite(norms) & (norms > 1e-8)
    safe_norms = np.where(valid, norms, 1.0)
    return np.where(valid, arr / safe_norms, 0.0).astype(np.float32)


class VisualEncoder:
    """Multi-vector visual + query encoder for Apache-2.0 Qwen3.5 / Qwen3-VL / ColVision models."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        *,
        dim: int = DEFAULT_EMBED_DIM,
        patch_budget: int = DEFAULT_PATCH_BUDGET,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        validate_model_license(model_id)
        self.model_id = model_id
        self.dim = dim
        self.patch_budget = patch_budget
        self.runtime = select_runtime_config(
            device=device,
            patch_budget=patch_budget,
            batch_size=batch_size,
        )
        self._model: Any = None
        self._processor: Any = None
        self._proj_weight: np.ndarray | None = None
        self._proj_bias: np.ndarray | None = None
        self._image_token_id: int | None = None
        self._spatial_merge_size: int = 2

    def _load_pretrained(self, loader: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return loader(*args, **kwargs)
        except Exception as exc:
            friendly = format_hub_access_error(self.model_id, exc)
            if friendly is not None:
                raise ModelAccessError(friendly) from exc
            raise

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        import transformers

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[self.runtime.dtype_name]

        processor_kwargs: dict[str, Any] = {}
        self._processor = self._load_pretrained(
            transformers.AutoProcessor.from_pretrained,
            self.model_id,
            **processor_kwargs,
        )
        # Bound processor pixel budget to keep visual patch counts and VRAM predictable.
        image_proc = getattr(self._processor, "image_processor", None)
        if image_proc is not None:
            min_px = 4 * DEFAULT_PATCH_STRIDE * DEFAULT_PATCH_STRIDE
            max_px = self.runtime.max_pixels
            if hasattr(image_proc, "max_pixels"):
                image_proc.max_pixels = max_px
            if hasattr(image_proc, "min_pixels"):
                image_proc.min_pixels = min(min_px, max_px)
            size_cfg = getattr(image_proc, "size", None)
            if isinstance(size_cfg, dict) and "longest_edge" in size_cfg:
                size_cfg["longest_edge"] = max_px
                if "shortest_edge" in size_cfg:
                    size_cfg["shortest_edge"] = min(min_px, max_px)

        model_cls = getattr(
            transformers,
            "AutoModelForImageTextToText",
            getattr(transformers, "AutoModelForMultimodalLM", transformers.AutoModel),
        )
        load_kwargs: dict[str, Any] = {
            "attn_implementation": self.runtime.attn_implementation,
            "low_cpu_mem_usage": True,
        }
        try:
            self._model = self._load_pretrained(
                model_cls.from_pretrained,
                self.model_id,
                dtype=torch_dtype,
                **load_kwargs,
            )
        except TypeError:
            # Compatibility with transformers <5 that expect `torch_dtype`.
            self._model = self._load_pretrained(
                model_cls.from_pretrained,
                self.model_id,
                torch_dtype=torch_dtype,
                **load_kwargs,
            )

        self._model.to(self.runtime.device)
        self._model.eval()
        self._configure_model_metadata()

    def _configure_model_metadata(self) -> None:
        cfg = self._model.config
        self._image_token_id = getattr(cfg, "image_token_id", None)
        if self._image_token_id is None and hasattr(self._processor, "tokenizer"):
            tok = self._processor.tokenizer
            for candidate in ("<|image_pad|>", "<image>"):
                tid = tok.convert_tokens_to_ids(candidate)
                if isinstance(tid, int) and tid >= 0:
                    self._image_token_id = tid
                    break

        vision_cfg = getattr(cfg, "vision_config", None)
        self._spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2) or 2)

        text_cfg = getattr(cfg, "text_config", cfg)
        hidden_size = int(getattr(text_cfg, "hidden_size", getattr(cfg, "hidden_size", 1024)))

        # Prefer a trained ColVision projection head if attached to the model or checkpoint dir.
        proj_module = getattr(self._model, "custom_text_proj", None)
        if proj_module is not None and hasattr(proj_module, "weight"):
            w = proj_module.weight.detach().float().cpu().numpy()
            self._proj_weight = np.ascontiguousarray(w.T, dtype=np.float32)
            if getattr(proj_module, "bias", None) is not None:
                self._proj_bias = proj_module.bias.detach().float().cpu().numpy()
            return

        model_dir = Path(self.model_id)
        if model_dir.is_dir():
            from safetensors.numpy import load_file

            for fname in PROJECTION_WEIGHT_FILES:
                candidate = model_dir / fname
                if candidate.exists():
                    tensors = load_file(str(candidate))
                    w = tensors.get("weight")
                    if w is not None:
                        self._proj_weight = (
                            np.ascontiguousarray(w.T, dtype=np.float32)
                            if w.shape == (self.dim, hidden_size)
                            else np.ascontiguousarray(w, dtype=np.float32)
                        )
                        bias = tensors.get("bias")
                        if bias is not None:
                            self._proj_bias = np.ascontiguousarray(bias, dtype=np.float32)
                        return

        self._proj_weight = build_orthogonal_projection(
            hidden_size=hidden_size,
            out_dim=self.dim,
            seed_key=f"visgrep:v1:{self.model_id}:{hidden_size}:{self.dim}",
        )

    def _project(self, hidden: np.ndarray) -> np.ndarray:
        assert self._proj_weight is not None
        # Sanitize before matmul so one non-finite float16 activation cannot poison a whole row.
        clean = np.nan_to_num(
            hidden.astype(np.float32, copy=False),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        out = clean @ self._proj_weight
        if self._proj_bias is not None:
            out = out + self._proj_bias
        return l2_normalize(out)

    def _forward_last_hidden(self, inputs: dict[str, Any]) -> Any:
        """Run backbone forward without materializing full-vocab LM logits to save VRAM."""
        backbone = getattr(self._model, "model", None)
        if backbone is not None:
            try:
                outputs = backbone(**inputs, use_cache=False, return_dict=True)
                if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
                    return outputs.last_hidden_state
            except TypeError:
                pass

        outputs = self._model(
            **inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        return outputs.hidden_states[-1]

    def _format_image_prompt(self) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Describe the visual document page."},
                ],
            }
        ]
        return str(
            self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )

    def encode_images(self, images: Sequence[Image.Image]) -> list[EncodedPage]:
        """Encode page images into 128-dim L2-normalized visual patch matrices."""
        if not images:
            return []
        self._load()

        import torch

        prompt_text = self._format_image_prompt()
        results: list[EncodedPage] = []
        bs = max(1, self.runtime.batch_size)

        with torch.inference_mode():
            for start in range(0, len(images), bs):
                batch_imgs = [img.convert("RGB") for img in images[start : start + bs]]
                texts = [prompt_text] * len(batch_imgs)
                inputs = self._processor(
                    text=texts,
                    images=batch_imgs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(self.runtime.device) if hasattr(v, "to") else v
                    for k, v in inputs.items()
                }
                hidden = self._forward_last_hidden(inputs)
                input_ids = inputs["input_ids"]
                attention_mask = inputs["attention_mask"]
                grid_thw = inputs.get("image_grid_thw")

                for idx in range(len(batch_imgs)):
                    if self._image_token_id is not None:
                        mask = input_ids[idx] == self._image_token_id
                    else:
                        mask = attention_mask[idx].bool()

                    patch_hidden = hidden[idx][mask].float().cpu().numpy()
                    if patch_hidden.shape[0] == 0:
                        valid = attention_mask[idx].bool()
                        patch_hidden = hidden[idx][valid].float().cpu().numpy()

                    if grid_thw is not None:
                        _, raw_h, raw_w = (int(x) for x in grid_thw[idx].tolist())
                        grid_h = max(1, raw_h // self._spatial_merge_size)
                        grid_w = max(1, raw_w // self._spatial_merge_size)
                    else:
                        n = patch_hidden.shape[0]
                        grid_w = max(1, int(round(np.sqrt(n))))
                        grid_h = max(1, (n + grid_w - 1) // grid_w)

                    projected = self._project(patch_hidden)
                    results.append(EncodedPage(embeddings=projected, grid_h=grid_h, grid_w=grid_w))

                del inputs, hidden
                if self.runtime.device.startswith("cuda"):
                    torch.cuda.empty_cache()

        return results

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a natural-language EN/ZH query into 128-dim L2-normalized token vectors."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        self._load()

        import torch

        messages = [{"role": "user", "content": [{"type": "text", "text": f"Query: {cleaned}"}]}]
        prompt = str(
            self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        inputs = tokenizer(prompt, return_tensors="pt", padding=False)
        inputs = {
            k: v.to(self.runtime.device) if hasattr(v, "to") else v for k, v in inputs.items()
        }

        with torch.inference_mode():
            hidden = self._forward_last_hidden(inputs)[0]
            mask = inputs["attention_mask"][0].bool()
            token_ids = inputs["input_ids"][0]
            special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
            keep = [
                i
                for i, (m, tid) in enumerate(zip(mask.tolist(), token_ids.tolist(), strict=True))
                if m and tid not in special_ids
            ]
            if not keep:
                keep = [i for i, m in enumerate(mask.tolist()) if m]
            query_hidden = hidden[keep].float().cpu().numpy()

        return self._project(query_hidden)
