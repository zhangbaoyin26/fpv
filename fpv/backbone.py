"""Router-Tuning backbone integration for Forecast-Path Verification (FPV).

This module provides a clean, pure-PyTorch wrapper over dynamic-depth decoder
models patched with Router-Tuning (He et al., EMNLP 2025, arXiv:2410.13184;
https://github.com/CASE-Lab-UMD/Router-Tuning-Mixture-of-Depths).

All ``transformers`` and ``safetensors`` imports are performed lazily inside
functions so the core ``fpv`` package remains importable with only ``torch``.
No low-level performance kernels (CUDA graphs, Triton routers, C++/CUDA
launchers) are included here.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
from pathlib import Path
from types import MethodType
from typing import Any, Callable, Optional, Sequence

import torch
from torch import nn

from .inference import FPVInferenceService
from .trace import PathTraceBatch, build_suffix_trace, concat_traces

_ROUTER_CONFIG_KEYS = ("is_mod", "granularity", "gradient_scale", "mod_capacity", "threshold")
_TARGET_BY_GRANULARITY = {
    "attn_sequence": ("attn", "sequence"),
    "mlp_sequence": ("mlp", "sequence"),
    "block_sequence": ("block", "sequence"),
    "attn_token": ("attn", "token"),
    "mlp_token": ("mlp", "token"),
    "block_token": ("block", "token"),
}


class _STEFunction(torch.autograd.Function):
    """Straight-through estimator matching upstream Router-Tuning."""

    @staticmethod
    def forward(ctx: Any, input_tensor: torch.Tensor) -> torch.Tensor:
        return (input_tensor >= 0).to(input_tensor.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def _resolve_dtype(name: str | torch.dtype) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    key = str(name).lower()
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    if key in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"unsupported dtype: {name!r}")


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate decoder layers on a Hugging Face causal LM or backbone."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("unable to locate decoder layers on model")


def routed_layers(
    model: nn.Module,
    *,
    expected_target: str | None = None,
    expected_level: str | None = "sequence",
) -> list[tuple[int, nn.Module]]:
    """Return ``(layer_idx, layer)`` pairs for every Router-Tuning routed layer."""
    target_norm = None if expected_target is None else str(expected_target).lower().replace("-", "_")
    level_norm = None if expected_level is None else str(expected_level).lower().replace("-", "_")
    result: list[tuple[int, nn.Module]] = []
    for idx, layer in enumerate(decoder_layers(model)):
        if not bool(getattr(layer, "is_mod", False)):
            continue
        actual_target = str(getattr(layer, "route_target", ""))
        actual_level = str(getattr(layer, "route_level", ""))
        if target_norm is not None and actual_target != target_norm:
            raise RuntimeError(
                f"layer {idx} has route_target={actual_target!r}; expected {target_norm!r}"
            )
        if level_norm is not None and actual_level != level_norm:
            raise RuntimeError(
                f"layer {idx} has route_level={actual_level!r}; expected {level_norm!r}"
            )
        result.append((idx, layer))
    if not result:
        raise RuntimeError("no Router-Tuning routed layers (is_mod=True) found")
    return result


def _parse_granularity(granularity: str | None) -> tuple[str, str]:
    key = str(granularity or "attn_sequence").lower().replace("-", "_")
    route_level = "token" if "token" in key else "sequence"
    if "block" in key:
        route_target = "block"
    elif "mlp" in key:
        route_target = "mlp"
    else:
        route_target = "attn"
    return route_target, route_level


def _filter_supported_kwargs(module: nn.Module, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(module.forward)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _call_self_attention(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Any = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    extra_kwargs: Optional[dict[str, Any]] = None,
) -> Any:
    attn_kwargs: dict[str, Any] = {
        "hidden_states": hidden_states,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_value": past_key_value,
        "output_attentions": output_attentions,
        "use_cache": use_cache,
    }
    if extra_kwargs:
        attn_kwargs.update(extra_kwargs)
    return layer.self_attn(**_filter_supported_kwargs(layer.self_attn, attn_kwargs))


def _unpack_self_attention_outputs(attn_outputs: Any, past_key_value: Any) -> tuple[Any, Any, Any]:
    if not isinstance(attn_outputs, tuple):
        return attn_outputs, None, past_key_value
    if len(attn_outputs) == 3:
        return attn_outputs
    if len(attn_outputs) == 2:
        return attn_outputs[0], attn_outputs[1], past_key_value
    raise RuntimeError(f"unexpected self-attention output arity: {len(attn_outputs)}")


def _decoder_return_contract(layer: nn.Module) -> tuple[bool, bool]:
    """Detect whether a HF decoder layer returns a bare tensor or a tuple."""
    try:
        source = inspect.getsource(type(layer).forward)
    except (OSError, TypeError):
        return False, True
    if "return hidden_states" in source and "outputs = (hidden_states" not in source:
        return True, False
    returns_cache = "if use_cache" in source and (
        "present_key_value" in source or "past_key_value" in source or "outputs +=" in source
    )
    return False, bool(returns_cache or "outputs = (hidden_states" in source)


def _compute_routing_state(
    layer: nn.Module,
    attn_inputs: torch.Tensor,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    if layer.route_level == "token":
        routing_logits = layer.router(attn_inputs)
    else:
        routing_logits = layer.router(attn_inputs.mean(dim=1, keepdim=True))
    routing_scores = torch.sigmoid(routing_logits)
    if training:
        routing_mask = _STEFunction.apply(routing_scores - layer.threshold)
    else:
        routing_mask = (routing_scores - layer.threshold >= 0).to(routing_scores.dtype)
    current_capacity = routing_mask.float().mean()
    mod_capacity = current_capacity.detach()
    if not training or layer.target_mod_capacity is None:
        mod_loss = current_capacity.new_zeros(()) if training else None
    else:
        target = current_capacity.new_tensor(float(layer.target_mod_capacity))
        mod_loss = torch.relu(current_capacity - target) * layer.gradient_scale
    return routing_mask, mod_capacity, mod_loss


def _apply_routing_mask(
    residual: torch.Tensor,
    update: torch.Tensor,
    routing_mask: torch.Tensor,
) -> torch.Tensor:
    if routing_mask.dim() == 2:
        routing_mask = routing_mask.unsqueeze(-1)
    return residual + update * routing_mask.to(update.dtype)


def _update_kv_cache_without_attention(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    kwargs: dict[str, Any],
    past_key_value: Any,
) -> bool:
    """Append K/V states to cache while skipping Q, attention, and O projections.

    Returns ``True`` when the cache was updated cleanly, or ``False`` if the
    layer's attention module or cache interface is unsupported (in which case
    the caller falls back to executing ``self_attn`` and masking its output).
    """
    attention = layer.self_attn
    cache = kwargs.get("past_key_values", past_key_value)
    position_embeddings = kwargs.get("position_embeddings")
    required = ("layer_idx", "k_proj", "v_proj", "head_dim")
    if (
        cache is None
        or not hasattr(cache, "update")
        or position_embeddings is None
        or not all(hasattr(attention, attr) for attr in required)
    ):
        return False

    rotary_module = importlib.import_module(attention.__class__.__module__)
    apply_rotary = getattr(rotary_module, "apply_rotary_pos_emb", None)
    if apply_rotary is None and getattr(attention, "use_rope", True):
        return False

    hidden_shape = (*hidden_states.shape[:-1], -1, int(attention.head_dim))
    key_states = attention.k_proj(hidden_states).view(hidden_shape)
    if hasattr(attention, "k_norm"):
        key_states = attention.k_norm(key_states)
    key_states = key_states.transpose(1, 2)
    value_states = attention.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    if getattr(attention, "use_rope", True):
        _, key_states = apply_rotary(key_states, key_states, cos, sin)
    cache_kwargs = {"sin": sin, "cos": cos, "cache_position": kwargs.get("cache_position")}
    cache.update(key_states, value_states, attention.layer_idx, cache_kwargs)
    return True


def _patched_decoder_layer_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Any = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs: Any,
) -> Any:
    self._last_mod_capacity = None
    self._last_mod_loss = None

    block_residual = hidden_states
    residual_multiplier = getattr(self, "residual_multiplier", 1.0)
    attn_inputs = self.input_layernorm(hidden_states)

    routing_mask: Optional[torch.Tensor] = None
    override_action: Optional[int] = None
    if self.is_mod:
        route_fn = getattr(self, "_fpv_route_fn", None)
        if (
            route_fn is not None
            and not self.training
            and not torch.is_grad_enabled()
            and self.route_target == "attn"
            and self.route_level == "sequence"
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] == 1
        ):
            override_action = route_fn(self, hidden_states, attn_inputs)

        if override_action is not None:
            routing_mask = attn_inputs.new_full((1, 1, 1), float(int(override_action)))
        else:
            routing_mask, mod_capacity, mod_loss = _compute_routing_state(
                self, attn_inputs, training=self.training
            )
            self._last_mod_capacity = mod_capacity
            self._last_mod_loss = mod_loss

    extra_attn_kwargs = dict(kwargs)
    if cache_position is not None:
        extra_attn_kwargs["cache_position"] = cache_position

    skip_attention = (
        self.is_mod
        and self.route_target == "attn"
        and self.route_level == "sequence"
        and not self.training
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] == 1
        and bool(use_cache)
        and not bool(output_attentions)
        and routing_mask is not None
        and not bool(routing_mask.reshape(-1)[0].item())
    )

    present_key_value = extra_attn_kwargs.get("past_key_values", past_key_value)
    self_attn_weights = None
    if skip_attention and _update_kv_cache_without_attention(self, attn_inputs, extra_attn_kwargs, past_key_value):
        hidden_states = block_residual
    else:
        attn_outputs = _call_self_attention(
            self,
            hidden_states=attn_inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=bool(output_attentions),
            use_cache=bool(use_cache),
            extra_kwargs=extra_attn_kwargs,
        )
        attn_hidden, self_attn_weights, present_key_value = _unpack_self_attention_outputs(
            attn_outputs, present_key_value
        )
        if residual_multiplier != 1.0:
            attn_hidden = attn_hidden * residual_multiplier
        if self.is_mod and self.route_target == "attn":
            hidden_states = _apply_routing_mask(block_residual, attn_hidden, routing_mask)
        else:
            hidden_states = block_residual + attn_hidden

    mlp_residual = hidden_states
    mlp_inputs = self.post_attention_layernorm(hidden_states)
    mlp_outputs = self.mlp(mlp_inputs)
    if residual_multiplier != 1.0:
        mlp_outputs = mlp_outputs * residual_multiplier
    if self.is_mod and self.route_target == "mlp":
        hidden_states = _apply_routing_mask(mlp_residual, mlp_outputs, routing_mask)
    else:
        hidden_states = mlp_residual + mlp_outputs

    if self.is_mod and self.route_target == "block":
        hidden_states = _apply_routing_mask(block_residual, hidden_states - block_residual, routing_mask)

    if getattr(self, "_router_tuning_returns_hidden_states", False):
        return hidden_states
    outputs: tuple[Any, ...] = (hidden_states,)
    if output_attentions:
        outputs += (self_attn_weights,)
    if use_cache and getattr(self, "_router_tuning_returns_cache", True):
        outputs += (present_key_value,)
    return outputs


def _reset_router_state(layer: nn.Module) -> None:
    layer._last_mod_capacity = None
    layer._last_mod_loss = None


def _patch_single_layer(layer: nn.Module, config: Any, layer_idx: int) -> None:
    if getattr(layer, "_router_tuning_patched", False):
        return
    layer.config = config
    layer.layer_idx = layer_idx
    layer._router_tuning_returns_hidden_states, layer._router_tuning_returns_cache = (
        _decoder_return_contract(layer)
    )
    layer.is_mod = bool(config.is_mod[layer_idx])
    layer.granularity = getattr(config, "granularity", "attn_sequence")
    layer.route_target, layer.route_level = _parse_granularity(layer.granularity)
    layer._fpv_route_fn = None
    layer._fpv_route_supported = True

    if layer.is_mod and not hasattr(layer, "router"):
        layer.router = nn.Linear(config.hidden_size, 1, bias=False)
    if layer.is_mod:
        layer.gradient_scale = getattr(config, "gradient_scale", getattr(layer, "gradient_scale", 0.0)) or 0.0
        target_capacity = getattr(config, "mod_capacity", getattr(layer, "target_mod_capacity", None))
        if isinstance(target_capacity, (list, tuple)):
            target_capacity = target_capacity[layer_idx]
        layer.target_mod_capacity = target_capacity
        layer.threshold = float(getattr(config, "threshold", getattr(layer, "threshold", 0.5)))

    _reset_router_state(layer)
    layer.forward = MethodType(_patched_decoder_layer_forward, layer)
    layer._router_tuning_patched = True


def _looks_like_decoder_layer(layer: nn.Module) -> bool:
    return all(
        hasattr(layer, attr) for attr in ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm")
    )


def _patched_model_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    bound = inspect.signature(self._router_tuning_original_forward).bind_partial(*args, **kwargs)
    past = bound.arguments.get("past_key_values", bound.arguments.get("past_key_value"))
    if past is None:
        for layer in self._router_tuning_layers:
            _reset_router_state(layer)

    outputs = self._router_tuning_original_forward(*args, **kwargs)

    capacities = [
        layer._last_mod_capacity
        for layer in self._router_tuning_layers
        if getattr(layer, "_last_mod_capacity", None) is not None
    ]
    mod_loss = None
    for layer in self._router_tuning_layers:
        if self.training and getattr(layer, "_last_mod_loss", None) is not None:
            mod_loss = layer._last_mod_loss if mod_loss is None else mod_loss + layer._last_mod_loss

    avg_capacity = sum(capacities) / len(capacities) if capacities else None
    if not isinstance(outputs, tuple):
        outputs.mod_capacity = avg_capacity
    if self.training and mod_loss is not None:
        if hasattr(outputs, "loss") and outputs.loss is not None:
            outputs.loss = outputs.loss + mod_loss
        if not isinstance(outputs, tuple):
            outputs.mod_losses = mod_loss
    return outputs


def apply_router_tuning_patch(
    model: nn.Module,
    *,
    router_tuning_repo: str | Path | None = None,
) -> nn.Module:
    """Apply Router-Tuning dynamic-depth patching to a decoder model.

    If ``router_tuning_repo`` (or the ``ROUTERTUNING_REPO`` environment variable)
    is provided, delegates to upstream
    ``utils.model.model_patch.apply_router_tuning_patch``. Otherwise applies
    the minimal pure-PyTorch patch built into this module.
    """
    if getattr(model, "_router_tuning_runtime_patched", False):
        return model

    repo = router_tuning_repo or os.environ.get("ROUTERTUNING_REPO")
    if repo:
        repo_path = str(Path(repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        upstream_mod = importlib.import_module("utils.model.model_patch")
        return upstream_mod.apply_router_tuning_patch(model)

    layers = decoder_layers(model)
    if len(layers) == 0:
        raise ValueError("model has no decoder layers")
    if len(model.config.is_mod) != len(layers):
        raise ValueError(
            f"config.is_mod length ({len(model.config.is_mod)}) does not match decoder layers ({len(layers)})"
        )
    if not _looks_like_decoder_layer(layers[0]):
        raise ValueError(f"unsupported decoder layer type: {layers[0].__class__.__name__}")

    for idx, layer in enumerate(layers):
        _patch_single_layer(layer, model.config, idx)

    model._router_tuning_layers = layers
    model._router_tuning_original_forward = model.forward
    model.forward = MethodType(_patched_model_forward, model)
    model._router_tuning_runtime_patched = True
    return model


def _load_router_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    st_path = checkpoint_dir / "model.safetensors"
    pt_path = checkpoint_dir / "pytorch_model.bin"
    if st_path.exists():
        from safetensors.torch import load_file

        return load_file(str(st_path), device="cpu")
    if pt_path.exists():
        loaded = torch.load(pt_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise RuntimeError(f"unexpected checkpoint object in {pt_path}")
        return loaded
    raise FileNotFoundError(f"no model.safetensors or pytorch_model.bin in {checkpoint_dir}")


def _align_router_parameters(model: nn.Module) -> None:
    for layer in decoder_layers(model):
        router = getattr(layer, "router", None)
        if router is None:
            continue
        ref = next(
            (p for name, p in layer.named_parameters() if "router" not in name),
            None,
        )
        if ref is not None:
            router.to(device=ref.device, dtype=ref.dtype)


def load_router_tuned_model(
    base_model: str | Path,
    router_checkpoint: str | Path,
    *,
    device: str = "cuda",
    dtype: str | torch.dtype = "bfloat16",
    expected_granularity: str | None = "attn_sequence",
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    attn_implementation: str | None = None,
    router_tuning_repo: str | Path | None = None,
) -> nn.Module:
    """Load a frozen base LLM and attach router-only Router-Tuning weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    ckpt_dir = Path(router_checkpoint).resolve()
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"router checkpoint is missing config.json: {ckpt_dir}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    router_fields = {k: raw_cfg[k] for k in _ROUTER_CONFIG_KEYS if k in raw_cfg}
    if "is_mod" not in router_fields:
        raise RuntimeError(f"router checkpoint config.json missing 'is_mod': {cfg_path}")

    granularity = str(router_fields.get("granularity", "attn_sequence")).lower().replace("-", "_")
    if expected_granularity is not None:
        exp = str(expected_granularity).lower().replace("-", "_")
        if granularity != exp:
            raise RuntimeError(f"router granularity is {granularity!r}; expected {exp!r}")
    if granularity not in _TARGET_BY_GRANULARITY:
        raise RuntimeError(f"unsupported router granularity: {granularity!r}")

    config = AutoConfig.from_pretrained(
        str(base_model),
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    for k, v in router_fields.items():
        setattr(config, k, v)
    config.granularity = granularity
    config.use_cache = True

    model_kwargs: dict[str, Any] = {
        "config": config,
        "local_files_only": local_files_only,
        "trust_remote_code": trust_remote_code,
    }
    resolved_dtype = _resolve_dtype(dtype)
    try:
        sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
        if "dtype" in sig.parameters:
            model_kwargs["dtype"] = resolved_dtype
        else:
            model_kwargs["torch_dtype"] = resolved_dtype
    except (TypeError, ValueError):
        model_kwargs["torch_dtype"] = resolved_dtype
    if attn_implementation:
        model_kwargs["attn_implementation"] = attn_implementation
    if device == "auto":
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(str(base_model), **model_kwargs)
    model = apply_router_tuning_patch(model, router_tuning_repo=router_tuning_repo)

    state = _load_router_state(ckpt_dir)
    non_router = [k for k in state if "router" not in k]
    if non_router:
        raise RuntimeError(
            "router checkpoint contains non-router parameters; refusing to mutate backbone: "
            + ", ".join(non_router[:8])
        )
    expected_keys = {name for name, _ in model.named_parameters() if "router" in name}
    supplied_keys = set(state)
    missing = sorted(expected_keys - supplied_keys)
    extra = sorted(supplied_keys - expected_keys)
    if missing:
        raise RuntimeError(f"router checkpoint missing router keys: {missing[:8]}")
    if extra:
        raise RuntimeError(f"router checkpoint has unknown router keys: {extra[:8]}")
    _, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected router checkpoint keys: {unexpected[:8]}")

    exp_target, exp_level = _TARGET_BY_GRANULARITY[granularity]
    routed_layers(model, expected_target=exp_target, expected_level=exp_level)

    model.eval()
    if device != "auto":
        model.to(device)
    _align_router_parameters(model)
    return model


def load_tokenizer(
    base_model: str | Path,
    *,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
    use_fast: bool = False,
) -> Any:
    """Load a tokenizer and ensure ``pad_token`` is set."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(base_model),
        use_fast=use_fast,
        local_files_only=local_files_only,
        trust_remote_code=trust_remote_code,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def compute_action_scales(
    trace: PathTraceBatch,
    *,
    hidden_dim: int | None = None,
    method: str = 'paper',
) -> list[float]:
    """Fit signed action scales on the first 512 training states per frontier.

    The joint study uses four times the median within-state standard deviation,
    rounded to BF16. The earlier RMS rule remains available as method="rms".
    """
    dim = trace.source_feature.shape[1] if hidden_dim is None else int(hidden_dim)
    x = trace.source_feature[:, :dim].float()
    scales: list[float] = []
    for f in range(len(trace.route_layers)):
        mask = trace.frontier_route_index == f
        if not bool(mask.any()):
            scales.append(1.0)
            continue
        if method == "paper":
            scale = float((4 * x[mask][:512].std(-1).median()).bfloat16())
        elif method == "rms":
            scale = float(x[mask].square().mean().sqrt())
        else:
            raise ValueError(f"Unknown scale method: {method}")
        scales.append(scale if scale > 1e-6 else 1.0)
    return scales


def append_source_action_feature(
    trace: PathTraceBatch,
    scales: Sequence[float] | None = None,
) -> PathTraceBatch:
    """Append scaled ``{-1, +1}`` current native action bit to ``source_feature``."""
    num_routes = len(trace.route_layers)
    if scales is None:
        scale_vec = torch.ones(num_routes, dtype=torch.float32)
    else:
        if len(scales) != num_routes:
            raise ValueError(f"expected {num_routes} action scales, got {len(scales)}")
        scale_vec = torch.tensor([float(v) for v in scales], dtype=torch.float32)
    action_sign = 2.0 * trace.current_action.float() - 1.0
    col = (action_sign * scale_vec[trace.frontier_route_index]).unsqueeze(1).to(trace.source_feature.dtype)
    return PathTraceBatch(
        source_feature=torch.cat((trace.source_feature, col), dim=1),
        route_positions=trace.route_positions,
        native_actions=trace.native_actions,
        valid_mask=trace.valid_mask,
        sample_id=trace.sample_id,
        frontier_route_index=trace.frontier_route_index,
        route_layers=trace.route_layers,
        model_id=trace.model_id,
    )


class RouterTunedBackbone:
    """High-level FPV interface over a Router-Tuning dynamic-depth causal LM.

    Supports two workflows:
    1. ``capture_native_trace``: record raw hidden states and exact native
       router decisions into ``PathTraceBatch`` for training/calibration.
    2. ``decode_with_fpv``: pure-PyTorch online decoding driven by an
       ``FPVInferenceService`` and ``DynamicCommitController``.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any = None,
        *,
        model_id: str = "",
        expected_target: str | None = "attn",
        expected_level: str | None = "sequence",
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.model_id = model_id
        self._routed = routed_layers(
            self.model, expected_target=expected_target, expected_level=expected_level
        )
        self.route_layer_indices: tuple[int, ...] = tuple(idx for idx, _ in self._routed)
        self._route_index_by_layer = {idx: f for f, (idx, _) in enumerate(self._routed)}

    @classmethod
    def from_pretrained(
        cls,
        base_model: str | Path,
        router_checkpoint: str | Path,
        *,
        model_id: str = "",
        device: str = "cuda",
        dtype: str | torch.dtype = "bfloat16",
        expected_granularity: str = "attn_sequence",
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        attn_implementation: str | None = None,
        router_tuning_repo: str | Path | None = None,
        use_fast_tokenizer: bool = False,
    ) -> "RouterTunedBackbone":
        model = load_router_tuned_model(
            base_model,
            router_checkpoint,
            device=device,
            dtype=dtype,
            expected_granularity=expected_granularity,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            router_tuning_repo=router_tuning_repo,
        )
        tokenizer = load_tokenizer(
            base_model,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            use_fast=use_fast_tokenizer,
        )
        target, level = _TARGET_BY_GRANULARITY[expected_granularity.lower().replace("-", "_")]
        return cls(
            model,
            tokenizer,
            model_id=model_id or Path(str(base_model)).name,
            expected_target=target,
            expected_level=level,
        )

    @property
    def layers(self) -> nn.ModuleList:
        return decoder_layers(self.model)

    @property
    def routed_layers(self) -> list[tuple[int, nn.Module]]:
        return self._routed

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _clear_route_overrides(self) -> None:
        for _, layer in self._routed:
            layer._fpv_route_fn = None

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        warmup_steps: int = 8,
    ) -> tuple[Any, torch.Tensor, int]:
        """Run Native prefill and optional greedy warm-up decode steps."""
        self._clear_route_overrides()
        ids = input_ids.to(device=self.device, dtype=torch.long)
        attn_mask = torch.ones_like(ids)
        out = self.model(input_ids=ids, attention_mask=attn_mask, use_cache=True, return_dict=True)
        past = out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        seq_len = int(ids.shape[1])
        del out
        for _ in range(int(warmup_steps)):
            seq_len += 1
            step_mask = torch.ones((ids.shape[0], seq_len), device=self.device, dtype=torch.long)
            out = self.model(
                input_ids=next_token,
                attention_mask=step_mask,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            past = out.past_key_values
            next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            del out
        return past, next_token, seq_len

    @torch.inference_mode()
    def capture_native_trace(
        self,
        input_ids: torch.Tensor,
        *,
        decode_steps: int = 16,
        warmup_steps: int = 8,
        sample_id_base: int = 0,
        model_id: str | None = None,
        append_source_action: bool = True,
        source_action_scales: Sequence[float] | None = None,
    ) -> PathTraceBatch:
        """Collect Native suffix traces for one prompt via forward hooks.

        Captures raw hidden states *before* ``input_layernorm`` and the exact
        binary native router decisions across all routed layers.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("input_ids must have shape [1, seq_len]")
        past, next_token, seq_len = self.prefill(input_ids, warmup_steps=warmup_steps)

        sources: dict[int, torch.Tensor] = {}
        actions: dict[int, torch.Tensor] = {}
        recording = False
        handles = []

        def _make_source_hook(frontier: int) -> Callable[..., None]:
            def hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                if recording:
                    sources[frontier] = args[0][0, -1].detach().clone()

            return hook

        def _make_action_hook(frontier: int, threshold: float) -> Callable[..., None]:
            def hook(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
                if recording:
                    actions[frontier] = (torch.sigmoid(output.reshape(-1)[-1]) >= threshold).detach().clone()

            return hook

        for f, (_, layer) in enumerate(self._routed):
            handles.append(layer.register_forward_pre_hook(_make_source_hook(f)))
            handles.append(layer.router.register_forward_hook(_make_action_hook(f, float(layer.threshold))))

        rows: list[PathTraceBatch] = []
        n_routes = len(self._routed)
        label = self.model_id if model_id is None else model_id
        try:
            recording = True
            for step in range(int(decode_steps)):
                sources.clear()
                actions.clear()
                seq_len += 1
                step_mask = torch.ones((1, seq_len), device=self.device, dtype=torch.long)
                out = self.model(
                    input_ids=next_token,
                    attention_mask=step_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                if len(sources) != n_routes or len(actions) != n_routes:
                    raise RuntimeError(
                        f"incomplete native capture at step {step}: got {len(sources)}/{len(actions)} of {n_routes}"
                    )
                x = torch.stack([sources[f] for f in range(n_routes)]).cpu()
                a = torch.stack([actions[f] for f in range(n_routes)]).long().cpu()
                rows.append(
                    build_suffix_trace(
                        x,
                        a,
                        self.route_layer_indices,
                        sample_id=int(sample_id_base) + step,
                        model_id=label,
                    )
                )
                past = out.past_key_values
                next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                del out
        finally:
            recording = False
            for h in handles:
                h.remove()

        batch = concat_traces(rows)
        if append_source_action:
            batch = append_source_action_feature(batch, scales=source_action_scales)
        return batch

    @torch.inference_mode()
    def decode_with_fpv(
        self,
        input_ids: torch.Tensor,
        service: FPVInferenceService,
        *,
        tau: float | None = None,
        max_new_tokens: int = 32,
        warmup_steps: int = 0,
        source_action_scales: Sequence[float] | None = None,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Reference pure-PyTorch greedy decode loop controlled by FPV.

        Demonstrates how ``FPVInferenceService`` and ``DynamicCommitController``
        govern a Router-Tuned backbone: committed future actions bypass
        ``layer.router`` (and skipped attention layers bypass Q/attn/O while
        updating K/V cache); rejected prefixes fall back cleanly to Native.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("input_ids must have shape [1, seq_len]")
        if tuple(service.route_layers) != self.route_layer_indices:
            raise ValueError(
                f"service route_layers {service.route_layers} do not match backbone {self.route_layer_indices}"
            )
        tau = service.default_tau if tau is None else tau
        if source_action_scales is None:
            source_action_scales = service.source_action_scales
        in_dim = int(service.head.frm.input_dim)
        if in_dim == self.hidden_size + 1:
            use_source_action = True
        elif in_dim == self.hidden_size:
            use_source_action = False
        else:
            raise ValueError(
                f"FPV input_dim={in_dim} incompatible with backbone hidden_size={self.hidden_size} "
                f"(expected {self.hidden_size} or {self.hidden_size + 1})"
            )

        n_routes = len(self._routed)
        if source_action_scales is not None:
            if len(source_action_scales) != n_routes:
                raise ValueError(f"expected {n_routes} action scales, got {len(source_action_scales)}")
            scales = [float(v) for v in source_action_scales]
        else:
            scales = [1.0] * n_routes

        for _, layer in self._routed:
            if not getattr(layer, "_fpv_route_supported", False):
                raise RuntimeError(
                    "backbone was patched with an external patcher lacking '_fpv_route_fn' support; "
                    "use the built-in apply_router_tuning_patch for pure-PyTorch decode_with_fpv"
                )

        past, next_token, seq_len = self.prefill(input_ids, warmup_steps=warmup_steps)
        generated: list[int] = []
        telemetry = {
            "forecast_calls": 0,
            "native_router_calls": 0,
            "committed_future_steps": 0,
            "active_layers": 0,
            "skipped_layers": 0,
        }

        try:
            for _ in range(int(max_new_tokens)):
                token_id = int(next_token[0, 0].item())
                generated.append(token_id)
                if eos_token_id is not None and token_id == int(eos_token_id):
                    break

                ctrl = service.new_controller()

                def _route_fn(
                    layer: nn.Module,
                    hidden_states: torch.Tensor,
                    attn_inputs: torch.Tensor,
                ) -> int | None:
                    f = self._route_index_by_layer[layer.layer_idx]
                    if not use_source_action and not len(ctrl.buffer) and f < n_routes - 1:
                        service.decide_token_step(ctrl, hidden_states[0, -1], tau=tau)
                    _, action = ctrl.consume()
                    if action == -1:
                        logits = layer.router(attn_inputs.mean(dim=1, keepdim=True))
                        action = int((torch.sigmoid(logits.reshape(-1)[-1]) >= layer.threshold).item())
                        telemetry["native_router_calls"] += 1
                    else:
                        telemetry["committed_future_steps"] += 1

                    # The last committed action can seed the next call, just like a native action.
                    # The controller has already consumed f, so enqueue future positions only.
                    if use_source_action and not len(ctrl.buffer) and f < n_routes - 1:
                        h = hidden_states[0, -1]
                        bit = h.new_tensor([(2 * action - 1) * scales[f]])
                        pred = service.predict_frontier(torch.cat((h, bit)), f, tau)
                        ctrl.decide(pred["actions"][0, 1:], pred["prefix_risk"][0, 1:], tau)

                    if action == 1:
                        telemetry["active_layers"] += 1
                    else:
                        telemetry["skipped_layers"] += 1
                    return action

                for _, layer in self._routed:
                    layer._fpv_route_fn = _route_fn

                seq_len += 1
                step_mask = torch.ones((1, seq_len), device=self.device, dtype=torch.long)
                out = self.model(
                    input_ids=next_token,
                    attention_mask=step_mask,
                    past_key_values=past,
                    use_cache=True,
                    return_dict=True,
                )
                telemetry["forecast_calls"] += ctrl.forecast_calls
                past = out.past_key_values
                next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)
                del out
        finally:
            self._clear_route_overrides()

        text = None
        if self.tokenizer is not None:
            text = self.tokenizer.decode(generated, skip_special_tokens=True)

        return {
            "generated_ids": generated,
            "generated_text": text,
            "steps": len(generated),
            **telemetry,
        }
