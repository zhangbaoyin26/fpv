"""Model architectures for Joint FPV and Router-Tuning backbones."""

from .backbone import (
    DEFAULT_ROUTERTUNING_SUBMODULE,
    RouterTunedBackbone,
    append_source_action_feature,
    apply_router_tuning_patch,
    compute_action_scales,
    decoder_layers,
    load_router_tuned_model,
    load_tokenizer,
    resolve_router_tuning_repo,
    routed_layers,
)
from .forecast import (
    ParallelPathTransformer,
    PathModelOutput,
    build_forecast,
    choose_prefix_length,
    mask_hidden_features,
)
from .joint_fpv import (
    FPVBranch,
    FPVModel,
    JointBranch,
    JointFPV,
    fit_temperatures,
    joint_objective,
    load_checkpoint,
    load_joint,
    select,
)

__all__ = [
    # Router-Tuning base backbone
    "DEFAULT_ROUTERTUNING_SUBMODULE",
    "resolve_router_tuning_repo",
    "decoder_layers",
    "routed_layers",
    "apply_router_tuning_patch",
    "load_router_tuned_model",
    "load_tokenizer",
    "compute_action_scales",
    "append_source_action_feature",
    "RouterTunedBackbone",
    # Joint FPV architectures & objectives
    "PathModelOutput",
    "ParallelPathTransformer",
    "build_forecast",
    "choose_prefix_length",
    "mask_hidden_features",
    "JointBranch",
    "JointFPV",
    "FPVBranch",
    "FPVModel",
    "joint_objective",
    "fit_temperatures",
    "load_joint",
    "load_checkpoint",
    "select",
]
