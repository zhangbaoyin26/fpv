"""Minimal open-source implementation of Forecast-Path Verification (FPV)."""

from .backbone import (
    RouterTunedBackbone,
    append_source_action_feature,
    apply_router_tuning_patch,
    compute_action_scales,
    decoder_layers,
    load_router_tuned_model,
    load_tokenizer,
    routed_layers,
)
from .calibration import (
    fit_temperatures,
    select_risk_threshold,
    wilson_upper_bound,
)
from .inference import (
    CommitBuffer,
    CommitDecision,
    DynamicCommitController,
    FPVInferenceService,
    ParallelPathRiskInference,
)
from .joint import JointBranch, JointFPV, joint_objective, load_joint, select
from .models import (
    ParallelPathTransformer,
    PathModelOutput,
    PrefixConfidenceProjection,
    PrefixRiskConfig,
    PrefixRiskTransformer,
    build_forecast,
    build_verify,
    calibrated_logits,
    choose_prefix_length,
    mask_hidden_features,
    prefix_any_error_targets,
)
from .trace import (
    PathTraceBatch,
    build_suffix_trace,
    concat_traces,
)

__all__ = [
    # Router-Tuning backbone integration
    "decoder_layers",
    "routed_layers",
    "apply_router_tuning_patch",
    "load_router_tuned_model",
    "load_tokenizer",
    "compute_action_scales",
    "append_source_action_feature",
    "RouterTunedBackbone",
    "JointBranch", "JointFPV", "joint_objective", "load_joint", "select",
    # Models & primitives
    "PathModelOutput",
    "ParallelPathTransformer",
    "PrefixRiskConfig",
    "PrefixConfidenceProjection",
    "PrefixRiskTransformer",
    "build_forecast",
    "build_verify",
    "calibrated_logits",
    "prefix_any_error_targets",
    "choose_prefix_length",
    "mask_hidden_features",
    # Trace data structures
    "PathTraceBatch",
    "build_suffix_trace",
    "concat_traces",
    # Calibration
    "fit_temperatures",
    "wilson_upper_bound",
    "select_risk_threshold",
    # Inference service
    "CommitDecision",
    "CommitBuffer",
    "DynamicCommitController",
    "ParallelPathRiskInference",
    "FPVInferenceService",
]
