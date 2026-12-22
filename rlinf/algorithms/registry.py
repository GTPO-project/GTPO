# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import wraps
from typing import Callable, Optional

import torch

from rlinf.algorithms.utils import (
    calculate_scores,
    postprocess_embodied_advantages_outputs,
    postprocess_loss_metric,
    postprocess_reasoning_advantages_outputs,
    preprocess_embodied_advantages_inputs,
    preprocess_loss_inputs,
    preprocess_reasoning_advantages_inputs,
)

ADV_REGISTRY: dict[str, Callable] = {}


def register_advantage(name: str):
    """Decorator to register advantage & returns function."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        ADV_REGISTRY[name.lower()] = wrapper
        return wrapper

    return decorator


def get_adv_and_returns(name: str) -> Callable:
    """Retrieve registered advantage function by name."""
    if name.lower() not in ADV_REGISTRY:
        raise ValueError(
            f"Advantage '{name}' not registered. Available: {list(ADV_REGISTRY.keys())}"
        )
    return ADV_REGISTRY[name.lower()]


LOSS_REGISTRY: dict[str, Callable] = {}


def register_policy_loss(name: str):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return fn(*args, **kwargs)

        LOSS_REGISTRY[name.lower()] = wrapper
        return wrapper

    return decorator


def get_policy_loss(name: str):
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Loss {name} not registered")
    return LOSS_REGISTRY[name]


def policy_loss(**kwargs) -> tuple[torch.Tensor, dict]:
    """
    Unified actor loss entry.
    """
    loss_type = kwargs["loss_type"]
    loss_fn = get_policy_loss(loss_type)

    task_type = kwargs["task_type"]
    if task_type == "embodied":
        kwargs = preprocess_loss_inputs(**kwargs)

    loss, metrics_data = loss_fn(**kwargs)

    if task_type == "embodied":
        metrics_data = postprocess_loss_metric(metrics_data)
    return loss, metrics_data


def calculate_adv_and_returns(**kwargs) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Unified entry for advantage + return computation.
    Accepts variable keyword arguments, preprocesses them, then dispatches
    to specific algorithm via registry.
    """
    adv_type = kwargs["adv_type"]
    fn = get_adv_and_returns(adv_type)

    task_type = kwargs["task_type"]
    if task_type == "embodied":
        # For grpo_ot, save pre-flattened features and dones before preprocessing
        features_for_ot = kwargs.pop("features", None)
        ot_params = {
            k: kwargs.pop(k) for k in list(kwargs.keys()) if k.startswith("ot_")
        }

        kwargs = preprocess_embodied_advantages_inputs(**kwargs)

        if adv_type == "grpo_ot":
            # Preprocess features to match the flattened [n_steps, B] layout
            if features_for_ot is not None:
                features_for_ot = _preprocess_features_for_ot(features_for_ot, kwargs)
            kwargs["features"] = features_for_ot
            kwargs.update(ot_params)

        if adv_type != "gae":
            # calculate_scores compresses step-level rewards into trajectory scalars;
            # for grpo_ot we still need the pre-score dones, so save them
            pre_score_dones = kwargs["dones"]
            kwargs = calculate_scores(**kwargs)
            if adv_type == "grpo_ot":
                # Downsample dones to chunk-level to match features' time dimension.
                # After preprocess, dones are action-level [n_steps+1, B] but features
                # are chunk-level [n_chunk_steps, B, D]. Reshape and take max per chunk.
                ot_dones = pre_score_dones
                if features_for_ot is not None:
                    feat_n_steps = features_for_ot.shape[0]
                    dones_n_steps = pre_score_dones.shape[0] - 1
                    if dones_n_steps != feat_n_steps:
                        chunk_size_ot = dones_n_steps // feat_n_steps
                        dones_body = pre_score_dones[1:]  # [dones_n_steps, B]
                        dones_chunked = dones_body.reshape(
                            feat_n_steps, chunk_size_ot, -1
                        ).max(dim=1)[0]
                        ot_dones = torch.cat(
                            [pre_score_dones[:1], dones_chunked], dim=0
                        )
                kwargs["dones"] = ot_dones

        fn_result = fn(**kwargs)
        # grpo_ot with ot_debug=True returns (advantages, returns, debug_info)
        if len(fn_result) == 3:
            advantages, returns, ot_debug_info = fn_result
        else:
            advantages, returns = fn_result
            ot_debug_info = None
        res = postprocess_embodied_advantages_outputs(
            advantages=advantages, returns=returns, **kwargs
        )
        if ot_debug_info is not None:
            res["ot_debug_info"] = ot_debug_info
    else:
        # reasoning tasks
        kwargs = preprocess_reasoning_advantages_inputs(**kwargs)
        advantages, returns = fn(**kwargs)
        res = postprocess_reasoning_advantages_outputs(advantages, returns)
    return res


def _preprocess_features_for_ot(features: torch.Tensor, kwargs: dict) -> torch.Tensor:
    """Reshape observation features to match the flattened [n_steps, B, D] layout.

    Input features shape: [n_chunk_steps, bsz, chunk_size, D] or [n_chunk_steps, bsz, D]
    After preprocessing: [n_steps, B, D] (same B dimension as rewards after flatten)
    """
    reward_type = kwargs.get("reward_type", "action_level")

    if features.dim() == 4:
        num_chunk, bsz, chunk_size, feat_dim = features.shape
        if reward_type == "chunk_level":
            features = features.mean(dim=2, keepdim=True)
            chunk_size = 1
        features = features.transpose(1, 2).reshape(
            num_chunk * chunk_size, bsz, feat_dim
        )
    elif features.dim() == 3:
        pass
    else:
        raise ValueError(f"Unexpected features shape: {features.shape}")

    return features


LOSS_SCALE_REGISTRY: dict[str, Callable] = {}


def register_loss_scale(name: str):
    def decorator(fn):
        LOSS_SCALE_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def get_loss_scales(names: list[str]) -> list[Callable]:
    loss_scales = []
    for name in names:
        if name not in LOSS_SCALE_REGISTRY:
            raise ValueError(f"Loss scale process {name} not registered")
        loss_scales.append(LOSS_SCALE_REGISTRY[name])
    return loss_scales


TOOLCALL_PARSER_REGISTRY: dict[str, Callable] = {}


def register_toolcall_parser(name: str):
    def decorator(cls):
        TOOLCALL_PARSER_REGISTRY[name.lower()] = cls
        return cls

    return decorator


def get_toolcall_parser(name: str) -> Callable:
    if name not in TOOLCALL_PARSER_REGISTRY:
        raise ValueError(f"Toolcall parser {name} not registered")
    cls = TOOLCALL_PARSER_REGISTRY[name]
    return cls()
