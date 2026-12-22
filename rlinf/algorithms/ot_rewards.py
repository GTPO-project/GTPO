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

"""
Temporal Optimal Transport reward computation for GRPO.

Adapted from TemporalOT (NeurIPS 2024): uses masked Sinkhorn OT to compute
per-chunk alignment scores between a trajectory and a reference trajectory.
These scores serve as credit-assignment weights for decomposing trajectory-level
GRPO advantages into chunk-level advantages.
"""

import logging
from functools import lru_cache

import numpy as np
import torch
from scipy.special import logsumexp

logger = logging.getLogger(__name__)


def cosine_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine distance matrix: C[i,j] = 1 - cos(x_i, y_j).

    Args:
        x: [N, D] feature matrix.
        y: [M, D] feature matrix.

    Returns:
        [N, M] distance matrix with values in [0, 2].
    """
    x = x.float()
    y = y.float()
    C = torch.mm(x, y.T)
    x_norm = torch.norm(x, p=2, dim=1, keepdim=True)
    y_norm = torch.norm(y, p=2, dim=1, keepdim=True)
    norms = torch.mm(x_norm, y_norm.T)
    return 1 - C / (norms + 1e-8)


def euclidean_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pairwise euclidean distance matrix.

    Args:
        x: [N, D] feature matrix.
        y: [M, D] feature matrix.

    Returns:
        [N, M] distance matrix.
    """
    return torch.cdist(x.float(), y.float(), p=2)


@lru_cache(maxsize=64)
def build_temporal_mask(n: int, m: int, mask_k: int) -> np.ndarray:
    """Build a band mask that restricts OT to temporally local matches.

    Only allows matching between timestep i and j when |i/n - j/m| is small,
    generalised to handle different sequence lengths. Results are cached since
    the same (n, m, mask_k) is reused across trajectories in a group.

    Args:
        n: source sequence length.
        m: target sequence length.
        mask_k: half-bandwidth (number of allowed off-diagonal positions).

    Returns:
        [n, m] binary numpy array.
    """
    if n == m:
        return np.triu(np.tril(np.ones((n, m)), k=mask_k), k=-mask_k)
    row_idx = np.arange(n).reshape(-1, 1) / max(n - 1, 1)
    col_idx = np.arange(m).reshape(1, -1) / max(m - 1, 1)
    diff = np.abs(row_idx - col_idx)
    threshold = mask_k / max(n, m)
    return (diff <= threshold).astype(np.float64)


def mask_sinkhorn(
    a: np.ndarray,
    b: np.ndarray,
    M: np.ndarray,
    mask: np.ndarray,
    reg: float = 0.01,
    num_iter_max: int = 100,
    stop_thr: float = 1e-9,
) -> np.ndarray:
    """Log-domain Sinkhorn with temporal band mask.

    Args:
        a: [N] source marginal (uniform).
        b: [M] target marginal (uniform).
        M: [N, M] cost matrix (non-negative).
        mask: [N, M] binary mask (1 = allowed, 0 = forbidden).
        reg: entropic regularization coefficient.
        num_iter_max: maximum Sinkhorn iterations.
        stop_thr: convergence threshold on marginal error.

    Returns:
        [N, M] transport plan.
    """
    Mr = -M / reg * mask + (-1e6) * (1 - mask)
    loga = np.log(a + 1e-30)
    logb = np.log(b + 1e-30)

    u = np.zeros(len(a))
    v = np.zeros(len(b))

    for i in range(num_iter_max):
        v = logb - logsumexp(Mr + u[:, None], axis=0)
        u = loga - logsumexp(Mr + v[None, :], axis=1)

        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v))):
            logger.warning("Sinkhorn diverged at iter %d, returning uniform plan", i)
            return np.outer(a, b)

        if i % 10 == 0:
            tmp_pi = np.exp(Mr + u[:, None] + v[None, :])
            err = np.linalg.norm(tmp_pi.sum(0) - b)
            if err < stop_thr:
                return tmp_pi

    return np.exp(Mr + u[:, None] + v[None, :])


def compute_ot_transport_plan(
    cost_matrix: torch.Tensor,
    mask: np.ndarray,
    epsilon: float = 0.01,
    niter: int = 100,
) -> torch.Tensor:
    """Compute masked optimal transport plan via Sinkhorn.

    Args:
        cost_matrix: [N, M] cost matrix (torch, on any device).
        mask: [N, M] temporal band mask (numpy).
        epsilon: Sinkhorn regularization.
        niter: max Sinkhorn iterations.

    Returns:
        [N, M] transport plan (torch, same device as cost_matrix).
    """
    n, m = cost_matrix.shape
    a = np.ones(n) / n
    b = np.ones(m) / m
    c_m = cost_matrix.detach().cpu().float().numpy()

    plan = mask_sinkhorn(a, b, c_m, mask, reg=epsilon, num_iter_max=niter)
    plan = torch.from_numpy(plan).to(device=cost_matrix.device, dtype=torch.float32)
    return plan


def compute_ot_chunk_rewards(
    traj_features: torch.Tensor,
    ref_features: torch.Tensor,
    mask_k: int,
    epsilon: float = 0.01,
    niter: int = 100,
    distance_fn: str = "cosine",
) -> torch.Tensor:
    """Compute per-chunk OT alignment rewards for a single trajectory pair.

    Higher reward = better alignment with the reference at that chunk.

    Args:
        traj_features: [T, D] feature sequence of the trajectory to evaluate.
        ref_features: [T_ref, D] feature sequence of the reference trajectory.
        mask_k: temporal band mask half-bandwidth.
        epsilon: Sinkhorn regularization.
        niter: max Sinkhorn iterations.
        distance_fn: "cosine" or "euclidean".

    Returns:
        [T] per-chunk alignment scores (higher = better alignment).
    """
    if distance_fn == "cosine":
        cost_matrix = cosine_distance(traj_features, ref_features)
    elif distance_fn == "euclidean":
        cost_matrix = euclidean_distance(traj_features, ref_features)
    else:
        raise ValueError(f"Unknown distance function: {distance_fn}")

    n, m = cost_matrix.shape
    mask = build_temporal_mask(n, m, mask_k)

    transport_plan = compute_ot_transport_plan(cost_matrix, mask, epsilon, niter)

    # Per-timestep expected cost: sum_j Pi[i,j] * C[i,j]
    # Negate so higher = better alignment (lower cost)
    chunk_rewards = -(transport_plan * cost_matrix).sum(dim=1)
    return chunk_rewards


def _compute_pair_ot(
    traj_feat_shifted: torch.Tensor,
    ref_feat_shifted: torch.Tensor,
    mask_k: int,
    epsilon: float,
    niter: int,
    distance_fn: str,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor]:
    """Compute the masked OT plan and per-chunk OT rewards for one (traj, ref) pair.

    Args:
        traj_feat_shifted: [N, D] shifted features of the trajectory to score.
        ref_feat_shifted: [M, D] shifted features of the reference (teacher).
        mask_k: temporal band mask half-bandwidth.
        epsilon: Sinkhorn regularization.
        niter: max Sinkhorn iterations.
        distance_fn: "cosine" or "euclidean".

    Returns:
        (ot_rewards, cost_matrix, temporal_mask, transport_plan) where
        ot_rewards is [N] per-chunk alignment scores (higher = better aligned).
    """
    if distance_fn == "cosine":
        cost_matrix = cosine_distance(traj_feat_shifted, ref_feat_shifted)
    elif distance_fn == "euclidean":
        cost_matrix = euclidean_distance(traj_feat_shifted, ref_feat_shifted)
    else:
        raise ValueError(f"Unknown distance function: {distance_fn}")

    n_src, m_ref = cost_matrix.shape
    temporal_mask = build_temporal_mask(n_src, m_ref, mask_k)
    transport_plan = compute_ot_transport_plan(
        cost_matrix, temporal_mask, epsilon, niter
    )
    ot_rewards = -(transport_plan * cost_matrix).sum(dim=1)
    return ot_rewards, cost_matrix, temporal_mask, transport_plan


def compute_ot_weights_for_group(
    features: torch.Tensor,
    dones: torch.Tensor,
    scores: torch.Tensor,
    group_size: int,
    mask_k: int,
    epsilon: float = 0.01,
    niter: int = 100,
    temperature: float = 1.0,
    distance_fn: str = "cosine",
    teacher_strategy: str = "best",
    debug: bool = False,
    debug_max_groups: int = 2,
) -> tuple[torch.Tensor, dict | None]:
    """Compute OT-based chunk-level penalty weights for a GRPO group.

    For each group of trajectories from the same initial state, every failing
    (student) trajectory is aligned against a reference (teacher) trajectory and
    receives **inverted** per-chunk OT weights: chunks that deviate more from the
    teacher get higher weight so that the negative advantage is amplified on the
    steps that went wrong.

    Two teacher-selection strategies are supported:

    - ``"best"`` (default): the single highest-scoring trajectory in the group is
      the teacher for every other trajectory. One global teacher per group.
    - ``"nearest"``: the teacher pool is all above-average (positive-advantage)
      trajectories; each student is matched to the teacher with the lowest OT
      transport cost, i.e. its most similar successful sibling. If no above-average
      candidate has enough valid steps the group falls back to ``"best"``.

    features[t] is the observation **before** action[t] executes, i.e. the
    result of action[t-1]. Therefore the OT similarity at features[t] should
    credit action[t-1], not action[t]. We handle this by computing OT on
    features[1:] and assigning the resulting weights to actions[0:T-2].

    Args:
        features: [n_steps, B, D] observation features (e.g. env states).
            n_steps and B dimensions follow the same convention as rewards.
        dones: [n_steps+1, B] done flags.
        scores: [num_groups, group_size] trajectory-level scores.
        group_size: number of trajectories per group.
        mask_k: temporal band mask half-bandwidth.
        epsilon: Sinkhorn regularization.
        niter: max Sinkhorn iterations.
        temperature: softmax temperature for converting OT rewards to weights.
        distance_fn: "cosine" or "euclidean".
        teacher_strategy: "best" (one global best teacher) or "nearest"
            (per-student most-similar teacher).
        debug: if True, collect per-pair OT artifacts for visualization.
        debug_max_groups: max number of groups to collect debug info for.

    Returns:
        (weights, debug_info): weights is [n_steps, B] per-chunk weights.
        debug_info is None when debug=False, otherwise a dict with key
        "pairs" containing a list of per-pair dicts.
    """
    if teacher_strategy not in ("best", "nearest"):
        raise ValueError(f"Unknown teacher_strategy: {teacher_strategy}")

    n_steps, B = features.shape[0], features.shape[1]
    num_groups = B // group_size

    weights = torch.ones(n_steps, B, device=features.device, dtype=torch.float32)

    debug_info: dict | None = None
    if debug:
        debug_info = {"pairs": []}
    debug_groups_collected = 0

    for g in range(num_groups):
        group_start = g * group_size

        group_scores = scores[g]  # [group_size]

        # Skip OT for zero-variance groups (all succeed or all fail):
        # credit assignment is meaningless when all trajectories are equivalent.
        if group_scores.std() < 1e-8:
            continue

        # Precompute shifted valid features and valid-step indices per member.
        member_feat_shifted: list[torch.Tensor | None] = []
        member_valid_indices: list[torch.Tensor | None] = []
        for i in range(group_size):
            gi = group_start + i
            valid_mask = _get_valid_mask(dones, gi, n_steps)
            feat_valid = features[:, gi, :][valid_mask]
            if feat_valid.shape[0] <= 1:
                member_feat_shifted.append(None)
                member_valid_indices.append(None)
            else:
                # Shift: features[1:] reflect results of actions[0:T-2]
                member_feat_shifted.append(feat_valid[1:])
                member_valid_indices.append(torch.where(valid_mask)[0])

        best_idx_in_group = int(group_scores.argmax().item())

        # Build the teacher candidate pool.
        if teacher_strategy == "nearest":
            group_mean = group_scores.mean()
            teacher_idxs = [
                i
                for i in range(group_size)
                if group_scores[i] > group_mean and member_feat_shifted[i] is not None
            ]
            if len(teacher_idxs) == 0:
                teacher_idxs = [best_idx_in_group]
        else:  # "best"
            teacher_idxs = [best_idx_in_group]

        if member_feat_shifted[teacher_idxs[0]] is None and len(teacher_idxs) == 1:
            # Sole best teacher has too few valid steps -> nothing to align against.
            continue

        collect_debug_for_group = debug and debug_groups_collected < debug_max_groups
        group_debug_collected = False

        for i in range(group_size):
            # A trajectory is never its own student.
            if i in teacher_idxs:
                continue

            traj_feat_shifted = member_feat_shifted[i]
            if traj_feat_shifted is None:
                continue

            traj_global_idx = group_start + i

            # Pick the teacher with the lowest OT transport cost (most similar).
            # With a single candidate this reduces to the "best" strategy.
            best_pair = None
            for t in teacher_idxs:
                ref_feat_shifted = member_feat_shifted[t]
                if ref_feat_shifted is None:
                    continue
                ot_rewards, cost_matrix, temporal_mask, transport_plan = (
                    _compute_pair_ot(
                        traj_feat_shifted,
                        ref_feat_shifted,
                        mask_k,
                        epsilon,
                        niter,
                        distance_fn,
                    )
                )
                # Total expected transport cost; lower = more similar.
                total_cost = float((-ot_rewards).sum().item())
                if best_pair is None or total_cost < best_pair[0]:
                    best_pair = (
                        total_cost,
                        t,
                        ot_rewards,
                        cost_matrix,
                        temporal_mask,
                        transport_plan,
                    )

            if best_pair is None:
                continue

            _, chosen_t, ot_rewards, cost_matrix, temporal_mask, transport_plan = (
                best_pair
            )

            n_shifted = ot_rewards.shape[0]
            ot_w = torch.softmax(-ot_rewards / temperature, dim=0) * n_shifted

            # Assign to actions[0:T-2]; action[T-1] keeps default weight 1.0
            valid_indices = member_valid_indices[i]
            weights[valid_indices[:n_shifted], traj_global_idx] = ot_w

            if collect_debug_for_group and not group_debug_collected:
                debug_info["pairs"].append(
                    {
                        "group_idx": g,
                        # best_idx_in_group is kept for plotting compatibility and
                        # reports the teacher actually used for this student.
                        "best_idx_in_group": chosen_t,
                        "teacher_idx_in_group": chosen_t,
                        "teacher_strategy": teacher_strategy,
                        "traj_idx_in_group": i,
                        "group_scores": group_scores.detach().cpu().numpy(),
                        "cost_matrix": cost_matrix.detach().cpu().numpy(),
                        "temporal_mask": temporal_mask,
                        "transport_plan": transport_plan.detach().cpu().numpy(),
                        "ot_rewards": ot_rewards.detach().cpu().numpy(),
                        "ot_weights": ot_w.detach().cpu().numpy(),
                    }
                )
                group_debug_collected = True

        if group_debug_collected:
            debug_groups_collected += 1

    return weights, debug_info


def _get_valid_mask(dones: torch.Tensor, traj_idx: int, n_steps: int) -> torch.Tensor:
    """Get a boolean mask of valid (pre-done) steps for a single trajectory.

    Aligned with compute_loss_mask: valid = strictly before the first done.

    Args:
        dones: [n_steps+1, B] done flags.
        traj_idx: index into the B dimension.
        n_steps: number of action steps.

    Returns:
        [n_steps] boolean mask.
    """
    traj_dones = dones[1:, traj_idx]  # [n_steps], dones[0] is the initial state
    cumulative_done = torch.cumsum(traj_dones.float(), dim=0)
    valid = cumulative_done == 0
    return valid
