"""Unit tests for GRPO-OT (Temporal OT chunk-level advantage) implementation."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from rlinf.algorithms.ot_rewards import (
    build_temporal_mask,
    compute_ot_chunk_rewards,
    compute_ot_weights_for_group,
    cosine_distance,
    euclidean_distance,
    mask_sinkhorn,
)


class TestDistanceFunctions:
    def test_cosine_distance_identical(self):
        x = torch.randn(5, 8)
        dist = cosine_distance(x, x)
        assert dist.shape == (5, 5)
        assert torch.allclose(torch.diag(dist), torch.zeros(5), atol=1e-5)

    def test_cosine_distance_range(self):
        x = torch.randn(10, 16)
        y = torch.randn(8, 16)
        dist = cosine_distance(x, y)
        assert dist.shape == (10, 8)
        assert (dist >= -0.1).all(), "Cosine distance should be >= 0"
        assert (dist <= 2.1).all(), "Cosine distance should be <= 2"

    def test_euclidean_distance_identical(self):
        x = torch.randn(5, 8)
        dist = euclidean_distance(x, x)
        assert torch.allclose(torch.diag(dist), torch.zeros(5), atol=1e-5)

    def test_euclidean_distance_shape(self):
        x = torch.randn(10, 16)
        y = torch.randn(8, 16)
        dist = euclidean_distance(x, y)
        assert dist.shape == (10, 8)


class TestTemporalMask:
    def test_square_mask(self):
        mask = build_temporal_mask(10, 10, mask_k=2)
        assert mask.shape == (10, 10)
        assert mask[0, 0] == 1
        assert mask[0, 2] == 1
        assert mask[0, 3] == 0
        assert mask[5, 5] == 1
        assert mask[9, 9] == 1

    def test_mask_symmetry(self):
        mask = build_temporal_mask(10, 10, mask_k=3)
        np.testing.assert_array_equal(mask, mask.T)

    def test_rectangular_mask(self):
        mask = build_temporal_mask(10, 5, mask_k=2)
        assert mask.shape == (10, 5)
        assert mask.sum() > 0

    def test_large_bandwidth_full_mask(self):
        mask = build_temporal_mask(5, 5, mask_k=10)
        np.testing.assert_array_equal(mask, np.ones((5, 5)))


class TestMaskSinkhorn:
    def test_valid_transport_plan(self):
        n = 10
        a = np.ones(n) / n
        b = np.ones(n) / n
        M = np.random.rand(n, n)
        mask = build_temporal_mask(n, n, mask_k=3)

        plan = mask_sinkhorn(a, b, M, mask, reg=0.01, num_iter_max=200)

        assert plan.shape == (n, n)
        np.testing.assert_allclose(plan.sum(axis=1), a, atol=5e-3)
        np.testing.assert_allclose(plan.sum(axis=0), b, atol=5e-3)
        assert (plan >= 0).all()


class TestOTChunkRewards:
    def test_identical_trajectories_high_reward(self):
        feat = torch.randn(20, 32)
        rewards = compute_ot_chunk_rewards(feat, feat, mask_k=5, epsilon=0.01)
        assert rewards.shape == (20,)
        # Identical trajectories should have high (less negative) rewards
        assert rewards.mean() > -0.5

    def test_different_trajectories(self):
        feat1 = torch.randn(20, 32)
        feat2 = torch.randn(20, 32) + 5.0  # shifted far away
        rewards_same = compute_ot_chunk_rewards(feat1, feat1, mask_k=5)
        rewards_diff = compute_ot_chunk_rewards(feat1, feat2, mask_k=5)
        # Same trajectory alignment should be better than different
        assert rewards_same.mean() > rewards_diff.mean()

    def test_output_shape(self):
        feat1 = torch.randn(15, 16)
        feat2 = torch.randn(20, 16)
        rewards = compute_ot_chunk_rewards(feat1, feat2, mask_k=5)
        assert rewards.shape == (15,)


class TestOTWeightsForGroup:
    def _make_test_data(self, n_steps=20, group_size=4, feat_dim=8):
        B = group_size
        features = torch.randn(n_steps, B, feat_dim)
        dones = torch.zeros(n_steps + 1, B, dtype=torch.bool)
        dones[-1, :] = True  # all trajectories end at the last step
        scores = torch.tensor([[1.0, 0.5, 0.2, -0.3]])  # [1, group_size]
        return features, dones, scores

    def test_output_shape(self):
        features, dones, scores = self._make_test_data()
        weights, _ = compute_ot_weights_for_group(
            features, dones, scores, group_size=4, mask_k=5, temperature=1.0
        )
        assert weights.shape == (20, 4)

    def test_weights_sum_to_n_steps(self):
        features, dones, scores = self._make_test_data(n_steps=20)
        weights, _ = compute_ot_weights_for_group(
            features, dones, scores, group_size=4, mask_k=5, temperature=1.0
        )
        for b in range(4):
            valid = dones[1:, b].float().cumsum(0) <= 1
            w_valid = weights[:, b][valid]
            # softmax weights * n_valid should sum to n_valid
            assert abs(w_valid.sum().item() - valid.sum().item()) < 0.5

    def test_high_temperature_uniform(self):
        features, dones, scores = self._make_test_data(n_steps=20)
        weights, _ = compute_ot_weights_for_group(
            features, dones, scores, group_size=4, mask_k=5, temperature=100.0
        )
        # Very high temperature should make weights nearly uniform
        for b in range(4):
            w = weights[:, b]
            assert w.std() < 0.5, "High temperature should yield near-uniform weights"

    def test_multiple_groups(self):
        n_steps, group_size, feat_dim = 20, 4, 8
        num_groups = 3
        B = group_size * num_groups
        features = torch.randn(n_steps, B, feat_dim)
        dones = torch.zeros(n_steps + 1, B, dtype=torch.bool)
        dones[-1, :] = True
        scores = torch.randn(num_groups, group_size)

        weights, _ = compute_ot_weights_for_group(
            features, dones, scores, group_size=group_size, mask_k=5
        )
        assert weights.shape == (n_steps, B)


class TestGRPOOTAdvantageIntegration:
    """Test the full advantage computation through the registry."""

    def test_grpo_ot_with_features(self):
        from rlinf.algorithms.advantages import compute_grpo_ot_advantages

        n_steps = 20
        group_size = 4
        B = group_size
        feat_dim = 8

        rewards = torch.tensor([[2.0, 1.0, 0.5, -1.0]])  # [1, group_size]
        loss_mask = torch.ones(n_steps, B, dtype=torch.bool)
        features = torch.randn(n_steps, B, feat_dim)
        dones = torch.zeros(n_steps + 1, B, dtype=torch.bool)
        dones[-1, :] = True

        advantages, returns = compute_grpo_ot_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=group_size,
            features=features,
            dones=dones,
            ot_mask_k=5,
            ot_temperature=1.0,
        )

        assert advantages.shape == (n_steps, B)
        assert returns is None

        # Best trajectory (idx 0) should have positive advantages on average
        assert advantages[:, 0].mean() > 0
        # Worst trajectory (idx 3) should have negative advantages on average
        assert advantages[:, 3].mean() < 0

        # Positive advantages remain uniform, including the second success.
        for b in (0, 1):
            assert advantages[:, b].std() < 1e-6
        for b in (2, 3):
            assert advantages[:, b].std() > 1e-6

    def test_grpo_ot_action_level_dimension_mismatch(self):
        """Test that chunk-level features work with action-level dones/loss_mask.

        Simulates the real scenario: features are [n_chunks, B, D] but
        dones are [n_chunks*chunk_size+1, B] and loss_mask is [n_chunks*chunk_size, B].
        """
        from rlinf.algorithms.advantages import compute_grpo_ot_advantages

        n_chunks = 10
        chunk_size = 8
        n_action_steps = n_chunks * chunk_size  # 80
        group_size = 4
        B = group_size
        feat_dim = 16

        rewards = torch.tensor([[2.0, 1.0, 0.5, -1.0]])  # [1, group_size]
        loss_mask = torch.ones(n_action_steps, B, dtype=torch.bool)
        features = torch.randn(n_chunks, B, feat_dim)
        # Chunk-level dones matching features
        dones = torch.zeros(n_chunks + 1, B, dtype=torch.bool)
        dones[-1, :] = True

        advantages, returns = compute_grpo_ot_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=group_size,
            features=features,
            dones=dones,
            ot_mask_k=3,
            ot_temperature=1.0,
        )

        assert advantages.shape == (n_action_steps, B), (
            f"Expected shape ({n_action_steps}, {B}), got {advantages.shape}"
        )
        assert returns is None
        assert advantages[:, 0].mean() > 0
        assert advantages[:, 3].mean() < 0

    def test_grpo_ot_fallback_without_features(self):
        from rlinf.algorithms.advantages import compute_grpo_ot_advantages

        n_steps = 20
        group_size = 4
        B = group_size

        rewards = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
        loss_mask = torch.ones(n_steps, B, dtype=torch.bool)

        advantages, _ = compute_grpo_ot_advantages(
            rewards=rewards,
            loss_mask=loss_mask,
            group_size=group_size,
            features=None,
            dones=None,
        )

        assert advantages.shape == (n_steps, B)
        # Without features, should behave like standard GRPO (uniform per traj)
        for b in range(B):
            valid = advantages[:, b][loss_mask[:, b].bool()]
            if valid.numel() > 1:
                assert valid.std() < 1e-6, (
                    "Without features, advantages should be uniform per trajectory"
                )


class TestVisionFeatureCaching:
    """Test the _process_vision_features caching mechanism."""

    def test_caching_saves_mean_pooled_features(self):
        """Verify that _process_vision_features caches mean-pooled patch features."""
        model = MagicMock()
        B, num_patches, D_vis = 4, 256, 1152
        fake_patch_features = torch.randn(B, num_patches, D_vis)
        model.vision_backbone.return_value = fake_patch_features
        model.projector.return_value = torch.randn(B, num_patches, 2048)

        from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import (
            OpenVLAOFTForRLActionPrediction,
        )

        model._save_vision_features = True
        OpenVLAOFTForRLActionPrediction._process_vision_features(
            model, pixel_values=torch.randn(B, 3, 224, 224)
        )

        assert hasattr(model, "_cached_vision_features")
        cached = model._cached_vision_features
        assert cached.shape == (B, D_vis)
        expected = fake_patch_features.mean(dim=1).detach()
        assert torch.allclose(cached, expected)

    def test_caching_disabled_by_default(self):
        """Verify that caching does not occur when _save_vision_features is False."""
        model = MagicMock()
        B, num_patches, D_vis = 4, 256, 1152
        model.vision_backbone.return_value = torch.randn(B, num_patches, D_vis)
        model.projector.return_value = torch.randn(B, num_patches, 2048)

        from rlinf.models.embodiment.openvla_oft.rlinf.openvla_oft_action_model import (
            OpenVLAOFTForRLActionPrediction,
        )

        model._save_vision_features = False
        if hasattr(model, "_cached_vision_features"):
            del model._cached_vision_features

        OpenVLAOFTForRLActionPrediction._process_vision_features(
            model, pixel_values=torch.randn(B, 3, 224, 224)
        )

        assert not hasattr(model, "_cached_vision_features") or isinstance(
            model._cached_vision_features, MagicMock
        )


class TestPreprocessFeaturesForOT:
    """Test _preprocess_features_for_ot from registry."""

    def test_3d_passthrough(self):
        from rlinf.algorithms.registry import _preprocess_features_for_ot

        features = torch.randn(20, 8, 64)
        result = _preprocess_features_for_ot(features, {"reward_type": "action_level"})
        assert result.shape == (20, 8, 64)

    def test_4d_action_level(self):
        from rlinf.algorithms.registry import _preprocess_features_for_ot

        features = torch.randn(5, 4, 4, 64)
        result = _preprocess_features_for_ot(features, {"reward_type": "action_level"})
        assert result.shape == (20, 4, 64)

    def test_4d_chunk_level(self):
        from rlinf.algorithms.registry import _preprocess_features_for_ot

        features = torch.randn(5, 4, 4, 64)
        result = _preprocess_features_for_ot(features, {"reward_type": "chunk_level"})
        assert result.shape == (5, 4, 64)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
