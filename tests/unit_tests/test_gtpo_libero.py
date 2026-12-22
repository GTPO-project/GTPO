"""Check the paired LIBERO presets and the action-level GTPO training path."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.algorithms.registry import calculate_adv_and_returns

CONFIG_DIR = Path(__file__).resolve().parents[2] / "examples/embodiment/config"


@pytest.mark.parametrize("suite", ["spatial", "object", "goal", "long"])
@pytest.mark.parametrize("init", ["all", "1traj"])
def test_matched_libero_presets(suite: str, init: str) -> None:
    """Compare all shared fields and check paper defaults for each pair."""
    task = "libero_10" if suite == "long" else f"libero_{suite}"
    norm = "libero_130_no_noops_trajall" if init == "all" else f"{task}_no_noops"
    with initialize_config_dir(version_base="1.1", config_dir=str(CONFIG_DIR)):
        configs = []
        for method, advantage in (("gtpo", "grpo_ot"), ("grpo", "grpo")):
            cfg = compose(
                config_name=f"gtpo_libero/{init}/{suite}",
                overrides=[
                    f"gtpo_method={method}",
                    "actor.model.model_path=/test/model",
                ],
            )
            assert (
                cfg.actor.model.model_path
                == cfg.rollout.model.model_path
                == "/test/model"
            )
            assert cfg.actor.model.unnorm_key == norm
            assert cfg.env.train.task_suite_name == cfg.env.eval.task_suite_name == task
            assert cfg.env.train.group_size == cfg.algorithm.group_size == 8
            assert cfg.env.train.max_episode_steps == (400 if suite == "long" else 320)
            assert cfg.algorithm.adv_type == advantage
            assert advantage in cfg.runner.logger.log_path
            resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
            resolved["runner"].pop("logger")
            resolved["env"]["train"]["video_cfg"].pop("video_base_dir")
            resolved["env"]["eval"]["video_cfg"].pop("video_base_dir")
            algorithm = resolved["algorithm"]
            algorithm.pop("adv_type")
            ot = {k: algorithm.pop(k) for k in list(algorithm) if k.startswith("ot_")}
            if method == "grpo":
                assert not ot
            else:
                assert ot == {
                    "ot_teacher_strategy": "nearest",
                    "ot_distance_fn": "cosine",
                    "ot_epsilon": 0.01,
                    "ot_niter": 100,
                    "ot_mask_k": 30,
                    "ot_temperature_schedule": "exponential",
                    "ot_temperature_init": 0.05,
                    "ot_temperature_final": 1.0,
                    "ot_temperature_schedule_steps": 200,
                }
            configs.append(resolved)
        assert configs[0] == configs[1]


def test_gtpo_registry_action_credit() -> None:
    """Check nearest-teacher selection, temporal credit and action expansion."""
    rewards = torch.zeros(5, 8, 8)
    rewards[-1, :2, -1] = 5
    dones = torch.zeros(6, 8, 8, dtype=torch.bool)
    dones[-1, :, -1] = True
    features = torch.zeros(5, 8, 2)
    features[:, 0, 0] = 1
    features[:, 1:, 1] = 1
    features[2, 2] = torch.tensor([1.0, 0.0])
    args = {
        "task_type": "embodied",
        "reward_type": "action_level",
        "rewards": rewards,
        "dones": dones,
        "loss_mask": torch.ones_like(rewards, dtype=torch.bool),
        "group_size": 8,
    }
    baseline = calculate_adv_and_returns(adv_type="grpo", **args)["advantages"]
    result = calculate_adv_and_returns(
        adv_type="grpo_ot",
        features=features,
        ot_teacher_strategy="nearest",
        ot_temperature=0.05,
        ot_mask_k=30,
        ot_debug=True,
        normalize_advantages=False,
        **args,
    )
    assert result["ot_debug_info"]["ot_pairs"]["pairs"][0]["teacher_idx_in_group"] == 1
    advantages = result["advantages"]
    torch.testing.assert_close(advantages[:, :2], baseline[:, :2])
    torch.testing.assert_close(advantages[-1], baseline[-1])
    assert advantages[1, 2, 0] < baseline[1, 2, 0]
    torch.testing.assert_close(advantages, advantages[:, :, :1].expand_as(advantages))
