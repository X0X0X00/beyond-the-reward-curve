# Copyright 2026 the authors of "Beyond the Reward Curve"
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Entry point for the Tail / Sorted schedulers: recipe.dapo.main_dapo with RayDAPOTrainer swapped for
SchedRayDAPOTrainer inside the TaskRunner actor (main_dapo imports the trainer class at run time).

  python -m recipe.dapo.sched.main_sched <same overrides as main_dapo> +scheduler.mode=tail|sorted ...
(see sched/trainer.py for the full set; scripts/run_0.6b.sh adds them for <size>-<algo>-<tail|sorted>-* runs)
"""

import hydra
import ray

from recipe.dapo.main_dapo import DAPOTaskRunner
from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.main_ppo import run_ppo
from verl.utils.device import auto_set_device


class SchedTaskRunner(DAPOTaskRunner):
    def run(self, config):
        import recipe.dapo.dapo_ray_trainer as dapo_trainer_module
        from recipe.dapo.sched.trainer import SchedRayDAPOTrainer

        dapo_trainer_module.RayDAPOTrainer = SchedRayDAPOTrainer  # only in this actor process
        return super().run(config)


@hydra.main(config_path="../config", config_name="dapo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(SchedTaskRunner))


if __name__ == "__main__":
    main()
