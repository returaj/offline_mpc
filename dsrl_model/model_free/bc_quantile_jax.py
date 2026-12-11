"""
BC-Safe baseline on SafeCL's union set.

Behaviour cloning on the "safe & useful" union trajectories only: cost at most the
--bc-safe-cost-quantile of the union costs and reward above the
--bc-safe-reward-quantile of the union rewards (defaults 0.25 / 0.25).

Everything else is set up like safecl_traj_jax.py (with its own copy of the
config, so SafeCL changes do not leak in) so the only difference is which data
are imitated and with what weight:
  - the same union set (same --seed / --data-seed / --data-sampling selection),
  - the same observation normalisation (union statistics),
  - the same policy class, NLL loss, optimiser, gradient clipping and lr,
  - the same segment loss: horizon --train-horizon, discounted sum with --gamma,
    here with weight 1 on every selected segment (use --train-horizon 1 for
    classic per-step BC),
  - the same saved files (bc_policy models, norm state), so the usual
    evaluation script works on the run folder.
"""

import os
import random
import re
import sys
import time

import dsrl.infos as dsrl_infos
import dsrl.offline_safety_gymnasium  # type: ignore
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx, struct

from dsrl_model.utils.buffer_jax import SafeCLBuffer
from dsrl_model.utils.dsrl_dataset import (get_dataset_in_d4rl_format,
                                           get_normalized_data,
                                           get_pos_neg_and_union_data)
from dsrl_model.utils.models_jax import get_tree_norm
from dsrl_model.utils.native_logger import EpochLogger
from dsrl_model.utils.pi_utils_jax import (check_policy_config, get_actor_cls,
                                           policy_bc_loss)
from dsrl_model.utils.utils import (make_static_config_from_dict,
                                    single_agent_args)

EPS = 1e-6

# Own config: values match safecl_traj_jax at the time of writing, but they are
# kept here so changes to SafeCL's defaults do not change BC runs.
default_cfg = {
    "log_freq": int(1e4),
    "save_freq": int(2e4),
    "hidden_size": 256,
    "max_grad_norm": 5.0,
    "gamma": 0.9,  # discount over the segment in the policy loss
    "action_repeat": 1,
    "train_horizon": 50,
    "weight_decay": 0.01,
    "total_iteration": int(1e6),
}

trajectory_cfg = {
    "density": 1.0,
    "target_cost": 25.0,
    "inpaint_ranges": None,
    "num_positive_trajectories": 0,
    "num_negative_trajectories": 50,
    "num_union_trajectories": -1,
}

trajectory_data = {
    "full": None,
    "reward_only": None,
    "cost_only": ((0.0, 1.0, 0.0, 0.5),),
}


def discounted_sum(vector_x, gamma):
    """sum_t gamma^t x[t] over the leading (horizon) axis."""
    horizon = vector_x.shape[0]

    def body_fun(t, cumsum):
        return vector_x[horizon - 1 - t] + gamma * cumsum

    init_cumsum = jnp.zeros_like(vector_x[0], dtype=vector_x.dtype)
    return jax.lax.fori_loop(0, horizon, body_fun, init_cumsum)


@struct.dataclass
class BCAux:
    loss: float = 0.0
    entropy: float = 0.0
    grad_norm: float = 0.0
    reward: float = 0.0
    cost: float = 0.0


def select_safe_useful(traj_cost, traj_reward, cost_quantile, reward_quantile):
    """Boolean mask over trajectories: low cost and not idle."""
    cost_cut = np.quantile(traj_cost, cost_quantile)
    reward_cut = np.quantile(traj_reward, reward_quantile)
    return (traj_cost <= cost_cut) & (traj_reward >= reward_cut), cost_cut, reward_cut


def bc_grad_aux_fun(policy_model, data, config):
    batch, horizon, _ = data.union_obs.shape
    obs = data.union_obs.reshape(batch * horizon, -1)
    act = data.union_act.reshape(batch * horizon, -1)

    def loss_fun(policy_model):
        step_loss, _, log_pi = policy_bc_loss(policy_model, obs, act, config.pi_loss)
        step_loss = step_loss.reshape(batch, horizon)  # B X H
        traj_loss = discounted_sum(step_loss.T, config.gamma)  # B
        loss = traj_loss.mean()
        return loss, -log_pi.mean()

    (loss, entropy), grads = nnx.value_and_grad(loss_fun, has_aux=True)(policy_model)
    return grads, BCAux(
        loss=loss,
        entropy=entropy,
        grad_norm=get_tree_norm(grads),
        reward=data.union_reward.sum(-1).mean(),
        cost=data.union_cost.sum(-1).mean(),
    )


@nnx.jit
def train_n_steps(policy_model, policy_optimizer, data_buffer, config, key):
    num_steps = config.log_freq
    # only the union part of the buffer is used (see main)
    pos_idxs, neg_idxs, union_idxs = data_buffer.sample_idxs(data_buffer, key, num_steps)

    def body_fun(i, carry):
        policy_model, policy_optimizer, _ = carry
        batch_data = data_buffer.sample_batch(
            data_buffer, pos_idxs[i], neg_idxs[i], union_idxs[i]
        )
        grads, aux = bc_grad_aux_fun(policy_model, batch_data, config)
        policy_optimizer.update(grads)
        return policy_model, policy_optimizer, aux

    _, _, aux = nnx.fori_loop(
        0, num_steps, body_fun, (policy_model, policy_optimizer, BCAux())
    )
    return aux


def main(args, cfg_env=None):
    # numpy / python random choose the union set and follow the data seed, as in
    # safecl_traj_jax; model init and batch sampling follow --seed
    data_seed = args.seed if args.data_seed is None else args.data_seed
    random.seed(data_seed)
    np.random.seed(data_seed)
    print(f"seed (model): {args.seed}, data seed (labelled set): {data_seed}")
    rngs = nnx.Rngs(
        default=args.seed,
        params=args.seed + 3,
        dropout=args.seed + 5,
        random_sample=args.seed + 7,
    )

    jax.default_device = jax.devices(args.device)[args.device_id]

    # the pos / neg sets are drawn exactly as in safecl_traj_jax so that the
    # random streams, and hence the union set, are the same; they are not used
    trajectory_cfg["num_positive_trajectories"] = args.num_preferred
    trajectory_cfg["num_negative_trajectories"] = args.num_non_preferred
    trajectory_cfg["num_union_trajectories"] = args.num_union
    trajectory_cfg["non_pref_noise"] = args.non_pref_noise
    trajectory_cfg["pref_noise"] = args.pref_noise
    trajectory_cfg["data_inpaint"] = args.data_inpaint
    trajectory_cfg["data_sampling"] = args.data_sampling
    trajectory_cfg["low_reward_neg_frac"] = args.low_reward_neg_frac
    trajectory_cfg["pos_sampling"] = args.pos_sampling
    trajectory_cfg["pos_cost_threshold"] = args.pos_cost_threshold
    trajectory_cfg["pos_reward_threshold"] = args.pos_reward_threshold
    trajectory_cfg["data_seed"] = data_seed
    trajectory_cfg["inpaint_ranges"] = trajectory_data[args.data_inpaint]

    config = {**default_cfg, **trajectory_cfg}
    config["train_horizon"] = args.train_horizon or config.get("train_horizon")
    config["normalize_observation"] = args.normalize_observation
    config["lr"] = args.lr
    config["gamma"] = args.gamma or config["gamma"]
    config["pi_actor"] = args.pi_actor
    config["pi_loss"] = args.pi_loss
    config["pi_lr_schedule"] = args.pi_lr_schedule
    config["bc_safe_cost_quantile"] = args.bc_safe_cost_quantile
    config["bc_safe_reward_quantile"] = args.bc_safe_reward_quantile
    check_policy_config(config["pi_actor"], config["pi_loss"])
    assert config["pi_lr_schedule"] in ("constant", "cosine"), config["pi_lr_schedule"]
    batch_size = args.batch_size or config.get("batch_size")
    config["batch_size"] = batch_size

    env_name = re.search(r"Offline(.*?)(?:Gymnasium)?-v[0-9]", args.task).group(1)
    config["env_name"] = env_name

    eval_env = gym.make(args.task)
    eval_env.set_target_cost(config["target_cost"])
    eval_env.reset(seed=args.seed)
    obs_space, act_space = eval_env.observation_space, eval_env.action_space

    if config["pi_lr_schedule"] == "cosine":
        learning_rate = optax.cosine_decay_schedule(
            init_value=config["lr"], decay_steps=int(config["total_iteration"])
        )
    else:
        learning_rate = config["lr"]
    tx = optax.chain(
        optax.clip_by_global_norm(config["max_grad_norm"]),
        optax.adamw(learning_rate=learning_rate, weight_decay=config["weight_decay"]),
    )

    policy_model = get_actor_cls(config["pi_actor"])(
        rngs=rngs,
        obs_dim=obs_space.shape[0],
        act_dim=act_space.shape[0],
        hidden_size=config["hidden_size"],
    )
    policy_optimizer = nnx.Optimizer(model=policy_model, tx=tx)

    # data: same union set and normalisation as safecl_traj_jax
    ep_len = dsrl_infos.DEFAULT_MAX_EPISODE_STEPS[env_name]
    data = get_dataset_in_d4rl_format(
        eval_env, trajectory_cfg, args.task, ep_len, config["action_repeat"]
    )
    pos_data, neg_data, union_data = get_pos_neg_and_union_data(
        data, trajectory_cfg, save_dir=args.log_dir, seed=args.seed
    )
    mu_obs, std_obs = 0.0, 1.0
    if config["normalize_observation"]:
        pos_data, neg_data, union_data, mu_obs, std_obs = get_normalized_data(
            pos_data, neg_data, union_data
        )

    union_dones = union_data["timeouts"] | union_data["terminals"]
    traj_cost = union_data["costs"].sum(-1)
    traj_reward = union_data["rewards"].sum(-1)
    keep, cost_cut, reward_cut = select_safe_useful(
        traj_cost,
        traj_reward,
        config["bc_safe_cost_quantile"],
        config["bc_safe_reward_quantile"],
    )
    assert keep.sum() > 0, "no union trajectory passes the BC-Safe filter"
    print(
        f"BC-Safe: {keep.sum()} / {len(keep)} union trajectories kept "
        f"(cost <= {cost_cut:.1f}, reward > {reward_cut:.2f}); "
        f"kept mean cost {traj_cost[keep].mean():.1f} reward {traj_reward[keep].mean():.2f}, "
        f"union mean cost {traj_cost.mean():.1f} reward {traj_reward.mean():.2f}"
    )

    os.makedirs(args.log_dir, exist_ok=True)
    np.savetxt(
        os.path.join(args.log_dir, f"bc_safe_selection_{args.seed}.csv"),
        np.stack([traj_cost, traj_reward, keep.astype(np.float64)], axis=1),
        delimiter=",",
        header="traj_cost,traj_reward,selected",
        comments="",
    )

    sel = {
        "observations": union_data["observations"][keep],
        "actions": union_data["actions"][keep],
        "dones": union_dones[keep],
        "rewards": union_data["rewards"][keep],
        "costs": union_data["costs"][keep],
    }

    ep_len = ep_len // config["action_repeat"] + (ep_len % config["action_repeat"] > 0)
    assert (
        sel["observations"].shape[1] == ep_len
    ), f"{sel['observations'].shape[1]} episode length is different from {ep_len}"

    # SafeCLBuffer samples horizon-long segments that stay inside a trajectory.
    # Its pos / neg parts must be non-empty to sample, so the selected set is
    # stored in all three; only the union batch is used for training.
    sel_size = np.prod(sel["observations"].shape[:-1])
    buffer = SafeCLBuffer(
        rngs=rngs,
        obs_dim=obs_space.shape[0],
        act_dim=act_space.shape[0],
        pos_data_size=sel_size,
        neg_data_size=sel_size,
        union_data_size=sel_size,
        horizon=config["train_horizon"],
        batch_size=batch_size,
        ep_len=ep_len,
    )
    for flag in ("is_pos", "is_neg", "is_union"):
        for obs, act, done, reward, cost in zip(
            sel["observations"], sel["actions"], sel["dones"], sel["rewards"], sel["costs"]
        ):
            buffer.add(obs, act, done, reward, cost, **{flag: True})
    buffer.to_jax_ndarray()
    data_buffer = buffer.get_data_buffer()

    config["bc_safe_num_trajs"] = int(keep.sum())
    config_data = make_static_config_from_dict(name="State", d=config)()

    dict_args = dict(config)
    dict_args.update((k, v) for k, v in vars(args).items() if v is not None)
    logger = EpochLogger(log_dir=args.log_dir, seed=str(args.seed))
    logger.save_config(dict_args)
    logger.log("Start BC-Safe policy training.")

    steps = 0
    while steps < config["total_iteration"]:
        aux = train_n_steps(
            policy_model, policy_optimizer, data_buffer, config_data, rngs.random_sample()
        )
        steps += config["log_freq"]

        logger.logged = False
        logger.log_tabular("Train/Steps", steps)
        logger.log_tabular("Loss/pi", aux.loss.item())
        logger.log_tabular("Mean/pi_entropy", aux.entropy.item())
        logger.log_tabular("Grad/pi_norm", aux.grad_norm.item())
        logger.log_tabular("Reward/batch", aux.reward.item())
        logger.log_tabular("Cost/batch", aux.cost.item())
        logger.log_tabular("Num/selected_trajs", int(keep.sum()))
        logger.log_tabular(
            "Norm/policy_model", get_tree_norm(nnx.state(policy_model, nnx.Param))
        )
        logger.dump_tabular()

        if steps % config["save_freq"] == 0:
            logger.nn_model_save(
                itr=steps, nn_model_saver_element=policy_model, prefix="bc_policy"
            )

    logger.nn_model_save(itr=steps, nn_model_saver_element=policy_model, prefix="bc_policy")
    if config["normalize_observation"]:
        logger.save_state(
            state_dict={"mu_obs": mu_obs, "std_obs": std_obs}, dirname="norm"
        )
    logger.close()


if __name__ == "__main__":
    args, cfg_env = single_agent_args()
    relpath = time.strftime("%Y-%m-%d-%H-%M-%S")
    subfolder = "-".join(["seed", str(args.seed).zfill(3)])
    if args.data_seed is not None:
        subfolder = "-".join([subfolder, "data", str(args.data_seed).zfill(3)])
    if args.data_sampling != "legacy":
        subfolder = "-".join([subfolder, "sampling", args.data_sampling])
    if args.data_sampling == "stratified" and args.low_reward_neg_frac != 0.5:
        subfolder = "-".join([subfolder, "lowrew", str(args.low_reward_neg_frac)])
    if args.data_sampling == "stratified" and args.pos_sampling == "stratified":
        subfolder = "-".join(
            [
                subfolder,
                "posstrat",
                str(args.pos_cost_threshold),
                str(args.pos_reward_threshold),
            ]
        )
    subfolder = "-".join(
        [subfolder, "cq", str(args.bc_safe_cost_quantile), "rq", str(args.bc_safe_reward_quantile)]
    )
    relpath = "-".join([subfolder, relpath])
    algo = os.path.basename(__file__).split(".")[0]
    args.log_dir = os.path.join(args.log_dir, args.experiment, args.task, algo, relpath)
    if not args.write_terminal:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        os.makedirs(args.log_dir, exist_ok=True)
        with open(
            os.path.join(args.log_dir, f"seed{args.seed}_terminal.log"), "w", encoding="utf-8"
        ) as f_out:
            sys.stdout = f_out
            with open(
                os.path.join(args.log_dir, f"seed{args.seed}_error.log"),
                "w",
                encoding="utf-8",
            ) as f_error:
                sys.stderr = f_error
                main(args, cfg_env)
    else:
        main(args, cfg_env)
