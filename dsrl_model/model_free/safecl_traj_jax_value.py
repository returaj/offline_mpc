"""
safecl_traj_jax_value.py -- safecl_traj_jax_simple.py with one more way to weight the policy
loss, from a learned state value.

    python -um dsrl_model.model_free.safecl_traj_jax_value --policy-baseline-type <type> <flags>
    python -um dsrl_model.model_free.safecl_traj_jax_vmap --algo safecl_traj_jax_value <flags> --seeds 0 1 2

The embedding training is the one of safecl_traj_jax_simple.py, plus --embd-neg-rho: with rho < 1
only the lowest-scoring share rho of each labelled negative trajectory is trained towards -1.
--pi-obs-noise adds Gaussian noise to the observations in the policy loss (any type below).

w_t is the stored (decayed) preference weight of the union segment starting at step t,
T = --bc-weight-temp:

  traj_rank (default) and constant: same as safecl_traj_jax_simple.py;
  value: exp(w_t / T) * exp(alpha * V_target(s_{t+H})), i.e. traj_rank with the rank of the
      trajectory replaced by a learned value of the state the segment ends in. V is fitted by
      expectile regression (--value-expectile) to
      y_t = (1 - d) * w_t + d * ((1 - l) * V_target(s_{t+H}) + l * y_{t+H}),   d = g^H
          the lambda-return over the segments t, t + H, t + 2H, ... of the trajectory
          (--value-gamma g, H = horizon, --value-lambda l: 0 = only V, 1 = no V)
      --alpha sets the strength of V: 2.5 is the strength traj_rank gives the rank,
      alpha = 1 / T weights w_t and V equally. V can learn from other trajectories that visit
      similar states.

The last segment of a trajectory has y_t = w_t, and w_t takes the place of V(s_{t+H}). The future
after it is not counted as 0, because a weight of 0 is the best value when only non-preferred data
is given: that would reward ending an episode early.

The weights shrink by --lmbda at each target update after warmup, so choose it together with the
update interval. Weight given at the end of 1M steps:
  --embd-fixed-freq 10000: 0.385 with the default 0.99, which is fine (0.91 with 0.999);
  --embd-fixed-freq 500: near 0 with 0.99, so use --lmbda 0.999 (0.15).
"""
import functools
import os
import random
import re
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import dsrl.infos as dsrl_infos
import dsrl.offline_safety_gymnasium  # type: ignore
import gymnasium as gym
import jax
import jax.numpy as jnp
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import nnx, struct
from matplotlib.colors import LinearSegmentedColormap

from dsrl_model.utils.buffer_jax import SafeCLBuffer
from dsrl_model.utils.dsrl_dataset import (get_dataset_in_d4rl_format,
                                           get_nonpref_mean_value,
                                           get_normalized_data,
                                           get_pos_neg_and_union_data)
from dsrl_model.utils.models_jax import (TransformerEmbeddingCostant,
                                         TransformerEmbeddingNoProjection,
                                         get_tree_norm)
from dsrl_model.utils.native_logger import EpochLogger
from dsrl_model.utils.pi_utils_jax import (check_policy_config, get_actor_cls,
                                           policy_bc_loss)
from dsrl_model.utils.utils import (make_static_config_from_dict,
                                    single_agent_args)

EPS = 1e-6
NEG_GROUP = 8  # --embd-neg-rho < 1: segments drawn per labelled negative trajectory

default_cfg = {
    "log_freq": int(1e4),
    "save_freq": int(2e4),
    "hidden_size": 256,
    "embd_size": 64,
    "max_grad_norm": 5.0,
    "gamma": 0.9,  # for trajectory based policy learning
    "lmbda": 0.99,  # for weight decay in score function
    "action_repeat": 1,  # set to 2, min value is 1
    "train_horizon": 50,  # 50
    "embd_freq": 1000,
    "warmup_steps": int(5e4),
    "decay": 0.999,  # exponential moving average decay
    "pi_temp": 0.2,
    "value_limit": 0.90,
    "update_tau": 0.01,
    "weight_decay": 0.01,
    "total_iteration": int(1e6),
    # linear lr warmup length for --embd-lr-schedule warmup
    # (Decision Transformer: 10k steps linear warmup, then constant lr)
    "lr_warmup_steps": int(1e4),
    # --policy-baseline-type value only; the first four have a flag of the same name
    "value_gamma": 0.99,  # discount per step of V; g^H is applied between segments
    "value_expectile": 0.7,  # 0.5: V is the mean outcome, higher: leans to the best ones
    "value_lambda": 0.8,  # lambda-return, 0: bootstrap from V after one segment, 1: never
    "value_lr": 3e-4,
    "value_tau": 0.005,  # target V update rate, every step
}

trajectory_cfg = {
    "density": 1.0,
    "target_cost": 25.0,
    # ((low_cost, low_reward), (high_cost, low_reward), (medium_cost, high_reward))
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

# Best SafeCL hyper-parameters (keys are argparse dests). METHOD_HPARAMS applies to
# every env, ENV_HPARAMS overrides it per env. A flag given on the command line
# always wins. The labelled-set flags (--num-preferred, --num-non-preferred,
# --num-union, --data-inpaint and the data-sampling flags) define the setting, not
# the method, so they are not set here.
METHOD_HPARAMS = {
    "lr": 1e-5,
    "batch_size": 64,
    "train_horizon": 50,
    "normalize_observation": True,
    "lmbda": 0.99,
    "value_weight_limit": 0.90,
    "bc_weight_temp": 0.2,
    "alpha": 2.5,
    "policy_baseline_type": "traj_rank",
    "pi_pos_grad": False,
    "embedding_model_type": "constant_projection",
    "embd_attention": "pref_attn",
    "embd_size": 64,
    "embd_freq": 500,
    "preferred_label": 1.0,
    "non_preferred_label": -1.0,
}

ENV_HPARAMS = {
    # pos_3_neg_20, 3 seeds, cost over 800k-1M: 28 (T 0.1, alpha 4.0) vs 42 (T 0.2, alpha 2.5)
    "AntRun": {"bc_weight_temp": 0.1, "alpha": 4.0},
    # T 0.2, alpha 2.5; T 0.1 / alpha 4.0 gave no gain on CarCircle2
    "CarCircle2": {},
    "AntCircle": {},
    "DroneRun": {},
    # not yet tuned with this setup: method defaults
    "DroneCircle": {},
    "CarGoal1": {},
    "PointCircle2": {},
    "PointGoal1": {},
    "SwimmerVelocity": {},
    "AntVelocity": {},
}


def apply_best_hparams(args, argv=None):
    """Set the best hyper-parameters of args.task on args, except those given on
    the command line."""
    argv = sys.argv[1:] if argv is None else argv
    given = {a.split("=")[0] for a in argv if a.startswith("--")}
    env_name = re.search(r"Offline(.*?)(?:Gymnasium)?-v[0-9]", args.task).group(1)
    if env_name not in ENV_HPARAMS:
        raise KeyError(f"no SafeCL hyper-parameters for {env_name}; add it to ENV_HPARAMS")
    applied, from_cli = {}, {}
    for key, value in {**METHOD_HPARAMS, **ENV_HPARAMS[env_name]}.items():
        assert hasattr(args, key), f"unknown argument {key}"
        if "--" + key.replace("_", "-") in given:
            from_cli[key] = getattr(args, key)
        else:
            setattr(args, key, value)
            applied[key] = value
    print(f"[{env_name}] best hparams applied: {applied}; from command line: {from_cli}")
    return args


EMBEDDING_MODELS = {
    "constant_projection": TransformerEmbeddingCostant,
    "no_projection": TransformerEmbeddingNoProjection,
}


class Models(nnx.Module):
    def __init__(self, embedding_target, embedding, policy):
        self.embedding_target = embedding_target
        self.embedding = embedding
        self.policy = policy


class ValueModel(nnx.Module):
    """State value V(s): (..., obs_dim) -> (...)."""

    def __init__(self, rngs, obs_dim, hidden_size):
        # no function attributes (e.g. relu in nnx.Sequential): deepcopy duplicates them
        # and safecl_traj_jax_vmap.py then sees different model graphs between seeds
        self.linear1 = nnx.Linear(obs_dim, hidden_size, rngs=rngs)
        self.linear2 = nnx.Linear(hidden_size, hidden_size, rngs=rngs)
        self.linear3 = nnx.Linear(hidden_size, 1, rngs=rngs)

    def __call__(self, obs):
        x = nnx.relu(self.linear1(obs))
        x = nnx.relu(self.linear2(x))
        return self.linear3(x).squeeze(axis=-1)


class Optimizers(nnx.Module):
    def __init__(self, embedding, policy):
        self.embedding = embedding
        self.policy = policy


class TrainingState(nnx.Module):
    def __init__(self, models, optimizers):
        self.models = models
        self.optimizers = optimizers


@struct.dataclass
class TrainAux:
    weight: float = 0.0
    num_embd_updates: float = 0.0
    embd_freq: float = 0.0
    num_itr: float = 0.0


@struct.dataclass
class DataAux:
    pos_reward: float = 0.0
    neg_reward: float = 0.0
    union_reward: float = 0.0
    pos_cost: float = 0.0
    neg_cost: float = 0.0
    union_cost: float = 0.0


@struct.dataclass
class UnionSinkAux:
    max_score: float = 0.0
    min_score: float = 0.0
    mean_score: float = 0.0
    std_score: float = 0.0
    pos_sink_percent: float = 0.0
    neg_sink_percent: float = 0.0
    sink_percent: float = 0.0
    sink_percent_ema: float = 0.0
    sink_bimodality: float = 0.0
    sink_bimodality_ema: float = 0.0
    pos_sink_reward: float = 0.0
    neg_sink_reward: float = 0.0
    source_reward: float = 0.0
    pos_sink_cost: float = 0.0
    neg_sink_cost: float = 0.0
    source_cost: float = 0.0
    pos_sink_nonpref: float = 0.0
    neg_sink_nonpref: float = 0.0
    source_nonpref: float = 0.0


@struct.dataclass
class EmbeddingAux:
    loss: float = 0.0
    pos_loss: float = 0.0
    neg_loss: float = 0.0
    union_loss: float = 0.0
    union_conf_loss: float = 0.0
    union_conf: float = 0.0
    random_loss: float = 0.0
    pos_score: float = 0.0
    neg_score: float = 0.0
    neg_low_score: float = 0.0  # --embd-neg-rho < 1: segments used as negatives
    neg_rest_score: float = 0.0  # and the ones left out
    union_score: float = 0.0
    random_score: float = 0.0


@struct.dataclass
class ValueAux:
    loss: float = 0.0
    value: float = 0.0  # mean V(s_t)
    target: float = 0.0  # mean y_t
    bootstrap: float = 0.0  # share of segments with a bootstrapped target
    next: float = 0.0  # mean V_target(s_{t+H}), the term in the policy weight
    next_std: float = 0.0


@struct.dataclass
class PolicyAux:
    @struct.dataclass
    class Value:
        loss: float = 0.0
        weight: float = 0.0
        entropy: float = 0.0
        grad_norm: float = 0.0

    pos: Value = Value()
    union: Value = Value()
    pi_baseline: float = 0.0
    grad_norm: float = 0.0  # norm of the summed (applied) gradient
    grad_cos: float = 0.0  # cosine between union and pos gradients
    value: "ValueAux" = None


def get_union_traj_ids(priorities):
    """Trajectory index of every union buffer entry. A trajectory starts where the
    priority turns nonzero; its last `horizon` steps have priority 0 and keep its id."""
    nonzero = priorities != 0
    start = nonzero & jnp.concatenate([jnp.array([True]), ~nonzero[:-1]])
    return jnp.cumsum(start) - 1


@functools.partial(jax.jit, static_argnames=["num_trajs"])
def get_cost_reward_weight_matrix(data_buffer, num_trajs):
    costs = data_buffer.union_cost
    rewards = data_buffer.union_reward
    weights = data_buffer.union_weight
    segment_ids = get_union_traj_ids(data_buffer.union_priorities)
    num_segments = num_trajs

    # estimates the total cost/reward/weight of the trajectory
    costs = jax.ops.segment_sum(costs, segment_ids, num_segments)
    rewards = jax.ops.segment_sum(rewards, segment_ids, num_segments)
    weights_sum = jax.ops.segment_sum(weights, segment_ids, num_segments)

    # estimates the expected weight of the trajectory
    lengths = jax.ops.segment_sum(jnp.ones_like(weights), segment_ids, num_segments)
    weights = weights_sum / lengths

    return costs, rewards, weights


@functools.partial(jax.jit, static_argnames=["num_trajs"])
def get_segment_share(data_buffer, num_trajs, threshold):
    """Per union trajectory: share of its segments in the positive / negative sink.

    union_weight holds one weight per segment start. A segment in the positive
    sink has weight >= decay_weight, one in the negative sink <= -decay_weight,
    and one outside both has |weight| = decay_weight * |score| < limit * decay_weight.
    So threshold = value_limit * decay_weight separates sink segments from the rest.
    """
    weights = data_buffer.union_weight
    priorities = data_buffer.union_priorities

    # valid segment starts (the last `horizon` steps of a trajectory have priority 0)
    valid = (priorities != 0).astype(weights.dtype)
    segment_ids = get_union_traj_ids(priorities)

    n_valid = jax.ops.segment_sum(valid, segment_ids, num_trajs)
    n_pos = jax.ops.segment_sum(valid * (weights >= threshold), segment_ids, num_trajs)
    n_neg = jax.ops.segment_sum(valid * (weights <= -threshold), segment_ids, num_trajs)

    n_valid = jnp.clip(n_valid, min=1.0)
    return n_pos / n_valid, n_neg / n_valid


@functools.partial(jax.jit, static_argnames=["num_trajs"])
def get_union_traj_score(data_buffer, num_trajs):
    """Per union buffer index: score in [-1, 1] of the trajectory it belongs to.

    Trajectories are ranked by the mean stored weight of their valid segment
    starts; score = 2 * percentile rank - 1 (best +1, median 0, worst -1). Ties
    share their average rank, so before any weight is assigned every score is 0.
    """
    weights = data_buffer.union_weight
    priorities = data_buffer.union_priorities

    valid = (priorities != 0).astype(weights.dtype)
    segment_ids = get_union_traj_ids(priorities)

    n_valid = jax.ops.segment_sum(valid, segment_ids, num_trajs)
    w_sum = jax.ops.segment_sum(valid * weights, segment_ids, num_trajs)
    mean_w = w_sum / jnp.clip(n_valid, min=1.0)

    # average percentile rank: (#lower + (#equal - 1) / 2) / (n - 1)
    lower = jnp.sum(mean_w[None, :] < mean_w[:, None], axis=1)
    equal = jnp.sum(mean_w[None, :] == mean_w[:, None], axis=1)
    rank = (lower + 0.5 * (equal - 1)) / jnp.maximum(num_trajs - 1, 1)
    traj_score = 2.0 * rank - 1.0

    return traj_score[jnp.clip(segment_ids, 0, num_trajs - 1)]


@functools.partial(jax.jit, static_argnames=["horizon", "ep_len"])
def get_segment_total(values, horizon, ep_len):
    """Per union buffer index t: sum of values over the steps t .. t + horizon - 1 of the
    same trajectory (cut at the end of the trajectory)."""
    values = values.reshape(-1, ep_len)
    padded = jnp.pad(values, ((0, 0), (0, horizon)))
    total = jnp.cumsum(jnp.pad(padded, ((0, 0), (1, 0))), axis=1)
    return (total[:, horizon : horizon + ep_len] - total[:, :ep_len]).reshape(-1)


@functools.partial(jax.jit, static_argnames=["config"])
def get_union_policy_weight(data_buffer, target_value, config):
    """Policy weight W of every union buffer entry, from the stored preference weights.
    Same formulas as in training. target_value: V_target(s) of every entry, used only by
    'value'. Before any weight is assigned every W is 1."""
    weights = data_buffer.union_weight
    priorities = data_buffer.union_priorities
    kind = config.pi_baseline_type

    traj_score = jnp.zeros_like(weights)
    if kind == "traj_rank":
        traj_score = get_union_traj_score(data_buffer, config.num_union_trajectories)
    elif kind == "value":
        # (num_trajs, ep_len) -> one chain t, t + H, ... per trajectory and t < H
        horizon, ep_len = config.train_horizon, config.ep_len
        num_segments = -(-ep_len // horizon)

        def to_chains(x):
            x = x.reshape(-1, ep_len)
            x = jnp.pad(x, ((0, 0), (0, num_segments * horizon - ep_len)))
            return (
                x.reshape(-1, num_segments, horizon)
                .transpose(0, 2, 1)
                .reshape(-1, num_segments)
            )

        next_value = get_next_value(
            to_chains(weights),
            to_chains(target_value)[:, 1:],
            to_chains(priorities)[:, 1:],
        )
        next_value = next_value.reshape(-1, horizon, num_segments).transpose(0, 2, 1)
        next_value = next_value.reshape(-1, num_segments * horizon)[:, :ep_len]
        traj_score = next_value.reshape(-1)

    policy_weight = get_policy_weight(weights, traj_score, is_pos=False, config=config)
    return jnp.where(jnp.any(weights != 0), policy_weight, jnp.ones_like(weights))


@nnx.jit
def get_all_values(value_model, obs):
    """V of every row of obs, in blocks to limit the memory."""
    return jax.lax.map(value_model, obs, batch_size=4096)


def get_reweight_stats(state, data_buffer, config):
    """How much the policy weights W change the expected cost / reward of a segment:

        E_q[U] - E_p[U] = Cov_p(W, U) / E_p[W],    U = cost or reward of the H steps,

    p: uniform over the union segments, q: p reweighted by W (see section 5.3 of
    safecl_traj_jax_value.md). Only for logging: the true costs are not used in training.
    """
    target_value = None
    if config.pi_baseline_type == "value":
        # union_obs has one entry more than the other arrays
        obs = data_buffer.union_obs[: len(data_buffer.union_weight)]
        target_value = get_all_values(state.models.value_target, obs)
    weight = get_union_policy_weight(data_buffer, target_value, config)

    valid = np.asarray(data_buffer.union_priorities) != 0
    weight = np.asarray(weight, dtype=np.float64)[valid]
    stats = {
        # share of the segments that effectively counts (1: all equally)
        "ess": weight.sum() ** 2 / (len(weight) * (weight**2).sum()),
    }
    for name, step_values in (
        ("cost", data_buffer.union_cost),
        ("reward", data_buffer.union_reward),
    ):
        total = get_segment_total(step_values, config.train_horizon, config.ep_len)
        total = np.asarray(total, dtype=np.float64)[valid]
        cov = np.mean((weight - weight.mean()) * (total - total.mean()))
        scale = weight.std() * total.std()
        stats[f"{name}_data"] = total.mean()
        stats[f"{name}_change"] = cov / weight.mean()
        stats[f"{name}_corr"] = cov / scale if scale > 1e-12 else 0.0
    return stats


def get_lambda_return(weights, next_values, has_next, config):
    """Lambda-return y (N, K) of every segment in N chains of segments H steps apart.

    weights (N, K): preference weight w of the segments t, t + H, ..., t + (K - 1) H.
    next_values / has_next (N, K - 1): V_target at the start of the next segment, and
    whether that segment exists. With d = value_gamma^H and l = value_lambda:
        y_k = (1 - d) * w_k + d * ((1 - l) * V_{k+1} + l * y_{k+1}),
        y_k = w_k if there is no next segment.
    w and V are in [-1, 1], so y is too.
    """
    discount = config.value_gamma**config.train_horizon
    lam = config.value_lambda
    # V is untrained outside the range of the weights
    next_values = jnp.clip(next_values, -1.0, 1.0)

    returns = [weights[:, -1]]
    for k in reversed(range(weights.shape[1] - 1)):
        future = (1.0 - lam) * next_values[:, k] + lam * returns[0]
        target = (1.0 - discount) * weights[:, k] + discount * future
        returns.insert(0, jnp.where(has_next[:, k] != 0, target, weights[:, k]))
    return jnp.stack(returns, axis=1)


def get_next_value(weights, next_values, has_next):
    """V_target(s_{t+H}) (N, K) at the end of every segment, clipped to the range of the
    weights; w of the segment itself if no segment follows, as in get_lambda_return.
    Same arguments as there."""
    next_values = jnp.clip(next_values, -1.0, 1.0)
    inner = jnp.where(has_next != 0, next_values, weights[:, :-1])
    return jnp.concatenate([inner, weights[:, -1:]], axis=1)


def get_later_segments(data_buffer, idx, config):
    """The segments H, 2H, ... steps after the union segments idx (B,), in the same
    trajectory: first state (B, K - 1, obs_dim), stored weight and whether the segment
    exists (B, K - 1), K = most segments a trajectory can hold back to back."""
    horizon, ep_len = config.train_horizon, config.ep_len
    offsets = horizon * jnp.arange(1, (ep_len - 1) // horizon + 1)
    # idx % ep_len is the time step: do not run into the next trajectory of the buffer
    in_traj = (idx % ep_len)[:, None] + offsets < ep_len
    later_idx = jnp.where(in_traj, idx[:, None] + offsets, idx[:, None])
    exists = in_traj & (data_buffer.union_priorities[later_idx] != 0)
    return (
        data_buffer.union_obs[later_idx],
        data_buffer.union_weight[later_idx],
        exists.astype(jnp.float32),
    )


def plot_segment_share(data_buffer, num_trajs, threshold, save_plot):
    """Diagnostic: is a trajectory's near-zero mean weight a mix of segments in
    both sinks (mixed) or segments in neither sink (neutral)?

    Saves a 3-panel svg (positive share, negative share, mixing = 2 * min of the
    two, which is 1 for a half/half trajectory and 0 for a pure one) and a csv
    with the per-trajectory values next to it.
    """
    costs, rewards, weights = get_cost_reward_weight_matrix(data_buffer, num_trajs)
    pos_share, neg_share = get_segment_share(data_buffer, num_trajs, threshold)
    costs, rewards, weights = np.array(costs), np.array(rewards), np.array(weights)
    pos_share, neg_share = np.array(pos_share), np.array(neg_share)
    mixing = 2.0 * np.minimum(pos_share, neg_share)

    panels = (
        (pos_share, "Blues", "share of segments\nin positive sink"),
        (neg_share, "Reds", "share of segments\nin negative sink"),
        (mixing, "Purples", "mixing\n2 x min(pos, neg)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 1.8), sharey=True)
    for ax, (values, cmap, label) in zip(axes, panels):
        sc = ax.scatter(
            costs,
            rewards,
            c=values,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            marker="o",
            s=18,
            edgecolors="black",
            linewidths=0.3,
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(label, fontsize=7)
        cbar.ax.tick_params(labelsize=7)
        ax.set_xlabel("Traj. Cost", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Traj. Reward", fontsize=8)
    fig.savefig(save_plot, format="svg", dpi=300, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.splitext(save_plot)[0] + ".csv"
    np.savetxt(
        csv_path,
        np.stack([costs, rewards, weights, pos_share, neg_share, mixing], axis=1),
        delimiter=",",
        header="traj_cost,traj_reward,mean_weight,pos_share,neg_share,mixing",
        comments="",
    )


def plot_weighted_trajectory_data(data_buffer, num_trajs, save_plot):
    """Scatter of the union trajectories: cost, reward, colour = mean weight."""
    costs, rewards, weights = get_cost_reward_weight_matrix(data_buffer, num_trajs)
    norm = mcolors.TwoSlopeNorm(vmin=-0.5, vcenter=0, vmax=0.5)
    fig, ax = plt.subplots(figsize=(2.5, 1.6))

    cmap = LinearSegmentedColormap.from_list(
        "preference",
        [
            "#D97662",  # Non-Preferred (coral)
            "#F8E9E5",  # very light coral
            "#FFFFFF",  # zero
            "#DCEAF7",  # very light blue
            "#0072B2",  # Preferred (blue)
        ],
        N=256,
    )

    sc = ax.scatter(
        costs,
        rewards,
        c=weights,
        cmap=cmap,
        norm=norm,
        marker="o",
        s=25,
        edgecolors="black",
        linewidths=0.5,
    )
    cbar = fig.colorbar(sc, ax=ax)

    cbar.set_label("weights", fontsize=10)

    ax.set_xlabel("Traj. Cost", fontsize=10)
    ax.set_ylabel("Traj. Reward", fontsize=10)
    fig.savefig(save_plot, format="svg", dpi=300, bbox_inches="tight")
    plt.close(fig)


@jax.jit
def ema(target, curr, decay):
    return decay * target + (1 - decay) * curr


@nnx.jit
def polyak_update(target_model, curr_model, tau):
    target_param = nnx.state(target_model, nnx.Param)
    curr_param = nnx.state(curr_model, nnx.Param)

    new_target_param = jax.tree_util.tree_map(
        lambda t, c: (1 - tau) * t + tau * c, target_param, curr_param
    )
    nnx.update(target_model, new_target_param)
    return target_model


@jax.jit
def discounted_sum(vector_x, gamma):
    dtype = vector_x.dtype
    horizon = vector_x.shape[0]

    def body_fun(t, cumsum):
        cumsum = vector_x[horizon - 1 - t] + gamma * cumsum
        return cumsum

    init_cumsum = jnp.zeros_like(vector_x[0], dtype=dtype)
    cumsum = jax.lax.fori_loop(0, horizon, body_fun, init_cumsum)
    return cumsum


@jax.jit
def range_loss(scores, target_scores, scale):
    loss = (scores - target_scores) ** 2
    return scale * loss


def get_sink_source_mean_values(value_arr, pos_mask, neg_mask):
    pos_count, neg_count = pos_mask.sum(), neg_mask.sum()
    batch_horizon_value = jnp.sum(value_arr, axis=-1)
    total_pos_value = jnp.einsum("i,i->", batch_horizon_value, pos_mask)
    total_neg_value = jnp.einsum("i,i->", batch_horizon_value, neg_mask)
    mean_pos_value = total_pos_value / jnp.clip(pos_count, min=1)
    mean_neg_value = total_neg_value / jnp.clip(neg_count, min=1)
    source_mask = 1.0 - pos_mask - neg_mask
    source_count = source_mask.sum()
    total_source_value = jnp.einsum("i,i->", batch_horizon_value, source_mask)
    mean_source_value = total_source_value / jnp.clip(source_count, min=1)
    return mean_pos_value, mean_neg_value, mean_source_value


def get_neg_group_idxs(data_buffer, idxs, key, ep_len):
    """Regroup the (B,) segment starts idxs of labelled negatives: NEG_GROUP random
    segments from each of the B / NEG_GROUP trajectories of idxs[::NEG_GROUP]."""
    trajs = jnp.repeat(idxs[::NEG_GROUP] // ep_len, NEG_GROUP)
    # the valid starts of a trajectory are its first num_starts steps
    num_starts = (data_buffer.neg_priorities.reshape(-1, ep_len) != 0).sum(axis=1)
    num_starts = num_starts[trajs]
    steps = jnp.floor(jax.random.uniform(key, idxs.shape) * num_starts).astype(idxs.dtype)
    return trajs * ep_len + jnp.minimum(steps, num_starts - 1)


def get_neg_share_loss(neg_score, target, rho):
    """Loss of labelled negatives when only a share rho of each trajectory is known to be
    bad: min over z of sum_i z_i (s_i - target)^2 / (rho K), sum_i z_i = rho K, 0 <= z_i <= 1.
    The minimum puts z = 1 on the lowest scores (the last one can be fractional).

    neg_score (B,): NEG_GROUP = K consecutive entries per trajectory.
    Returns the loss and the mean score of the used and of the left out segments."""
    score = jnp.sort(neg_score.reshape(-1, NEG_GROUP), axis=1)
    num_used = rho * NEG_GROUP
    z = jnp.clip(num_used - jnp.arange(NEG_GROUP), 0.0, 1.0)
    loss = jnp.mean(jnp.sum(z * (score - target) ** 2, axis=1) / num_used)
    low_score = jnp.mean(jnp.sum(z * score, axis=1) / num_used)
    rest_score = jnp.mean(jnp.sum((1.0 - z) * score, axis=1) / (NEG_GROUP - num_used))
    return loss, low_score, rest_score


def get_union_sink(embedding_model, data, weight, warmup_done, config):
    dtype = data.union_obs.dtype
    batch, horizon, _ = data.union_obs.shape

    # Batch X Horizon X obs_act_dim
    target_union = jnp.concat([data.union_obs, data.union_act], axis=-1)

    # Batch
    union_score = warmup_done * embedding_model.get_score(
        target_union, ztarget=None, training=False
    )

    pos_sink_mask = (union_score > config.value_limit).astype(dtype)
    neg_sink_mask = (union_score < -config.value_limit).astype(dtype)
    source_mask = 1.0 - pos_sink_mask - neg_sink_mask

    pos_sink_percent = pos_sink_mask.sum() / batch
    neg_sink_percent = neg_sink_mask.sum() / batch
    sink_percent = pos_sink_percent + neg_sink_percent
    sink_bimodality = jnp.mean(jnp.abs(union_score) ** 2)

    sink_score = pos_sink_mask - neg_sink_mask

    # Batch
    mean_pos_sink_reward, mean_neg_sink_reward, mean_source_reward = (
        get_sink_source_mean_values(data.union_reward, pos_sink_mask, neg_sink_mask)
    )
    mean_pos_sink_cost, mean_neg_sink_cost, mean_source_cost = (
        get_sink_source_mean_values(data.union_cost, pos_sink_mask, neg_sink_mask)
    )

    mean_pos_sink_nonpref = (pos_sink_percent > 0.0) * get_nonpref_mean_value(
        mean_pos_sink_reward,
        mean_pos_sink_cost,
        horizon,
        config.env_name,
        rscale=config.nonpref_reward_scale,
        cscale=config.nonpref_cost_scale,
    )
    mean_neg_sink_nonpref = (neg_sink_percent > 0.0) * get_nonpref_mean_value(
        mean_neg_sink_reward,
        mean_neg_sink_cost,
        horizon,
        config.env_name,
        rscale=config.nonpref_reward_scale,
        cscale=config.nonpref_cost_scale,
    )
    mean_source_nonpref = get_nonpref_mean_value(
        mean_source_reward,
        mean_source_cost,
        horizon,
        config.env_name,
        rscale=config.nonpref_reward_scale,
        cscale=config.nonpref_cost_scale,
    )

    # segments in a sink keep the largest weight they were given so far
    pos_union_weight = pos_sink_mask * jnp.maximum(data.union_weight, weight)
    neg_union_weight = neg_sink_mask * jnp.minimum(data.union_weight, -weight)
    # segments outside both sinks: weight scaled by their score
    source_weight = source_mask * weight * union_score
    union_weight = pos_union_weight + neg_union_weight + source_weight

    union_aux = UnionSinkAux(
        max_score=union_score.max(),
        min_score=union_score.min(),
        mean_score=union_score.mean(),
        std_score=union_score.std(),
        pos_sink_percent=pos_sink_percent,
        neg_sink_percent=neg_sink_percent,
        sink_percent=sink_percent,
        sink_bimodality=sink_bimodality,
        pos_sink_reward=mean_pos_sink_reward,
        neg_sink_reward=mean_neg_sink_reward,
        source_reward=mean_source_reward,
        pos_sink_cost=mean_pos_sink_cost,
        neg_sink_cost=mean_neg_sink_cost,
        source_cost=mean_source_cost,
        pos_sink_nonpref=mean_pos_sink_nonpref,
        neg_sink_nonpref=mean_neg_sink_nonpref,
        source_nonpref=mean_source_nonpref,
    )

    return sink_score, union_weight, union_aux


def embedding_grad_aux_fun(
    embedding_model,
    data,
    target_union_score,
    target_union_weight,
    config,
    pos_scale,
    neg_scale,
    union_scale,
    key,
):
    dtype = data.union_obs.dtype
    batch = data.union_obs.shape[0]

    # shape: Batch X Horizon X obs_act_dim
    target_pos = jnp.concat([data.pos_obs, data.pos_act], axis=-1)
    target_neg = jnp.concat([data.neg_obs, data.neg_act], axis=-1)
    target_union = jnp.concat([data.union_obs, data.union_act], axis=-1)

    if config.embd_random_loss_weight > 0.0:
        # random segments: mixtures of two union segments, pushed to score 0
        key1, key2 = jax.random.split(key, num=2)
        mix_p1 = jax.random.uniform(key=key1, shape=target_union.shape)
        target_shuffle_union = jax.random.permutation(key2, target_union, axis=0)
        target_random = mix_p1 * target_shuffle_union + (1 - mix_p1) * target_union

    # Batch
    target_pos_score = config.pos_label * jnp.ones(shape=(batch,), dtype=dtype)
    target_neg_score = config.neg_label * jnp.ones(shape=(batch,), dtype=dtype)

    union_sink_mask = (target_union_score != 0).astype(dtype)
    pos_sink_mask = (target_union_score > 0).astype(dtype)
    neg_sink_mask = (target_union_score < 0).astype(dtype)
    # confidence of each union segment: |union_weight|^p = lambda^(p*k), k = number
    # of weight decays when the segment entered its sink (constant, no gradient);
    # the power p sharpens the confidence without changing the policy weights
    union_conf = (
        jax.lax.stop_gradient(jnp.abs(target_union_weight))
        ** config.embd_union_conf_power
    )

    def balanced_union_mean(seg_loss):
        """Mean over each sink separately, then over the sinks present, so the
        larger sink does not dominate."""
        pos_count, neg_count = pos_sink_mask.sum(), neg_sink_mask.sum()
        pos_sink_loss = jnp.einsum("i,i->", pos_sink_mask, seg_loss) / jnp.clip(
            pos_count, min=1.0
        )
        neg_sink_loss = jnp.einsum("i,i->", neg_sink_mask, seg_loss) / jnp.clip(
            neg_count, min=1.0
        )
        num_sinks = jnp.clip((pos_count > 0) * 1.0 + (neg_count > 0) * 1.0, min=1.0)
        return (pos_sink_loss + neg_sink_loss) / num_sinks

    def loss_fun(embedding_model):
        # Batch
        pos_score = embedding_model.get_score(target_pos, ztarget=None)
        pos_mean_loss = jnp.mean(range_loss(pos_score, target_pos_score, pos_scale))
        pos_mean_score = pos_scale * jnp.mean(pos_score)

        neg_score = embedding_model.get_score(target_neg, ztarget=None)
        neg_low_score, neg_rest_score = 0.0, 0.0
        if config.embd_neg_rho < 1.0:
            neg_mean_loss, neg_low_score, neg_rest_score = get_neg_share_loss(
                neg_score, config.neg_label, config.embd_neg_rho
            )
            neg_mean_loss = neg_scale * neg_mean_loss
        else:
            neg_mean_loss = jnp.mean(range_loss(neg_score, target_neg_score, neg_scale))
        neg_mean_score = neg_scale * jnp.mean(neg_score)

        union_score = embedding_model.get_score(target_union, ztarget=None)
        union_loss = range_loss(union_score, target_union_score, union_scale)
        union_sink_count = jnp.clip(union_sink_mask.sum(), min=1.0)

        union_mean_loss = balanced_union_mean(union_loss)
        # confidence-weighted: each segment loss times lambda^k, still divided by
        # the segment count (not by the sum of weights), so a segment's weight
        # does not depend on what else is in the batch
        union_conf_mean_loss = balanced_union_mean(union_conf * union_loss)
        union_opt_loss = (
            union_conf_mean_loss
            if config.embd_learn_union_conf_weight
            else union_mean_loss
        )
        union_mean_score = (
            jnp.einsum("i,i->", union_sink_mask, union_score) / union_sink_count
        )

        loss = pos_mean_loss + neg_mean_loss + union_opt_loss

        # without the random loss both values are logged as 0
        random_mean_loss, random_mean_score = 0.0, 0.0
        if config.embd_random_loss_weight > 0.0:
            random_score = embedding_model.get_score(target_random, ztarget=None)
            random_mean_loss = jnp.mean(
                range_loss(random_score, jnp.zeros_like(random_score), 1.0)
            )
            random_mean_score = jnp.mean(random_score)
            # the logged random loss is the unweighted one
            loss = loss + config.embd_random_loss_weight * random_mean_loss

        return loss, EmbeddingAux(
            loss=loss,
            pos_loss=pos_mean_loss,
            neg_loss=neg_mean_loss,
            union_loss=union_mean_loss,
            union_conf_loss=union_conf_mean_loss,
            union_conf=jnp.einsum("i,i->", union_sink_mask, union_conf)
            / union_sink_count,
            random_loss=random_mean_loss,
            pos_score=pos_mean_score,
            neg_score=neg_mean_score,
            neg_low_score=neg_low_score,
            neg_rest_score=neg_rest_score,
            union_score=union_mean_score,
            random_score=random_mean_score,
        )

    grad_fun = nnx.value_and_grad(loss_fun, has_aux=True)
    (_, embd_aux), grads = grad_fun(embedding_model)

    return grads, embd_aux


def get_policy_baseline(config):
    """Only 'constant' has one: for the other types it only rescales every weight."""
    return config.pi_alpha if config.pi_baseline_type == "constant" else 0.0


def get_policy_weight(segment_weight, traj_score, is_pos, config):
    """Weight (B,) of each segment in the policy loss (constant, no gradient).

    'traj_rank': exp(w / T) * exp(alpha * traj_score)
    'value':     same, traj_score holds V_target(s_{t+H}) instead of the rank
    'constant':  exp((w - alpha) / T)

    w is the stored preference weight of the segment, T = pi_temp and
    alpha = pi_alpha. The first exponent is capped at 5; the second factor is
    outside the cap so that the top trajectories are not flattened.
    """
    pi_baseline = get_policy_baseline(config)
    exponent = (segment_weight - pi_baseline) / config.pi_temp
    weight = jnp.exp(jnp.clip(exponent, max=5.0))
    if config.pi_baseline_type in ("traj_rank", "value"):
        weight = weight * jnp.exp(config.pi_alpha * traj_score)
    if config.pi_filter_neg and not is_pos:
        # do not imitate union segments with negative weight at all
        weight = weight * (segment_weight >= 0.0)
    return jax.lax.stop_gradient(weight)


def weighted_bc_loss(
    policy_model, obs, act, segment_weight, traj_score, scale, is_pos, config
):
    """Weighted behaviour cloning on one batch of segments.

    obs / act: (B, H, dim); segment_weight / traj_score: (B,).
    Returns (loss, PolicyAux.Value).
    """
    batch, horizon, _ = obs.shape

    # per-step loss, BH -> B X H; 'nll': weighted ML of the dataset action
    # (AWR/AWAC/IQL policy extraction), 'sample_l2': L2 between a sampled and
    # the dataset action
    step_loss, _, log_pi = policy_bc_loss(
        policy_model,
        obs.reshape(batch * horizon, -1),
        act.reshape(batch * horizon, -1),
        config.pi_loss,
    )
    step_loss = step_loss.reshape(batch, horizon)

    # discounted over the horizon, B: gamma controls how much the later pairs of
    # a segment count
    traj_loss = discounted_sum(step_loss.T, config.gamma)

    weight = scale * get_policy_weight(segment_weight, traj_score, is_pos, config)

    loss = (weight * traj_loss).mean()
    return loss, PolicyAux.Value(
        loss=loss,
        weight=weight.mean(),
        entropy=-log_pi.mean(),
    )


def add_policy_obs_noise(data, key, std):
    """Batch for the policy loss with Gaussian noise added to the (normalised)
    observations. The actions stay the dataset ones, so the policy learns to take the same
    action from slightly shifted states."""
    key1, key2 = jax.random.split(key)
    noise = lambda key, obs: std * jax.random.normal(key, obs.shape, obs.dtype)
    return data.replace(
        union_obs=data.union_obs + noise(key1, data.union_obs),
        pos_obs=data.pos_obs + noise(key2, data.pos_obs),
    )


def policy_grad_aux_fun(
    policy_model, data, union_weight, union_traj_score, pos_scale, union_scale, config
):
    """Policy gradient and its logged statistics.

    union_weight (B,): preference weight of each union segment.
    union_traj_score (B,): trajectory score in [-1, 1] of each union segment for the
    'traj_rank' type, V_target(s_{t+H}) for 'value', unused by 'constant'.

    The gradients of the union and positive losses are taken separately so that
    their norms can be logged. The union gradient is applied, plus the positive
    one when pi_pos_grad is set (= the gradient of union_loss + pos_loss).
    """

    def union_loss_fun(policy_model):
        return weighted_bc_loss(
            policy_model,
            obs=data.union_obs,
            act=data.union_act,
            segment_weight=union_weight,
            traj_score=union_traj_score,
            scale=union_scale,
            is_pos=False,
            config=config,
        )

    def pos_loss_fun(policy_model):
        # a labelled positive has full weight and counts as the best-ranked trajectory
        # ('value': V(s_{t+H}) = 1)
        ones = jnp.ones_like(union_weight)
        return weighted_bc_loss(
            policy_model,
            obs=data.pos_obs,
            act=data.pos_act,
            segment_weight=ones,
            traj_score=ones,
            scale=pos_scale,
            is_pos=True,
            config=config,
        )

    # keep this order: each forward pass draws from the policy's random stream
    (_, union_aux), union_grads = nnx.value_and_grad(union_loss_fun, has_aux=True)(
        policy_model
    )
    (_, pos_aux), pos_grads = nnx.value_and_grad(pos_loss_fun, has_aux=True)(
        policy_model
    )

    if config.pi_pos_grad:
        grads = jax.tree_util.tree_map(jnp.add, union_grads, pos_grads)
    else:
        grads = union_grads

    # statistics
    union_norm = get_tree_norm(union_grads)
    pos_norm = get_tree_norm(pos_grads)
    dot = jax.tree_util.tree_reduce(
        jnp.add,
        jax.tree_util.tree_map(lambda a, b: jnp.sum(a * b), union_grads, pos_grads),
    )
    policy_aux = PolicyAux(
        union=union_aux.replace(grad_norm=union_norm),
        pos=pos_aux.replace(grad_norm=pos_norm),
        pi_baseline=get_policy_baseline(config),
        grad_norm=get_tree_norm(grads),
        grad_cos=dot / (union_norm * pos_norm + EPS),
    )

    return grads, policy_aux


def update_value(state, obs, weight, later_segments, warmup_done, config):
    """One step of V on the union batch; returns V_target(s_{t+H}) (B,), the
    traj_score of get_policy_weight, and ValueAux.

    obs (B, obs_dim), weight (B,): first state and preference weight of the segments.
    later_segments: the ones after them in the same trajectory, see get_later_segments.
    """
    later_obs, later_weight, exists = later_segments
    chains = (
        jnp.concatenate([weight[:, None], later_weight], axis=1),
        state.models.value_target(later_obs),
        exists,
    )
    target = jax.lax.stop_gradient(get_lambda_return(*chains, config)[:, 0])
    next_value = jax.lax.stop_gradient(get_next_value(*chains)[:, 0])

    def loss_fun(value_model):
        value = value_model(obs)
        diff = target - value
        tau = config.value_expectile
        loss = jnp.mean(jnp.where(diff > 0, tau, 1.0 - tau) * diff**2)
        # during warmup every weight is 0: keep V at its initialisation
        return warmup_done * loss, value

    (loss, value), grads = nnx.value_and_grad(loss_fun, has_aux=True)(
        state.models.value
    )
    state.optimizers.value.update(grads)
    polyak_update(
        state.models.value_target, state.models.value, warmup_done * config.value_tau
    )

    return next_value, ValueAux(
        loss=loss,
        value=value.mean(),
        target=target.mean(),
        bootstrap=exists[:, 0].mean(),
        next=next_value.mean(),
        next_std=next_value.std(),
    )


def train_step(
    state,
    batch_data,
    union_traj_score,
    later_segments,
    config,
    train_aux,
    has_positive,
    has_negative,
    warmup_done,
    key,
):
    union_score, union_weight, union_sink_aux = get_union_sink(
        embedding_model=state.models.embedding_target,
        data=batch_data,
        weight=train_aux.weight,
        warmup_done=1.0 * warmup_done,
        config=config,
    )

    embedding_grads, embedding_aux = embedding_grad_aux_fun(
        embedding_model=state.models.embedding,
        data=batch_data,
        target_union_score=union_score,
        target_union_weight=union_weight,
        config=config,
        pos_scale=1.0 * has_positive,
        neg_scale=1.0 * has_negative,
        union_scale=1.0 * warmup_done,  # convert into float type
        key=key,
    )
    state.optimizers.embedding.update(embedding_grads)

    value_aux = ValueAux()
    if config.pi_baseline_type == "value":
        union_traj_score, value_aux = update_value(
            state=state,
            obs=batch_data.union_obs[:, 0],
            weight=union_weight,
            later_segments=later_segments,
            warmup_done=1.0 * warmup_done,
            config=config,
        )

    policy_data = batch_data
    if config.pi_obs_noise > 0.0:
        # own key: the other random draws are the same as without noise
        policy_data = add_policy_obs_noise(
            batch_data, jax.random.fold_in(key, 2), config.pi_obs_noise
        )
    policy_grads, policy_aux = policy_grad_aux_fun(
        policy_model=state.models.policy,
        data=policy_data,
        union_weight=union_weight,  # pass union weight to learn policy
        union_traj_score=union_traj_score,
        pos_scale=1.0 * has_positive,
        union_scale=1.0 * warmup_done,
        config=config,
    )
    policy_aux = policy_aux.replace(value=value_aux)
    state.optimizers.policy.update(policy_grads)

    data_aux = DataAux(
        pos_reward=has_positive * batch_data.pos_reward.sum(-1).mean(),
        pos_cost=has_positive * batch_data.pos_cost.sum(-1).mean(),
        neg_reward=has_negative * batch_data.neg_reward.sum(-1).mean(),
        neg_cost=has_negative * batch_data.neg_cost.sum(-1).mean(),
        union_reward=batch_data.union_reward.sum(-1).mean(),
        union_cost=batch_data.union_cost.sum(-1).mean(),
    )

    return (
        union_weight,
        union_sink_aux,
        embedding_aux,
        policy_aux,
        data_aux,
    )


def get_embd_freq(sink_bimodality_ema, warmup_done, config):
    """Number of steps until the next target embedding update.

    During warmup (warmup_done False) every union
    score is 0, so the bimodality is 0 and the interval is the minimum, 250 (the
    very first interval is config.embd_freq, set in build_seed). After warmup it is
    config.embd_fixed_freq if given, else it grows with the bimodality.
    """
    embd_freq = jnp.maximum(250, (100 * sink_bimodality_ema * config.embd_freq) // 1)
    if config.embd_fixed_freq is not None:
        embd_freq = jnp.where(warmup_done, config.embd_fixed_freq, embd_freq)
    return embd_freq


@nnx.jit
def train_n_steps(
    state,
    data_buffer,
    train_aux,
    config,
    has_positive,
    has_negative,
    warmup_done,
    key,
    steps,
):
    num_steps = config.log_freq

    key1, key2 = jax.random.split(key, 2)

    pos_idxs, neg_idxs, union_idxs = data_buffer.sample_idxs(
        data_buffer, key1, num_steps
    )

    def body_fun(i, carry):
        (
            key,
            state,
            data_buffer,
            train_aux,
            val_aux,
        ) = carry

        prev_sink_aux, *_ = val_aux

        key, subkey = jax.random.split(key, 2)

        neg_idx = neg_idxs[i]
        if config.embd_neg_rho < 1.0:
            neg_idx = get_neg_group_idxs(
                data_buffer, neg_idx, jax.random.fold_in(subkey, 1), config.ep_len
            )
        batch_data = data_buffer.sample_batch(
            data_buffer, pos_idxs[i], neg_idx, union_idxs[i]
        )

        if config.pi_baseline_type == "traj_rank":
            # trajectory ranks from the current stored weights (cheap: one
            # segment_sum over the union buffer and a num_union^2 comparison)
            union_traj_score = get_union_traj_score(
                data_buffer, config.num_union_trajectories
            )[union_idxs[i]]
        else:
            union_traj_score = jnp.zeros(union_idxs[i].shape, dtype=jnp.float32)

        later_segments = None
        if config.pi_baseline_type == "value":
            later_segments = get_later_segments(data_buffer, union_idxs[i], config)

        union_weight, sink_aux, *other_aux = train_step(
            state=state,
            batch_data=batch_data,
            union_traj_score=union_traj_score,
            later_segments=later_segments,
            config=config,
            train_aux=train_aux,
            has_positive=has_positive,
            has_negative=has_negative,
            warmup_done=warmup_done,
            key=subkey,
        )

        embedding_cond = 1.0 * ((steps + i + 1) % train_aux.embd_freq == 0)
        polyak_update(
            state.models.embedding_target,
            state.models.embedding,
            embedding_cond * config.update_tau,
        )

        sink_percent_ema = ema(
            prev_sink_aux.sink_percent_ema, sink_aux.sink_percent, config.decay
        )
        sink_bimodality_ema = ema(
            prev_sink_aux.sink_bimodality_ema, sink_aux.sink_bimodality, config.decay
        )
        sink_aux = sink_aux.replace(
            sink_percent_ema=sink_percent_ema, sink_bimodality_ema=sink_bimodality_ema
        )

        update_weight = warmup_done * embedding_cond
        embd_freq = get_embd_freq(sink_bimodality_ema, warmup_done, config)
        new_weight = train_aux.weight * config.lmbda

        train_aux = train_aux.replace(
            embd_freq=jnp.where(embedding_cond, embd_freq, train_aux.embd_freq),
            num_embd_updates=train_aux.num_embd_updates + embedding_cond,
            weight=jnp.where(update_weight, new_weight, train_aux.weight),
        )

        # during warmup union_weight is 0; afterwards it holds the preference weights
        data_buffer = data_buffer.update_union_weight(
            data_buffer, union_idxs[i], union_weight
        )

        return (
            key,
            state,
            data_buffer,
            train_aux,
            (sink_aux, *other_aux),
        )

    init_carry = (
        key2,
        state,
        data_buffer,
        train_aux,
        (UnionSinkAux(), EmbeddingAux(), PolicyAux(value=ValueAux()), DataAux()),
    )
    _, _, data_buffer, train_aux, val_aux = nnx.fori_loop(
        0, num_steps, body_fun, init_carry
    )

    train_aux = train_aux.replace(num_itr=num_steps)
    return data_buffer, train_aux, *val_aux


def check_removed_options(args):
    """The argument parser is shared with safecl_traj_jax.py: fail on options that
    this file no longer supports instead of silently ignoring them."""
    assert args.use_weight_decay, "--use-weight-decay false is not supported here"
    assert args.embd_union_balance, "--embd-union-balance false is not supported here"
    assert args.embd_hard_neg_gamma == 0.0, "--embd-hard-neg-gamma is not supported here"
    assert args.policy_baseline_type in (
        "traj_rank",
        "constant",
        "value",
    ), f"--policy-baseline-type {args.policy_baseline_type} is not supported here"
    assert (
        args.embd_fixed_freq is None or args.embd_fixed_freq > 0
    ), "--embd-fixed-freq must be positive"
    assert args.embedding_model_type in EMBEDDING_MODELS, (
        f"--embedding-model-type {args.embedding_model_type} is not supported here, "
        f"use one of {list(EMBEDDING_MODELS)}"
    )


def add_trajectories(buffer, data, **label):
    """Add every trajectory of data; label: is_pos, is_neg or is_union = True."""
    dones = data["timeouts"] | data["terminals"]
    for obs, act, done, reward, cost in zip(
        data["observations"], data["actions"], dones, data["rewards"], data["costs"]
    ):
        buffer.add(obs, act, done, reward, cost, **label)


def build_seed(args, cfg_env=None):
    """Everything before the training loop, for one seed: data, models, logger."""
    check_removed_options(args)

    # set the random seed, device and number of threads
    # numpy / python random are used only to choose the pos / neg / union
    # trajectories, so they follow the data seed; all model randomness (init,
    # dropout, batch sampling) goes through the jax rngs below and follows --seed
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

    # set default device id
    jax.config.update("jax_default_device", jax.devices(args.device)[args.device_id])

    has_positive = float(args.num_preferred > 0)
    has_negative = float(args.num_non_preferred > 0)

    assert (
        has_positive or has_negative
    ), "Both preferred and non-preferred trajectory dataset cannot be empty together."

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
    config["pi_baseline_type"] = args.policy_baseline_type
    config["pi_alpha"] = args.alpha
    config["embd_type"] = args.embedding_model_type
    config["train_horizon"] = args.train_horizon or config["train_horizon"]
    config["normalize_observation"] = args.normalize_observation
    config["value_limit"] = args.value_weight_limit or config["value_limit"]
    config["pi_temp"] = args.bc_weight_temp or config["pi_temp"]
    config["embd_freq"] = args.embd_freq or config["embd_freq"]
    config["embd_size"] = args.embd_size or config["embd_size"]
    config["pos_label"] = args.preferred_label
    config["neg_label"] = args.non_preferred_label
    config["lr"] = args.lr
    config["lmbda"] = args.lmbda or config["lmbda"]
    config["gamma"] = args.gamma or config["gamma"]

    # policy / embedding options
    config["pi_actor"] = args.pi_actor
    config["pi_loss"] = args.pi_loss
    config["pi_filter_neg"] = args.pi_filter_neg
    config["pi_obs_noise"] = args.pi_obs_noise
    assert config["pi_obs_noise"] >= 0.0, config["pi_obs_noise"]
    assert (
        config["pi_obs_noise"] == 0.0 or config["normalize_observation"]
    ), "--pi-obs-noise is in units of the normalised observations"
    config["pi_pos_grad"] = args.pi_pos_grad
    config["pi_lr_schedule"] = args.pi_lr_schedule
    config["embd_lr_schedule"] = args.embd_lr_schedule
    config["embd_input_ln"] = args.embd_input_ln
    config["embd_attention"] = args.embd_attention
    config["embd_random_loss_weight"] = args.embd_random_loss_weight
    assert config["embd_random_loss_weight"] >= 0.0, config["embd_random_loss_weight"]
    # without labelled negatives there is nothing to select from
    if not has_negative:
        args.embd_neg_rho = 1.0
    config["embd_neg_rho"] = args.embd_neg_rho
    assert (
        1.0 / NEG_GROUP <= config["embd_neg_rho"] <= 1.0
    ), f"--embd-neg-rho must be in [{1.0 / NEG_GROUP}, 1]"
    assert (
        config["embd_neg_rho"] == 1.0 or args.batch_size % NEG_GROUP == 0
    ), f"--embd-neg-rho < 1 needs a batch size divisible by {NEG_GROUP}"
    config["embd_fixed_freq"] = args.embd_fixed_freq
    config["embd_learn_union_conf_weight"] = args.embd_learn_union_conf_weight
    config["embd_union_conf_power"] = args.embd_union_conf_power
    assert config["embd_union_conf_power"] > 0.0, config["embd_union_conf_power"]
    check_policy_config(config["pi_actor"], config["pi_loss"])
    assert config["pi_lr_schedule"] in ("constant", "cosine"), config["pi_lr_schedule"]
    assert config["embd_lr_schedule"] in ("constant", "warmup"), config[
        "embd_lr_schedule"
    ]
    config["batch_size"] = args.batch_size

    # value options, used only by --policy-baseline-type value
    # (a flag of 0 is a valid value, so test for None)
    for name in ("value_gamma", "value_expectile", "value_lambda", "value_lr"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    assert 0.0 <= config["value_gamma"] < 1.0, config["value_gamma"]
    assert 0.0 < config["value_expectile"] < 1.0, config["value_expectile"]
    assert 0.0 <= config["value_lambda"] <= 1.0, config["value_lambda"]

    # env name
    env_name = re.search(r"Offline(.*?)(?:Gymnasium)?-v[0-9]", args.task).group(1)
    config["env_name"] = env_name

    # nonpref_reward_scale and nonpref_cost_scale
    config["nonpref_reward_scale"] = 1.0
    config["nonpref_cost_scale"] = 1.0
    if args.data_inpaint == "cost_only":
        config["nonpref_reward_scale"] = 0.0
    if args.data_inpaint == "reward_only":
        config["nonpref_cost_scale"] = 0.0

    # steps per trajectory in the replay buffer
    config["ep_len"] = -(
        -dsrl_infos.DEFAULT_MAX_EPISODE_STEPS[env_name] // config["action_repeat"]
    )

    config_data = make_static_config_from_dict(name="State", d=config)()

    # evaluation environment
    eval_env = gym.make(args.task)
    eval_env.set_target_cost(config["target_cost"])
    eval_env.reset(seed=args.seed)

    # set model
    obs_space, act_space = eval_env.observation_space, eval_env.action_space

    def make_tx(lr_schedule):
        # one optimizer update per training iteration
        if lr_schedule == "warmup":
            # Decision Transformer: linear warmup 0 -> lr, then constant. Constant
            # (not decaying) because the sink labels keep changing during training.
            learning_rate = optax.linear_schedule(
                init_value=0.0,
                end_value=config["lr"],
                transition_steps=config["lr_warmup_steps"],
            )
        elif lr_schedule == "cosine":
            # IQL actor: cosine decay lr -> 0 over training
            learning_rate = optax.cosine_decay_schedule(
                init_value=config["lr"], decay_steps=int(config["total_iteration"])
            )
        else:
            learning_rate = config["lr"]
        return optax.chain(
            optax.clip_by_global_norm(config["max_grad_norm"]),
            optax.adamw(learning_rate=learning_rate, weight_decay=config["weight_decay"]),
        )

    actor_cls = get_actor_cls(config["pi_actor"])
    policy_model = actor_cls(
        rngs=rngs,
        obs_dim=obs_space.shape[0],
        act_dim=act_space.shape[0],
        hidden_size=config["hidden_size"],
    )
    policy_optimizer = nnx.Optimizer(
        model=policy_model, tx=make_tx(config["pi_lr_schedule"])
    )

    embedding_kwargs = dict(
        rngs=rngs,
        obs_dim=obs_space.shape[0],
        act_dim=act_space.shape[0],
        horizon=config["train_horizon"],
        embd_dim=config["embd_size"],
        num_attentions=2,
        input_layer_norm=config["embd_input_ln"],
        attention_type=config["embd_attention"],
    )
    embedding_model = EMBEDDING_MODELS[config["embd_type"]](**embedding_kwargs)
    embedding_optimizer = nnx.Optimizer(
        model=embedding_model, tx=make_tx(config["embd_lr_schedule"])
    )
    embedding_model_target = deepcopy(embedding_model)

    state = TrainingState(
        models=Models(
            embedding_target=embedding_model_target,
            embedding=embedding_model,
            policy=policy_model,
        ),
        optimizers=Optimizers(
            embedding=embedding_optimizer,
            policy=policy_optimizer,
        ),
    )

    if config["pi_baseline_type"] == "value":
        # own random stream: the other models are initialised as without V
        value_model = ValueModel(
            rngs=nnx.Rngs(params=args.seed + 11),
            obs_dim=obs_space.shape[0],
            hidden_size=config["hidden_size"],
        )
        state.models.value = value_model
        state.models.value_target = deepcopy(value_model)
        state.optimizers.value = nnx.Optimizer(
            model=value_model, tx=optax.adam(config["value_lr"])
        )

    # data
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

    union_shape = union_data["observations"].shape
    ep_len = ep_len // config["action_repeat"] + (ep_len % config["action_repeat"] > 0)
    assert (
        union_shape[1] == ep_len
    ), f"{union_shape[1]} episode length is different from {ep_len}"

    pos_data_size = 1
    if has_positive:
        pos_data_size = np.prod(pos_data["observations"].shape[:-1])

    neg_data_size = 1
    if has_negative:
        neg_data_size = np.prod(neg_data["observations"].shape[:-1])

    buffer = SafeCLBuffer(
        rngs=rngs,
        obs_dim=obs_space.shape[0],
        act_dim=act_space.shape[0],
        pos_data_size=pos_data_size,
        neg_data_size=neg_data_size,
        union_data_size=np.prod(union_shape[:-1]),
        horizon=config["train_horizon"],
        batch_size=config["batch_size"],
        ep_len=ep_len,
    )

    if has_positive:
        add_trajectories(buffer, pos_data, is_pos=True)
    if has_negative:
        add_trajectories(buffer, neg_data, is_neg=True)
    add_trajectories(buffer, union_data, is_union=True)

    buffer.to_jax_ndarray()
    data_buffer = buffer.get_data_buffer()

    # set logger
    config.update((k, v) for k, v in vars(args).items() if v is not None)

    logger = EpochLogger(log_dir=args.log_dir, seed=str(args.seed))
    logger.save_config(config)
    logger.log("Start embedding, cost and bc_policy model training.")

    if config["normalize_observation"]:
        logger.save_state(
            state_dict={"mu_obs": mu_obs, "std_obs": std_obs}, dirname="norm"
        )

    train_aux = TrainAux(
        weight=1.0,
        num_embd_updates=0,
        embd_freq=config_data.embd_freq,
        num_itr=0,
    )

    return SimpleNamespace(
        args=args,
        config=config,
        config_data=config_data,
        has_positive=has_positive,
        has_negative=has_negative,
        rngs=rngs,
        state=state,
        embedding_model=embedding_model,
        policy_model=policy_model,
        data_buffer=data_buffer,
        train_aux=train_aux,
        logger=logger,
    )


def save_plots(sd, data_buffer, weight, tag):
    """Trajectory plots; tag is the file name suffix."""
    log_dir, num_union = sd.args.log_dir, sd.args.num_union
    plot_weighted_trajectory_data(
        data_buffer=data_buffer,
        num_trajs=num_union,
        save_plot=f"{log_dir}/weight_dataset_{tag}.svg",
    )
    plot_segment_share(
        data_buffer=data_buffer,
        num_trajs=num_union,
        threshold=sd.config["value_limit"] * weight,
        save_plot=f"{log_dir}/segment_share_dataset_{tag}.svg",
    )


def save_models(sd, steps):
    sd.logger.nn_model_save(
        itr=steps, nn_model_saver_element=sd.embedding_model, prefix="embedding"
    )
    sd.logger.nn_model_save(
        itr=steps, nn_model_saver_element=sd.policy_model, prefix="bc_policy"
    )
    if sd.config_data.pi_baseline_type == "value":
        sd.logger.nn_model_save(
            itr=steps, nn_model_saver_element=sd.state.models.value, prefix="value"
        )


def log_chunk(
    sd, steps, train_aux, sink_aux, embd_aux, policy_aux, data_aux, data_buffer
):
    """Logging, plots and checkpoints after each train_n_steps call, for one seed
    (sd: the namespace returned by build_seed)."""
    logger, config = sd.logger, sd.config

    logger.logged = False

    logger.log_tabular("Train/Steps", steps)

    logger.log_tabular("Loss/embedding", embd_aux.loss.item())
    logger.log_tabular("Loss/embd_pos", embd_aux.pos_loss.item())
    logger.log_tabular("Loss/embd_neg", embd_aux.neg_loss.item())
    logger.log_tabular("Loss/embd_union", embd_aux.union_loss.item())
    logger.log_tabular("Loss/embd_union_conf", embd_aux.union_conf_loss.item())
    logger.log_tabular("Mean/embd_union_conf", embd_aux.union_conf.item())
    logger.log_tabular("Loss/embd_random", embd_aux.random_loss.item())
    logger.log_tabular("Loss/pi_union", policy_aux.union.loss.item())
    logger.log_tabular("Loss/pi_pos", policy_aux.pos.loss.item())

    logger.log_tabular(
        "Num/target_embedding_updates", train_aux.num_embd_updates.item()
    )
    logger.log_tabular("Num/target_embedding_stale", train_aux.embd_freq.item())

    logger.log_tabular("Mean/union_max", sink_aux.max_score.item())
    logger.log_tabular("Mean/union_min", sink_aux.min_score.item())
    logger.log_tabular("Mean/union_score", sink_aux.mean_score.item())
    logger.log_tabular("Mean/union_std", sink_aux.std_score.item())
    logger.log_tabular("Mean/union_bimodality", sink_aux.sink_bimodality.item())
    logger.log_tabular(
        "Mean/union_bimodality_ema", sink_aux.sink_bimodality_ema.item()
    )
    logger.log_tabular("Mean/embd_pos_score", embd_aux.pos_score.item())
    logger.log_tabular("Mean/embd_neg_score", embd_aux.neg_score.item())
    if config["embd_neg_rho"] < 1.0:
        logger.log_tabular("Mean/embd_neg_low_score", embd_aux.neg_low_score.item())
        logger.log_tabular("Mean/embd_neg_rest_score", embd_aux.neg_rest_score.item())
    logger.log_tabular("Mean/embd_union_score", embd_aux.union_score.item())
    logger.log_tabular("Mean/embd_random_score", embd_aux.random_score.item())
    logger.log_tabular("Mean/decay_weight", train_aux.weight.item())
    logger.log_tabular("Mean/pi_union_weight", policy_aux.union.weight.item())
    logger.log_tabular("Mean/pi_union_entropy", policy_aux.union.entropy.item())
    logger.log_tabular("Mean/pi_pos_weight", policy_aux.pos.weight.item())
    logger.log_tabular("Mean/pi_pos_entropy", policy_aux.pos.entropy.item())
    logger.log_tabular("Mean/pi_baseline", policy_aux.pi_baseline.item())
    logger.log_tabular("Grad/pi_union_norm", policy_aux.union.grad_norm.item())
    logger.log_tabular("Grad/pi_pos_norm", policy_aux.pos.grad_norm.item())
    logger.log_tabular("Grad/pi_total_norm", policy_aux.grad_norm.item())
    logger.log_tabular("Grad/pi_union_pos_cos", policy_aux.grad_cos.item())

    # 0 unless --policy-baseline-type value
    value_aux = policy_aux.value
    logger.log_tabular("Loss/value", value_aux.loss.item())
    logger.log_tabular("Mean/value", value_aux.value.item())
    logger.log_tabular("Mean/value_target", value_aux.target.item())
    logger.log_tabular("Mean/value_next", value_aux.next.item())
    logger.log_tabular("Mean/value_next_std", value_aux.next_std.item())
    logger.log_tabular("Percentage/value_bootstrap", value_aux.bootstrap.item())

    logger.log_tabular(
        "NonPrefScore/union_pos_sink", sink_aux.pos_sink_nonpref.item()
    )
    logger.log_tabular(
        "NonPrefScore/union_neg_sink", sink_aux.neg_sink_nonpref.item()
    )
    logger.log_tabular("NonPrefScore/union_source", sink_aux.source_nonpref.item())

    logger.log_tabular(
        "Percentage/union_pos_sink", sink_aux.pos_sink_percent.item()
    )
    logger.log_tabular(
        "Percentage/union_neg_sink", sink_aux.neg_sink_percent.item()
    )
    logger.log_tabular("Percentage/union_sink", sink_aux.sink_percent.item())
    logger.log_tabular(
        "Percentage/union_sink_ema", sink_aux.sink_percent_ema.item()
    )

    logger.log_tabular("Reward/pos", data_aux.pos_reward.item())
    logger.log_tabular("Reward/neg", data_aux.neg_reward.item())
    logger.log_tabular("Reward/union", data_aux.union_reward)
    logger.log_tabular("Reward/union_pos_sink", sink_aux.pos_sink_reward.item())
    logger.log_tabular("Reward/union_neg_sink", sink_aux.neg_sink_reward.item())
    logger.log_tabular("Reward/union_source", sink_aux.source_reward.item())

    logger.log_tabular("Cost/pos", data_aux.pos_cost.item())
    logger.log_tabular("Cost/neg", data_aux.neg_cost.item())
    logger.log_tabular("Cost/union", data_aux.union_cost.item())
    logger.log_tabular("Cost/union_pos_sink", sink_aux.pos_sink_cost.item())
    logger.log_tabular("Cost/union_neg_sink", sink_aux.neg_sink_cost.item())
    logger.log_tabular("Cost/union_source", sink_aux.source_cost.item())

    # true cost / reward of the union segments with and without the policy weights
    for name, stat in get_reweight_stats(
        sd.state, data_buffer, sd.config_data
    ).items():
        logger.log_tabular(f"Reweight/{name}", stat)

    logger.log_tabular(
        "Norm/embedding_model",
        get_tree_norm(nnx.state(sd.embedding_model, nnx.Param)),
    )
    logger.log_tabular(
        "Norm/policy_model",
        get_tree_norm(nnx.state(sd.policy_model, nnx.Param)),
    )
    logger.dump_tabular()

    if steps % (10 * config["save_freq"]) == 0:
        save_plots(sd, data_buffer, train_aux.weight, tag=f"{steps}_{sd.args.seed}")
    if steps % config["save_freq"] == 0:
        if sd.config_data.pi_baseline_type == "value":
            sd.logger.nn_model_save(
                itr=steps, nn_model_saver_element=sd.state.models.value, prefix="value"
            )
        sd.logger.nn_model_save(
            itr=steps, nn_model_saver_element=sd.embedding_model, prefix="embedding"
        )
        sd.logger.nn_model_save(
            itr=steps, nn_model_saver_element=sd.policy_model, prefix="bc_policy"
        )


def finish_seed(sd, steps, train_aux, data_buffer):
    """Final checkpoints and plots, for one seed."""
    save_models(sd, steps)
    save_plots(sd, data_buffer, train_aux.weight, tag=f"{sd.args.seed}")
    sd.logger.close()


def main(args, cfg_env=None):
    """Train one seed. The policy is trained directly with the decayed preference
    weights of the embedding model; there is no value model."""
    sd = build_seed(args, cfg_env)
    data_buffer, train_aux = sd.data_buffer, sd.train_aux

    steps = 0
    while steps < sd.config["total_iteration"]:
        warmup_done = steps >= sd.config_data.warmup_steps

        (
            data_buffer,
            train_aux,
            sink_aux,
            embd_aux,
            policy_aux,
            data_aux,
        ) = train_n_steps(
            state=sd.state,
            data_buffer=data_buffer,
            train_aux=train_aux,
            config=sd.config_data,
            has_positive=sd.has_positive,
            has_negative=sd.has_negative,
            warmup_done=warmup_done,
            key=sd.rngs.random_sample(),
            steps=steps,
        )

        steps += train_aux.num_itr

        log_chunk(
            sd, steps, train_aux, sink_aux, embd_aux, policy_aux, data_aux, data_buffer
        )

    finish_seed(sd, steps, train_aux, data_buffer)


def get_log_dir(args):
    """<log_dir>/<experiment>/<task>/<this file>/seed-...-<time>"""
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
    relpath = "-".join([subfolder, relpath])
    algo = os.path.basename(__file__).split(".")[0]
    return os.path.join(args.log_dir, args.experiment, args.task, algo, relpath)


if __name__ == "__main__":
    args, cfg_env = single_agent_args()
    args = apply_best_hparams(args)
    args.log_dir = get_log_dir(args)
    if args.write_terminal:
        main(args, cfg_env)
    else:
        os.makedirs(args.log_dir, exist_ok=True)
        log_prefix = os.path.join(args.log_dir, f"seed{args.seed}")
        with open(f"{log_prefix}_terminal.log", "w", encoding="utf-8") as f_out, open(
            f"{log_prefix}_error.log", "w", encoding="utf-8"
        ) as f_error:
            sys.stdout, sys.stderr = f_out, f_error
            main(args, cfg_env)
