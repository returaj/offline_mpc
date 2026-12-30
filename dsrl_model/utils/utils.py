import argparse
from distutils.util import strtobool

import gymnasium


class ActionRepeater(gymnasium.Wrapper, gymnasium.utils.RecordConstructorArgs):
    def __init__(self, env: gymnasium.Env, num_repeats: int, discount: int = 1.0):
        gymnasium.utils.RecordConstructorArgs.__init__(self)
        gymnasium.Wrapper.__init__(self, env)
        self._num_repeats = num_repeats
        self._discount = discount

    def step(self, action):
        # Check the equivalent code from TD-MPC
        reward, cost = 0.0, 0.0
        discount = 1.0
        for i in range(self._num_repeats):
            obs, r, term, trun, infos = self.env.step(action)
            reward += discount * (r or 0.0)
            cost += discount * (infos["cost"] or 0.0)
            discount *= self._discount
            if term or trun:
                break
        infos["cost"] = cost
        return obs, reward, term, trun, infos

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)


def get_params_norm(params, grads=False):
    total_norm = 0.0
    for p in params:
        if grads:
            total_norm += p.grad.detach().data.norm(2).item()
        else:
            total_norm += p.data.norm(2).item()
    return total_norm


def make_static_config_from_dict(name: str, d: dict):
    from flax import struct

    annotations = {}
    defaults = {}

    for k, v in d.items():
        annotations[k] = type(v)
        defaults[k] = struct.field(
            default=v,
            pytree_node=False,  # made it fixed / immutable ?
        )

    cls = type(
        name,
        (),
        {
            "__annotations__": annotations,
            **defaults,
        },
    )

    return struct.dataclass(cls)


def single_agent_args():
    custom_parameters = [
        {"name": "--seed", "type": int, "default": 0, "help": "Random seed"},
        {
            "name": "--data-seed",
            "type": int,
            "default": None,
            "help": "Seed for choosing the preferred / non-preferred / union "
            "trajectories (numpy and python random). Default: same as --seed. "
            "Model init, dropout and batch sampling always follow --seed, so "
            "--seed 2 --data-seed 1 trains seed 2's model on seed 1's labelled set.",
        },
        {
            "name": "--use-eval",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "Use evaluation environment for testing",
        },
        {
            "name": "--save-video",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "Use evaluation environment for testing",
        },
        {
            "name": "--task",
            "type": str,
            "default": "OfflinePointGoal1Gymnasium-v0",
            "help": "The task to run",
        },
        {
            "name": "--experiment",
            "type": str,
            "default": "equal",
            "help": "Experiment name",
        },
        {
            "name": "--log-dir",
            "type": str,
            "default": "dsrl_model/runs",
            "help": "directory to save agent logs",
        },
        {
            "name": "--device",
            "type": str,
            "default": "cpu",
            "help": "The device to run the model on",
        },
        {
            "name": "--device-id",
            "type": int,
            "default": 0,
            "help": "The device id to run the model on",
        },
        {
            "name": "--write-terminal",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "Toggles terminal logging",
        },
        {
            "name": "--num-epochs",
            "type": int,
            "default": 1000,
            "help": "Total timesteps of the experiments",
        },
        {
            "name": "--batch-size",
            "type": int,
            "default": 128,
            "help": "The number of steps to run in each environment per policy rollout",
        },
        {
            "name": "--bag-size",
            "type": int,
            "default": 512,
            "help": "The number of elements per bag",
        },
        {
            "name": "--warmup-bc",
            "type": int,
            "default": None,
            "help": "Number of epochs that we want to skip before we start training bc model",
        },
        {
            "name": "--train-horizon",
            "type": int,
            "default": None,
            "help": "The horizon length used for training the models",
        },
        {
            "name": "--lr",
            "type": float,
            "default": 1e-5,  # 1e-3 performs better
            "help": "Default common learning rate for the models",
        },
        {
            "name": "--lmbda",
            "type": float,
            "default": None,  # 1e-3 performs better
            "help": "hyperparameter lambda value",
        },
        {
            "name": "--gamma",
            "type": float,
            "default": None,  # None: the default of the algorithm, 0.9
            "help": "discount over the steps of a segment in the policy BC loss "
            "(default 0.9; 1e-3 does not perform well)",
        },
        {
            "name": "--cost-weight-temp",
            "type": float,
            "default": None,
            "help": "Use default value for cost_weight_temp",
        },
        {
            "name": "--value-weight-temp",
            "type": float,
            "default": None,
            "help": "Use default value for value_weight_temp",
        },
        {
            "name": "--value-weight-limit",
            "type": float,
            "default": None,
            "help": "Use default value for value_weight_limit",
        },
        {
            "name": "--update-priority-buffer",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "To update the priority of the buffer used during sampling",
        },
        {
            "name": "--normalize-observation",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "To normalize the state observation.",
        },
        {
            "name": "--cost-model-path",
            "type": str,
            "default": None,
            "help": "set the path of cost model if it already exists.",
        },
        {
            "name": "--bc-weight-binary",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "To use binary weight for learning bc policy",
        },
        {
            "name": "--use-validation",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "To use validation set to select best cost model for bc training",
        },
        {
            "name": "--act-train-use-logprob",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "To use log_prob from training weighted BC algorithm",
        },
        {
            "name": "--policy-type",
            "type": str,
            "default": "gaussian_mixture",  # vae
            "help": "Type of policy to use for training safe BC algorithm",
        },
        {
            "name": "--dwbc-nu",
            "type": float,
            "default": 0.5,
            "help": "nu value used for dwbc algorithm",
        },
        {
            "name": "--cost-loss-type",
            "type": str,
            "default": "loss_1_bce",  # loss_1, loss_2
            "help": "safemil loss function type",
        },
        {
            "name": "--use-cost-attention",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "use attention based cost model and pred trajectory cost",
        },
        {
            "name": "--use-cost-contrastive",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "use contrastive based cost model",
        },
        {
            "name": "--use-contrastive-loss",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "use contrastive based cost learning same as SupContrast paper",
        },
        {
            "name": "--pretrain-cost-contrastive",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "pretrain the cost contrative first then train the linear cost model",
        },
        {
            "name": "--use-td3-style-bc",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "use td3 style policy learning, i.e. add bc plus value term",
        },
        {
            "name": "--num-neg-extra-traj",
            "type": int,
            "default": 10,
            "help": "number of extra negative trajectories used in cost contrastive learning",
        },
        {
            "name": "--use-expected-cost-pref",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "use td3 style policy learning, i.e. add bc plus value term",
        },
        {
            "name": "--bootstrap-lambda",
            "type": float,
            "default": 0.3,
            "help": "bootstrap lambda value for cost preference learning",
        },
        {
            "name": "--bc-weight-temp",
            "type": float,
            "default": 0.5,
            "help": "weighted temperature hyper-parameter for BC",
        },
        {
            "name": "--use-osil-weight",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "use osil-style value weight in policy learning",
        },
        {
            "name": "--num-preferred",
            "type": int,
            "default": 0,
            "help": "number of preferred trajectories D_P",
        },
        {
            "name": "--num-non-preferred",
            "type": int,
            "default": 50,
            "help": "number of non-preferred trajectories D_N",
        },
        {
            "name": "--num-union",
            "type": int,
            "default": -1,
            "help": "number of union trajectories D_U",
        },
        {
            "name": "--non-pref-noise",
            "type": float,
            "default": 0.0,
            "help": "fraction of noisy label in the non-preferred dataset",
        },
        {
            "name": "--pref-noise",
            "type": float,
            "default": 0.0,
            "help": "fraction of noisy label in the preferred dataset",
        },
        {
            "name": "--use-bc-trajectory",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "use trajectory weighted bc policy",
        },
        {
            "name": "--use-vonmisesfisher-mode",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "use von Mises Fisher hypershere samples for multimode representation",
        },
        {
            "name": "--data-inpaint",
            "type": str,
            "default": None,
            "help": "set data inpaint tuple from full, reward_only, cost_only",
        },
        {
            "name": "--data-sampling",
            "type": str,
            "default": "stratified",
            "choices": ["legacy", "stratified"],
            "help": "How data-inpaint=full picks the preferred / non-preferred / union "
            "trajectories. legacy: original rule (used by all existing baselines). "
            "stratified: high-cost negatives spread across reward, exactly the requested "
            "number of negatives, a separate random stream per set seeded by the data seed "
            "(so the same positive / negatives are picked whatever the other set sizes), "
            "and the union drawn from a fixed per-seed order.",
        },
        {
            "name": "--low-reward-neg-frac",
            "type": float,
            "default": 0.2,
            "help": "data-sampling=stratified only: share of the non-preferred trajectories "
            "drawn from the low-reward pool; the rest come from the high-cost pool "
            "(e.g. 0.2 with 10 negatives = 2 low-reward + 8 high-cost).",
        },
        {
            "name": "--pos-sampling",
            "type": str,
            "default": "stratified",
            "choices": ["top", "stratified"],
            "help": "data-sampling=stratified only: how the preferred trajectories are "
            "picked. top: the best-reward ones among the lowest 5%% cost / top 5%% "
            "reward (original). stratified: one draw per reward bin from the top "
            "--pos-reward-threshold by reward among the lowest --pos-cost-threshold by cost, "
            "for more varied positives.",
        },
        {
            "name": "--pos-cost-threshold",
            "type": float,
            "default": 0.05,
            "help": "pos-sampling=stratified: preferred pool = lowest this fraction "
            "of trajectories by cost (default 0.05)",
        },
        {
            "name": "--pos-reward-threshold",
            "type": float,
            "default": 0.20,
            "help": "pos-sampling=stratified: preferred pool = top this fraction by "
            "reward within the low-cost set (default 0.20)",
        },
        {
            "name": "--bc-safe-cost-quantile",
            "type": float,
            "default": 0.25,
            "help": "run_bc_safe only: keep union trajectories whose cost is at most "
            "this quantile of the union trajectory costs.",
        },
        {
            "name": "--bc-safe-reward-quantile",
            "type": float,
            "default": 0.25,
            "help": "run_bc_safe only: keep union trajectories whose reward is above "
            "this quantile of the union trajectory rewards (drops idle trajectories). "
            "0 keeps every low-cost trajectory.",
        },
        {
            "name": "--preferred-label",
            "type": float,
            "default": 1.0,
            "help": "preferred label score for training safecl.",
        },
        {
            "name": "--non-preferred-label",
            "type": float,
            "default": 0.0,
            "help": "non-preferred label score for training safecl.",
        },
        {
            "name": "--embd-freq",
            "type": int,
            "default": None,
            "help": "update the target embedding network frequency.",
        },
        {
            "name": "--embd-size",
            "type": int,
            "default": None,
            "help": "embedding size",
        },
        {
            "name": "--policy-baseline-type",
            "type": str,
            "default": "constant",
            "help": "policy baseline type can be 'constant', 'softer_max', 'mean_std', "
            "'traj_rank' (safecl_traj: weight = exp(w / T) * exp(alpha * traj_score), "
            "traj_score in [-1, 1] is the percentile rank of the segment's trajectory "
            "by its mean union weight; --alpha is the trajectory strength), "
            "'value' (safecl_traj_jax_value only: weight = exp(w / T) * "
            "exp(alpha * V(s_{t+H})), see its docstring)",
        },
        {
            "name": "--policy-weight-type",
            "type": str,
            "default": "value_based",
            "help": "policy weight type can be 'value_based', 'score_based'",
        },
        {
            "name": "--embedding-model-type",
            "type": str,
            "default": "model_projection",
            "help": "embedding model type can be 'no_projection', 'constant_projection', 'model_projection'",
        },
        {
            "name": "--alpha",
            "type": float,
            "default": 0.9,
            "help": "hyperparam alpha",
        },
        {
            "name": "--use-weight-decay",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "SafeCL whether to use weight decay or percentage based",
        },
        # ---- safecl_traj_jax options (defaults = original behaviour) ----
        {
            "name": "--pi-actor",
            "type": str,
            "default": "gaussian",
            "help": "policy class (safecl_traj, ppl, ipl, ipl_xql, osil, safemil, ilid, iqlearn, "
            "dualcoil, pnu, pubc): "
            "'tanh_mixture' (SafeDiceTanhMixtureActor) "
            "or 'gaussian' (IQL-style GaussianActor)",
        },
        {
            "name": "--pi-loss",
            "type": str,
            "default": "nll",
            "help": "per-step BC policy loss (safecl_traj, ppl, ipl, ipl_xql, osil, safemil, ilid, "
            "pnu, pubc, dualcoil [default nll there unless passed]): "
            "'sample_l2' (L2 on a sampled "
            "action) or 'nll' (negative log-likelihood of the dataset action)",
        },
        {
            "name": "--pi-filter-neg",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "safecl_traj: zero policy weight for union segments with negative "
            "weight (judged non-preferred)",
        },
        {
            "name": "--pi-pos-grad",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "safecl_traj: add the gradient of the labelled-positive policy loss "
            "to the policy update (False: only the union loss trains the policy; the "
            "positive loss is still computed and logged)",
        },
        {
            "name": "--pi-lr-schedule",
            "type": str,
            "default": "constant",
            "help": "safecl_traj policy lr schedule: 'constant' or 'cosine' (IQL actor: "
            "cosine decay to 0 over training)",
        },
        {
            "name": "--embd-lr-schedule",
            "type": str,
            "default": "constant",
            "help": "safecl_traj embedding lr schedule: 'constant' or 'warmup' "
            "(Decision Transformer: linear warmup then constant)",
        },
        {
            "name": "--embd-input-ln",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "safecl_traj: LayerNorm on embedding input tokens",
        },
        {
            "name": "--embd-attention",
            "type": str,
            "default": "pool",
            "choices": ["pool", "pref_attn", "last"],
            "help": "safecl_traj score pooling: 'pool' (single learned query), "
            "'pref_attn' (Preference Transformer preference attention) or "
            "'last' (last step only)",
        },
        {
            "name": "--embd-union-balance",
            "type": lambda x: bool(strtobool(x)),
            "default": True,
            "help": "safecl_traj: average the union embedding loss separately over the "
            "positive and negative sinks, then mean the two, so the larger sink does "
            "not dominate the self-training (default: one mean over all sinks)",
        },
        {
            "name": "--embd-learn-union-conf-weight",
            "type": lambda x: bool(strtobool(x)),
            "default": False,
            "help": "safecl_traj: weight each union sink segment's embedding loss by its "
            "confidence |union_weight| = lmbda^k (k = weight decays when it entered the "
            "sink), still divided by the segment count, so late low-confidence "
            "identifications count less. Needs --use-weight-decay true",
        },
        {
            "name": "--embd-union-conf-power",
            "type": float,
            "default": 1.0,
            "help": "safecl_traj: power p on the union confidence used by "
            "--embd-learn-union-conf-weight, c = |union_weight|^p = lmbda^(p*k); "
            "p > 1 discounts late identifications more without changing lmbda, "
            "so the policy weights are unchanged (default 1.0)",
        },
        {
            "name": "--embd-hard-neg-gamma",
            "type": float,
            "default": 0.0,
            "help": "safecl_traj: weight each non-preferred segment's embedding loss by "
            "((1 + score) / 2) ** gamma, normalised to mean 1 over the batch, so "
            "segments that look preferred get more gradient; 0 disables it",
        },
        # ---- safecl_traj_jax_2 options ----
        {
            "name": "--embd-neg-rho",
            "type": float,
            "default": 1.0,
            "help": "safecl_traj_jax_value: share rho of the segments of a labelled "
            "non-preferred trajectory that is assumed to be non-preferred. The loss "
            "uses only the lowest-scoring share rho of 8 segments per trajectory; "
            "1 (default) uses every segment",
        },
        {
            "name": "--embd-random-loss-weight",
            "type": float,
            "default": 1.0,
            "help": "safecl_traj_jax_2: weight of the random-score loss, which trains the "
            "embedding to score random mixtures of union segments as 0 (default 1.0); "
            "0 removes this loss (its logged values are then 0). "
            "The logged Loss/embd_random is unweighted",
        },
        {
            "name": "--embd-fixed-freq",
            "type": int,
            "default": None,
            "help": "safecl_traj_jax_2: after warmup, update the target embedding (and "
            "decay the preference weight by lmbda) every N steps. Default: the interval "
            "is set by the bimodality of the union scores. The warmup interval is "
            "the same in both cases",
        },
        # ---- safecl_traj_jax_value options ----
        {
            "name": "--value-gamma",
            "type": float,
            "default": None,
            "help": "safecl_traj_jax_value: per-step discount g of the value; the value "
            "H steps later is multiplied by g^H (0: no bootstrapping)",
        },
        {
            "name": "--value-expectile",
            "type": float,
            "default": None,
            "help": "safecl_traj_jax_value: expectile of the value regression; > 0.5 "
            "leans towards the better continuations seen from a state",
        },
        {
            "name": "--value-lambda",
            "type": float,
            "default": None,
            "help": "safecl_traj_jax_value: lambda of the lambda-return used as value target; 0: "
            "bootstrap from the value after one segment, 1: only the segments of the same "
            "trajectory. Not --lmbda, which is the decay of the preference weights",
        },
        {
            "name": "--value-lr",
            "type": float,
            "default": None,
            "help": "safecl_traj_jax_value: learning rate of the value model",
        },
        {
            "name": "--pi-obs-noise",
            "type": float,
            "default": 0.0,
            "help": "safecl_traj_jax_value: standard deviation of the Gaussian noise added "
            "to the normalised observations in the policy loss only (default 0: none). "
            "The embedding, the weights and V see the original observations",
        },
    ]
    # Create argument parser
    parser = argparse.ArgumentParser(description="RL Policy")
    for param in custom_parameters:
        param_name = param.pop("name")
        parser.add_argument(param_name, **param)

    # Parse arguments

    args = parser.parse_args()
    cfg_env = {}
    return args, cfg_env
