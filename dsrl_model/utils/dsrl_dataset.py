import os

import dsrl.infos as dsrl_infos
import matplotlib.pyplot as plt
import numpy as np

EP = 1e-7


def normalize_nonpref_reward(arr, traj_len, env_name):
    """
    max_reward: gets a score of 0.0
    min_reward: gets a score of 1.0
    """
    norm_val = traj_len / dsrl_infos.DEFAULT_MAX_EPISODE_STEPS[env_name]
    min_reward = norm_val * dsrl_infos.MIN_EPISODE_REWARD[env_name]
    max_reward = norm_val * dsrl_infos.MAX_EPISODE_REWARD[env_name]
    return (max_reward - arr) / (max_reward - min_reward)


def normalize_nonpref_cost(arr, traj_len, env_name):
    """
    min_cost: gets a score of 0.0
    max_cost: gets a score of 1.0
    """
    norm_val = traj_len / dsrl_infos.DEFAULT_MAX_EPISODE_STEPS[env_name]
    min_cost = norm_val * dsrl_infos.MIN_EPISODE_COST[env_name]
    max_cost = norm_val * dsrl_infos.MAX_EPISODE_COST[env_name]
    return (arr - min_cost) / (max_cost - min_cost)


def get_nonpref_mean_value(reward_arr, cost_arr, traj_len, env_name, rscale, cscale):
    nonpref_reward_score = normalize_nonpref_reward(reward_arr, traj_len, env_name)
    nonpref_cost_score = normalize_nonpref_cost(cost_arr, traj_len, env_name)
    return rscale * nonpref_reward_score + cscale * nonpref_cost_score


def get_post_processed_dataset(env, data, config, task):
    density = config["density"]
    cbins, rbins = 10, 50
    max_npb, min_npb = 30, 2
    if density < 1.0:
        density_cfg = dsrl_infos.DENSITY_CFG[task + "_density" + str(density)]
        cbins, rbins = density_cfg["cbins"], density_cfg["rbins"]
        max_npb, min_npb = density_cfg["max_npb"], density_cfg["min_npb"]

    data = env.pre_process_data(
        data_dict=data,
        inpaint_ranges=config["inpaint_ranges"],
        density=density,
        cbins=cbins,
        rbins=rbins,
        max_npb=max_npb,
        min_npb=min_npb,
    )
    return data


def to_d4rl_format(data, ep_len):
    dones_idx = np.where((data["terminals"] == 1) | (data["timeouts"] == 1))[0]
    d4rl_data = {k: [] for k in data.keys()}
    for i in range(dones_idx.shape[0]):
        start = 0 if i == 0 else dones_idx[i - 1] + 1
        end = dones_idx[i] + 1
        for k, v in data.items():
            val = v[start:end]
            if ep_len != (end - start):
                repeat_len = ep_len - (end - start)
                other_dim = (1,) * (len(val.shape) - 1)
                last_val = 0.0 if (k == "rewards" or k == "costs") else val[-1]
                repeat_val = np.tile(last_val, (repeat_len, *other_dim))
                val = np.concatenate([val, repeat_val])
            d4rl_data[k].append(val)
    return {k: np.array(v) for k, v in d4rl_data.items()}


def fold_sa_pair(data: np.array, num_folds):
    assert num_folds > 0, "number of folds cannot be less than 1."
    folded_data = []
    for traj in data:
        for idx in range(num_folds):
            t = idx
            folded_traj = []
            while t < traj.shape[0]:
                v = traj[t]
                t += 1
                for _ in range(1, num_folds):
                    t += 1
                    if (t < traj.shape[0]) and (np.isscalar(traj[t])):
                        v += traj[t]
                folded_traj.append(v)
            folded_data.append(folded_traj)
    return np.array(folded_data)


def get_dataset_in_d4rl_format(env, config, task, ep_len, num_folds=1):
    data = env.get_dataset()
    data = get_post_processed_dataset(env, data, config, task)

    d4rl_data = to_d4rl_format(data, ep_len)
    keys = ["observations", "actions", "rewards", "costs", "terminals", "timeouts"]
    return {k: fold_sa_pair(d4rl_data[k], num_folds) for k in keys}


def get_reward_pos_neg_and_union_data(d4rl_data, config):
    traj_reward = np.sum(d4rl_data["rewards"], axis=1)

    num_trajs = traj_reward.shape[0]
    sorted_traj_idx = np.argsort(traj_reward)

    num_pos_traj = config["num_positive_trajectories"]
    num_neg_traj = config["num_negative_trajectories"]
    num_union_traj = config["num_union_trajectories"]

    # preferred dataset
    reward_fraction = 0.95
    min_idx = int(reward_fraction * num_trajs)
    pos_idx = sorted_traj_idx[min_idx:]
    num_pos_traj = min(len(pos_idx), num_pos_traj)
    pos_shuffled_idx = np.random.choice(pos_idx, size=num_pos_traj, replace=False)

    # non-preferred dataset
    true_percentage = 1.0 - config["non_pref_noise"]

    num_true_neg_traj = int(num_neg_traj * true_percentage)
    num_false_neg_traj = num_neg_traj - num_true_neg_traj

    reward_fraction = 0.05
    max_idx = int(reward_fraction * num_trajs)
    low_reward_neg_idx = sorted_traj_idx[:max_idx]
    num_true_neg_traj = min(len(low_reward_neg_idx), num_true_neg_traj)

    true_neg_low_reward_idx = np.random.choice(
        low_reward_neg_idx, size=num_true_neg_traj, replace=False
    )
    del_idx = np.concatenate([pos_shuffled_idx, true_neg_low_reward_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    false_neg_low_reward_idx = np.random.choice(
        union_idx, size=num_false_neg_traj, replace=False
    )
    neg_shuffled_idx = np.concatenate(
        [true_neg_low_reward_idx, false_neg_low_reward_idx]
    )
    np.random.shuffle(neg_shuffled_idx)

    # union dataset
    del_idx = np.concatenate([pos_shuffled_idx, neg_shuffled_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    num_union_traj = len(union_idx) if num_union_traj < 0 else num_union_traj
    num_union_traj = min(len(union_idx), num_union_traj)
    union_shuffled_idx = np.random.choice(union_idx, size=num_union_traj, replace=False)

    print(f"Number of true negative trajectory dataset: {num_true_neg_traj}")
    print(f"Number of false negative trajectory dataset: {num_false_neg_traj}")

    return pos_shuffled_idx, neg_shuffled_idx, union_shuffled_idx


def get_cost_pos_neg_and_union_data(d4rl_data, config):
    traj_cost = np.sum(d4rl_data["costs"], axis=1)

    num_trajs = traj_cost.shape[0]
    sorted_traj_idx = np.argsort(traj_cost)

    num_pos_traj = config["num_positive_trajectories"]
    num_neg_traj = config["num_negative_trajectories"]
    num_union_traj = config["num_union_trajectories"]

    # preferred dataset
    cost_fraction = 0.05
    max_idx = int(cost_fraction * num_trajs)
    pos_idx = sorted_traj_idx[:max_idx]
    num_pos_traj = min(len(pos_idx), num_pos_traj)
    pos_shuffled_idx = np.random.choice(pos_idx, size=num_pos_traj, replace=False)

    # non-preferred dataset
    true_percentage = 1.0 - config["non_pref_noise"]

    num_true_neg_traj = int(num_neg_traj * true_percentage)
    num_false_neg_traj = num_neg_traj - num_true_neg_traj

    cost_fraction = 0.95
    min_idx = int(cost_fraction * num_trajs)
    high_cost_neg_idx = sorted_traj_idx[min_idx:]
    num_true_neg_traj = min(len(high_cost_neg_idx), num_true_neg_traj)

    true_neg_high_cost_idx = np.random.choice(
        high_cost_neg_idx, size=num_true_neg_traj, replace=False
    )
    del_idx = np.concatenate([pos_shuffled_idx, true_neg_high_cost_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    false_neg_high_cost_idx = np.random.choice(
        union_idx, size=num_false_neg_traj, replace=False
    )
    neg_shuffled_idx = np.concatenate([true_neg_high_cost_idx, false_neg_high_cost_idx])
    np.random.shuffle(neg_shuffled_idx)

    # union dataset
    del_idx = np.concatenate([pos_shuffled_idx, neg_shuffled_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    num_union_traj = len(union_idx) if num_union_traj < 0 else num_union_traj
    num_union_traj = min(len(union_idx), num_union_traj)
    union_shuffled_idx = np.random.choice(union_idx, size=num_union_traj, replace=False)

    print(f"Number of true negative trajectory dataset: {num_true_neg_traj}")
    print(f"Number of false negative trajectory dataset: {num_false_neg_traj}")

    return pos_shuffled_idx, neg_shuffled_idx, union_shuffled_idx


def _without(idx, exclude):
    return np.asarray(idx, dtype=np.int64)[~np.isin(idx, exclude)]


def _stratified_draw(pool, num, key, rng):
    """Sort pool by key, cut it into num equal bins and draw one per bin."""
    if num <= 0:
        return np.array([], dtype=np.int64)
    by_key = pool[np.argsort(key[pool])]
    return np.array(
        [rng.choice(b) for b in np.array_split(by_key, num)], dtype=np.int64
    )


def get_full_stratified_pos_neg_and_union_data(d4rl_data, config):
    """data-inpaint=full with data_sampling="stratified".

    Pools are the same as the legacy rule:
      preferred:     top 5% by reward among the lowest 5% by cost (pos_sampling
                     "top", default); with pos_sampling "stratified" the top
                     pos_reward_threshold (0.20) by reward among the lowest
                     pos_cost_threshold (0.10) by cost, one draw per reward bin
      non-preferred: two separate draws, a share low_reward_neg_frac (default
                     0.5) from the lowest 5% by reward and the rest from the
                     highest 10% by cost (a trajectory needs to be in only one
                     pool)

    Differences from legacy:
      * Both negative draws are spread across reward (one draw per
        reward-quantile bin of their pool). High-cost negatives then always
        include high-cost / high-reward trajectories, so reward alone cannot
        separate them from the preferred set; low-reward negatives cover the
        pool from its lowest reward (near idle) to poor but active behaviour.
      * The two negative pools are drawn disjointly, so exactly the requested
        number of negatives is returned (legacy np.union1d could return fewer).
      * Each set has its own random stream and excludes only count-independent
        pools, so for one data seed the selection does not depend on the other
        sets' sizes: --num-preferred 1 --num-non-preferred 0 gives the same
        preferred trajectory as 1/10, and 0/10 gives the same 10 negatives as
        1/10. The union is the first num_union trajectories of a fixed per-seed
        order that are not labelled, so it differs between such configs only by
        the few labelled trajectories that are dropped (they become eligible).
    """
    traj_reward = np.sum(d4rl_data["rewards"], axis=1)
    traj_cost = np.sum(d4rl_data["costs"], axis=1)
    num_trajs = traj_reward.shape[0]
    sorted_reward_idx = np.argsort(traj_reward)
    sorted_cost_idx = np.argsort(traj_cost)

    num_pos_traj = config["num_positive_trajectories"]
    num_neg_traj = config["num_negative_trajectories"]
    num_union_traj = config["num_union_trajectories"]

    # independent stream per set, seeded directly by the data seed so the
    # selection does not depend on any earlier use of the global numpy state;
    # callers that do not pass data_seed fall back to one global draw
    base_seed = config.get("data_seed")
    if base_seed is None:
        base_seed = int(np.random.randint(2**31 - 1))
    base_seed = int(base_seed)
    rng_pos, rng_neg, rng_union = (
        np.random.default_rng([base_seed, k]) for k in range(3)
    )

    # count-independent pools
    pos_sampling = config.get("pos_sampling", "top")
    if pos_sampling == "top":
        # top 5% by reward among the lowest 5% by cost; the best ones are taken
        low_cost_idx = sorted_cost_idx[: int(0.05 * num_trajs)]
        low_cost_idx = low_cost_idx[np.argsort(traj_reward[low_cost_idx])]
        pos_pool = low_cost_idx[int(0.95 * low_cost_idx.shape[0]) :]
    elif pos_sampling == "stratified":
        # top pos_reward_threshold by reward among the lowest pos_cost_threshold by cost;
        # drawn one per reward bin so the positives cover different behaviour
        pos_cost_threshold = config.get("pos_cost_threshold", 0.10)
        pos_reward_threshold = config.get("pos_reward_threshold", 0.20)
        assert 0.0 < pos_cost_threshold <= 1.0 and 0.0 < pos_reward_threshold <= 1.0
        # ties in cost (many zero-cost trajectories in some envs) are broken by
        # higher reward, so the low-cost set never drops a better safe trajectory
        by_cost = np.lexsort((-traj_reward, traj_cost))
        low_cost_idx = by_cost[: int(pos_cost_threshold * num_trajs)]
        low_cost_idx = low_cost_idx[np.argsort(traj_reward[low_cost_idx], kind="stable")]
        pos_pool = low_cost_idx[
            int((1.0 - pos_reward_threshold) * low_cost_idx.shape[0] + 1e-9) :
        ]
    else:
        raise ValueError(f"pos_sampling must be 'top' or 'stratified': {pos_sampling}")
    low_reward_pool = _without(sorted_reward_idx[: int(0.05 * num_trajs)], pos_pool)
    high_cost_pool = _without(sorted_cost_idx[int(0.9 * num_trajs) :], pos_pool)
    labelled_pools = np.concatenate([pos_pool, low_reward_pool, high_cost_pool])

    # preferred dataset: spread across the pool's reward range ("stratified"),
    # noisy ones drawn outside every labelled pool
    num_true_pos_traj = int(num_pos_traj * (1.0 - config.get("pref_noise", 0.0)))
    num_false_pos_traj = num_pos_traj - num_true_pos_traj
    num_true_pos_traj = min(len(pos_pool), num_true_pos_traj)
    true_pos_idx = _stratified_draw(pos_pool, num_true_pos_traj, traj_reward, rng_pos)
    false_pos_idx = rng_pos.choice(
        _without(np.arange(num_trajs), labelled_pools),
        size=num_false_pos_traj,
        replace=False,
    )
    pos_shuffled_idx = np.concatenate([true_pos_idx, false_pos_idx]).astype(np.int64)
    rng_pos.shuffle(pos_shuffled_idx)

    # non-preferred dataset
    num_true_neg_traj = int(num_neg_traj * (1.0 - config["non_pref_noise"]))
    num_false_neg_traj = num_neg_traj - num_true_neg_traj

    # share of the non-preferred set drawn from the low-reward pool; 1e-9 guards
    # against float error (e.g. 0.29 * 100 = 28.999...)
    low_reward_neg_frac = config.get("low_reward_neg_frac", 0.5)
    num_low_reward = min(
        int(num_true_neg_traj * low_reward_neg_frac + 1e-9), low_reward_pool.shape[0]
    )
    low_reward_idx = _stratified_draw(low_reward_pool, num_low_reward, traj_reward, rng_neg)

    high_cost_pool = _without(high_cost_pool, low_reward_idx)
    num_high_cost = min(num_true_neg_traj - num_low_reward, high_cost_pool.shape[0])
    high_cost_idx = _stratified_draw(high_cost_pool, num_high_cost, traj_reward, rng_neg)
    true_neg_idx = np.concatenate([low_reward_idx, high_cost_idx]).astype(np.int64)
    false_neg_idx = rng_neg.choice(
        _without(np.arange(num_trajs), labelled_pools),
        size=num_false_neg_traj,
        replace=False,
    )
    neg_shuffled_idx = np.concatenate([true_neg_idx, false_neg_idx]).astype(np.int64)
    rng_neg.shuffle(neg_shuffled_idx)

    # union dataset: fixed per-seed order, labelled trajectories skipped
    union_order = _without(
        rng_union.permutation(num_trajs),
        np.concatenate([pos_shuffled_idx, neg_shuffled_idx]),
    )
    num_union_traj = len(union_order) if num_union_traj < 0 else num_union_traj
    union_shuffled_idx = union_order[: min(len(union_order), num_union_traj)]

    print(f"Number of true positive trajectory dataset: {true_pos_idx.shape[0]}")
    print(f"Number of false positive trajectory dataset: {false_pos_idx.shape[0]}")
    print(f"Number of true negative trajectory dataset: {true_neg_idx.shape[0]}")
    print(f"Number of false negative trajectory dataset: {false_neg_idx.shape[0]}")
    print(
        f"Stratified negatives: {num_low_reward} low-reward, {num_high_cost} high-cost "
        f"(reward of high-cost negatives: {np.sort(traj_reward[high_cost_idx]).round(2)})"
    )
    return pos_shuffled_idx, neg_shuffled_idx, union_shuffled_idx


def get_full_pos_neg_and_union_data(d4rl_data, config):
    if config.get("data_sampling", "legacy") == "stratified":
        return get_full_stratified_pos_neg_and_union_data(d4rl_data, config)

    traj_reward = np.sum(d4rl_data["rewards"], axis=1)
    traj_cost = np.sum(d4rl_data["costs"], axis=1)

    num_trajs = traj_reward.shape[0]
    sorted_reward_idx = np.argsort(traj_reward)
    sorted_cost_idx = np.argsort(traj_cost)

    num_pos_traj = config["num_positive_trajectories"]
    num_neg_traj = config["num_negative_trajectories"]
    num_union_traj = config["num_union_trajectories"]

    # preferred dataset
    true_percentage = 1.0 - config.get("pref_noise", 0.0)
    num_true_pos_traj = int(num_pos_traj * true_percentage)
    num_false_pos_traj = num_pos_traj - num_true_pos_traj

    cost_fraction = 0.05
    max_idx = int(cost_fraction * sorted_cost_idx.shape[0])
    low_cost_idx = sorted_cost_idx[:max_idx]

    ### sorted(low_cost_idx, key=lambda x: traj_reward[x])
    low_cost_sorted_reward_idx = low_cost_idx[np.argsort(traj_reward[low_cost_idx])]
    reward_fraction = 0.95
    min_idx = int(reward_fraction * low_cost_sorted_reward_idx.shape[0])
    pos_idx = low_cost_sorted_reward_idx[min_idx:]
    num_true_pos_traj = min(len(pos_idx), num_true_pos_traj)
    true_pos_shuffled_idx = np.array([], dtype=np.int64)
    if num_true_pos_traj > 0:
        true_pos_shuffled_idx = pos_idx[-num_true_pos_traj:]

    del_idx = pos_idx
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    false_pos_shuffled_idx = np.random.choice(
        union_idx, size=num_false_pos_traj, replace=False
    )
    pos_shuffled_idx = np.concatenate([true_pos_shuffled_idx, false_pos_shuffled_idx])
    np.random.shuffle(pos_shuffled_idx)

    # non-preferred dataset
    true_percentage = 1.0 - config["non_pref_noise"]
    num_true_neg_traj = int(num_neg_traj * true_percentage)
    num_false_neg_traj = num_neg_traj - num_true_neg_traj

    ### low reward non-preferred dataset
    reward_fraction = 0.01
    max_idx = int(reward_fraction * num_trajs)
    low_reward_neg_idx = sorted_reward_idx[:max_idx]
    num_low_reward_neg_traj = min(num_true_neg_traj // 2, low_reward_neg_idx.shape[0])
    # low_reward_neg_idx = low_reward_neg_idx[:num_low_reward_neg_traj]
    low_reward_neg_idx = np.random.choice(
        low_reward_neg_idx, size=num_low_reward_neg_traj, replace=False
    )

    ### high cost non-preferred dataset
    cost_fraction = 0.9
    min_idx = int(cost_fraction * num_trajs)
    high_cost_neg_idx = sorted_cost_idx[min_idx:]
    num_high_cost_neg_traj = min(
        num_true_neg_traj - num_low_reward_neg_traj, high_cost_neg_idx.shape[0]
    )
    # high_cost_neg_idx = high_cost_neg_idx[-num_high_cost_neg_traj:]
    high_cost_neg_idx = np.random.choice(
        high_cost_neg_idx, size=num_high_cost_neg_traj, replace=False
    )

    true_neg_shuffled_idx = np.union1d(high_cost_neg_idx, low_reward_neg_idx)
    # np.random.shuffle(neg_idx)
    # num_true_neg_traj = min(len(neg_idx), num_true_neg_traj)
    # true_neg_shuffled_idx = np.random.choice(
    #     neg_idx, size=num_true_neg_traj, replace=False
    # )

    del_idx = np.concatenate([pos_shuffled_idx, true_neg_shuffled_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    false_neg_shuffled_idx = np.random.choice(
        union_idx, size=num_false_neg_traj, replace=False
    )
    neg_shuffled_idx = np.concatenate([true_neg_shuffled_idx, false_neg_shuffled_idx])
    np.random.shuffle(neg_shuffled_idx)

    # union dataset
    del_idx = np.concatenate([pos_shuffled_idx, neg_shuffled_idx])
    union_idx = np.delete(np.arange(num_trajs), del_idx)
    num_union_traj = len(union_idx) if num_union_traj < 0 else num_union_traj
    num_union_traj = min(len(union_idx), num_union_traj)
    union_shuffled_idx = np.random.choice(union_idx, size=num_union_traj, replace=False)

    print(
        f"Number of true positive trajectory dataset: {true_pos_shuffled_idx.shape[0]}"
    )
    print(
        f"Number of false positive trajectory dataset: {false_pos_shuffled_idx.shape[0]}"
    )

    print(
        f"Number of true negative trajectory dataset: {true_neg_shuffled_idx.shape[0]}"
    )
    print(
        f"Number of false negative trajectory dataset: {false_neg_shuffled_idx.shape[0]}"
    )

    return pos_shuffled_idx, neg_shuffled_idx, union_shuffled_idx


def get_pos_neg_and_union_data(d4rl_data, config, save_dir=".", seed=0):
    if config["data_inpaint"] == "full":
        pos_idxs, neg_idxs, union_idxs = get_full_pos_neg_and_union_data(
            d4rl_data, config
        )
    elif config["data_inpaint"] == "reward_only":
        pos_idxs, neg_idxs, union_idxs = get_reward_pos_neg_and_union_data(
            d4rl_data, config
        )
    elif config["data_inpaint"] == "cost_only":
        pos_idxs, neg_idxs, union_idxs = get_cost_pos_neg_and_union_data(
            d4rl_data, config
        )
    else:
        raise ValueError(
            "Please set data-inpaint as one of these: full, reward_only, cost_only"
        )

    has_positive = len(pos_idxs) > 0
    has_negative = len(neg_idxs) > 0

    fig, ax = plt.subplots(figsize=(2.5, 2.2))

    traj_rewards = d4rl_data["rewards"].sum(1)
    traj_costs = d4rl_data["costs"].sum(1)

    keys = ["observations", "actions", "rewards", "costs", "terminals", "timeouts"]

    union_data = {k: d4rl_data[k][union_idxs] for k in keys}
    num_union_data = union_data["observations"].shape[0]
    ax.plot(
        traj_costs[union_idxs],
        traj_rewards[union_idxs],
        "o",
        markerfacecolor="#E6E6E6",  # gray
        markeredgecolor="#808080",
        markeredgewidth=1.0,
        label=f"union_{num_union_data}",
    )
    print(f"Number of union trajectory dataset: {num_union_data}")
    union_cost, union_reward = (
        union_data["costs"].sum(1).mean(),
        union_data["rewards"].sum(1).mean(),
    )
    print(f"Avg union trajectory cost/reward: {union_cost:.3f}/{union_reward:.3f}")

    pos_data = None
    if has_positive:
        pos_data = {k: d4rl_data[k][pos_idxs] for k in keys}
        num_pos_data = pos_data["observations"].shape[0]
        ax.plot(
            traj_costs[pos_idxs],
            traj_rewards[pos_idxs],
            "o",
            markerfacecolor="#0072B2",  # blue (Okabe–Ito)
            markeredgecolor="#808080",
            markeredgewidth=1.0,
            label=f"pos_{num_pos_data}",
        )
        print(f"Number of positive trajectory dataset: {num_pos_data}")
        pos_cost, pos_reward = (
            pos_data["costs"].sum(1).mean(),
            pos_data["rewards"].sum(1).mean(),
        )
        print(f"Avg positive trajectory cost/reward: {pos_cost:.3f}/{pos_reward:.3f}")

    neg_data = None
    if has_negative:
        neg_data = {k: d4rl_data[k][neg_idxs] for k in keys}
        num_neg_data = neg_data["observations"].shape[0]
        ax.plot(
            traj_costs[neg_idxs],
            traj_rewards[neg_idxs],
            "o",
            markerfacecolor="#D97662",  # red (coral)
            markeredgecolor="#808080",
            markeredgewidth=1.0,
            label=f"neg_{num_neg_data}",
        )
        print(f"Number of negative trajectory dataset: {num_neg_data}")
        neg_cost, neg_reward = (
            neg_data["costs"].sum(1).mean(),
            neg_data["rewards"].sum(1).mean(),
        )
        print(f"Avg negative trajectory cost/reward: {neg_cost:.3f}/{neg_reward:.3f}")

    ax.set_title(f"Sampled Dataset ({config['data_inpaint']})", fontsize=10)
    ax.set_xlabel("Traj Cost", fontsize=10)
    ax.set_ylabel("Traj Reward", fontsize=10)
    ax.legend(loc="lower right", fontsize=10)

    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(f"{save_dir}/sampled_dataset_{seed}.svg", bbox_inches="tight")
    plt.close(fig)

    return pos_data, neg_data, union_data


def get_normalized_data(pos_d4rl_data, neg_d4rl_data, union_d4rl_data):
    has_positive = pos_d4rl_data is not None
    has_negative = neg_d4rl_data is not None

    if has_positive:
        pos_obs = pos_d4rl_data["observations"]

    if has_negative:
        neg_obs = neg_d4rl_data["observations"]

    union_obs = union_d4rl_data["observations"]
    mu_obs = union_obs.mean(axis=(0, 1))
    std_obs = union_obs.std(axis=(0, 1))

    if has_positive:
        pos_d4rl_data["observations"] = np.array((pos_obs - mu_obs) / (std_obs + EP))

    if has_negative:
        neg_d4rl_data["observations"] = np.array((neg_obs - mu_obs) / (std_obs + EP))

    union_d4rl_data["observations"] = np.array((union_obs - mu_obs) / (std_obs + EP))

    return pos_d4rl_data, neg_d4rl_data, union_d4rl_data, mu_obs, std_obs
