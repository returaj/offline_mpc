# Policy baseline types in `safecl_traj_jax_value.py`

`--policy-baseline-type` decides **how strongly the policy imitates each union segment**.
Everything else (embedding training, network, optimiser) is the same for all three types.

| Type | Question it asks about a segment | Extra network |
|---|---|---|
| `constant` | Is this segment good? | no |
| `traj_rank` (default) | Is this segment good, and is its whole trajectory good? | no |
| `value` | Does it go better from here than is usual for this state? | V(s) |

## 1. What all types share

**Segment.** H = 50 consecutive steps starting at step t: (s_t, a_t), ..., (s_{t+49}, a_{t+49}).
The last H steps of an episode start no segment.

**Segment weight w_t.** The embedding gives the segment a score between -1 and 1. It is stored as

$$
w_t = \begin{cases}
+\lambda^{k'} & \text{score} > 0.9 \text{ (positive sink)}\\
-\lambda^{k'} & \text{score} < -0.9 \text{ (negative sink)}\\
\lambda^{k}\cdot \text{score} & \text{otherwise}
\end{cases}
$$

- k is the number of target-embedding refreshes since warmup. λ is `--lmbda`.
- A segment in a sink keeps the largest size it has had on that side, so k' is the k at which it
  entered the sink if it has stayed there.
- What 0 means depends on the labels: worst with only positives (LfP), **best** with only
  negatives (LfN), neutral with both (LfPN).

**Policy loss.** For a batch of B segments, with W_t the policy weight defined in section 2:

$$
L_\pi = \frac{1}{B}\sum_{t} W_t \sum_{j=0}^{H-1} \gamma^{j}\,\ell(s_{t+j}, a_{t+j})
$$

ℓ is the behaviour cloning (BC) loss of one step and γ is `--gamma` (0.9). One number W_t
multiplies all 50 steps of the segment. No gradient flows through W_t.

**The three types differ only in W_t.** T is `--bc-weight-temp` and α is `--alpha`. By default
T = 0.2 and α = 2.5, except on AntRun, where T = 0.1 and α = 4.0.

## 2. The three weights

### `constant`

$$W_t = \exp\big(\min\big((w_t-\alpha)/T,\ 5\big)\big)$$

Uses only the segment itself. α shifts every weight by the same factor, so apart from the cap at 5
it does not change which segments are preferred.

### `traj_rank`

$$W_t = \exp\big(\min(w_t/T,\ 5)\big)\cdot\exp(\alpha\,\rho_{traj})$$

**How ρ_traj is computed** (`get_union_traj_score`), with N union trajectories:

1. Average w over the n_i segments of trajectory i:

$$\bar w_i = \frac{1}{n_i}\sum_{t\in i} w_t$$

2. Count how many trajectories have a lower average, and how many others have exactly the same one:

$$\text{lower}_i = \#\{j : \bar w_j < \bar w_i\},\qquad \text{ties}_i = \#\{j\neq i : \bar w_j = \bar w_i\}$$

3. Turn the counts into a percentile between 0 and 1, then rescale it to [-1, 1]:

$$p_i = \frac{\text{lower}_i + \tfrac12\,\text{ties}_i}{N-1},\qquad \rho_{traj} = 2p_i - 1$$

The worst trajectory gets -1, the median 0 and the best +1. Before any weight is assigned all
trajectories tie, so p = 1/2 and ρ = 0 for all of them. Only the order matters, not the size of w,
so ρ does not shrink when all weights decay by the same factor.

*Example (trajectories of section 3):* the averages are X = -0.075, Y = 0, Z = 0.55. The lower counts
are 0, 1, 2 and N - 1 = 2, so p = 0, 0.5, 1 and ρ = -1, 0, 1.

Every segment of a trajectory gets the same ρ. It is recomputed at every training step from the
stored weights.

**Weakness:** a bad start lowers the weight of a good ending, although the ending did not cause it.
`value` avoids this: it judges a segment only by what follows from its first state.

### `value`

**Step 1: one-segment target.** The weight of this segment, plus how good the state 50 steps later is:

$$G^{(1)}_t = (1-\delta)\,w_t + \delta\,V_{target}(s_{t+H}),\qquad \delta = g^H$$

g is `--value-gamma` (0.99), so δ = 0.605: about 40% this segment and 60% the future.

*Where (1 - δ) comes from.* It is the usual discounted return, rescaled to stay in [-1, 1]. Read w_t as
the average reward per step inside the segment. The usual value is

$$V_{std}(s_t) = \sum_{j=0}^{H-1} g^j w_t + g^H V_{std}(s_{t+H})$$

Multiply everything by (1 - g). The sum becomes (1 - g^H) w_t, and with V = (1 - g) V_std:

$$(1-g)V_{std}(s_t) = (1-g^H)\,w_t + g^H\,(1-g)V_{std}(s_{t+H})
\ \Longrightarrow\ V(s_t) = (1-g^H)\,w_t + g^H\,V(s_{t+H})$$

The factor (1 - g) in front of the last term is part of V, which is what the network learns.

- Nothing else changes: all values and advantages are scaled by the same number, also with the expectile
  loss. It only changes what T means.
- V has the same range as w, so T and the clipping to [-1, 1] keep their meaning if g or H changes.

**Step 2: λ-return.** One segment is a noisy signal, and V is only an estimate. So we average the targets
that use 1, 2, 3, ... real segments of the trajectory before switching to V. With N segments left
(t, t+H, t+2H, ...):

$$G^{(n)}_t = (1-\delta)\sum_{k=0}^{n-1}\delta^k w_{t+kH} + \delta^n\,V_{target}(s_{t+nH}),
\qquad G^{(N)}_t = (1-\delta)\sum_{k=0}^{N-2}\delta^k w_{t+kH} + \delta^{N-1} w_{t+(N-1)H}$$

$$y_t = (1-l)\sum_{n=1}^{N-1} l^{\,n-1} G^{(n)}_t + l^{\,N-1} G^{(N)}_t$$

l is `--value-lambda` (0.8); it is not `--lmbda`, the decay of the weights. This is the λ-return of TD(λ),
with one segment as one step. The code (`get_lambda_return`) computes it backwards from the last segment:

$$y_t = (1-\delta)\,w_t + \delta\big[(1-l)\,V_{target}(s_{t+H}) + l\,y_{t+H}\big],\qquad y_t = w_t \text{ at the last segment}$$

*Proof that both are the same.* For n ≥ 2, G^(n)_t = (1-δ) w_t + δ G^(n-1)_{t+H}. Insert this into the
average. The weights of the average sum to 1, so (1-δ) w_t comes out once. The n = 1 term leaves
δ(1-l) V_target(s_{t+H}). Every other term has a factor l; taking it out leaves the same average one segment later,
which is y_{t+H}. ∎

| l | Target uses | Effect |
|---|---|---|
| 0 | V after one segment | most stitching, relies most on V |
| 0.8 | both | trade-off (default) |
| 1 | only the segments of this trajectory | no stitching in the target; a discounted average of the weights from here on |

- All weights are positive and sum to 1, so y_t stays in [-1, 1].
- With one fixed V in all places, y_t - V(s_t) is the GAE advantage with discount δ. In the code y_t uses
  V_target, so this holds only approximately.
- *End of the episode:* y_t = w_t means that the last weight is assumed to continue. A future of 0 would be
  the best outcome in LfN and the worst in LfP.
- *Why 0.8:* on CarCircle2 (one checkpoint, no policy trained) the correlation of A with a lower future
  cost was 0.25 for l = 0, 0.34 for 0.8 and 0.36 for 1. This test favours a large l, because it looks at the
  same trajectory and cannot reward stitching. Treat 0.8 as a starting point for an ablation.

**Step 3: learn V with the expectile loss** (`update_value`). Let d be the error of V on one segment:

$$d_t = y_t - V(s_t)$$

$$
L_V = \frac{1}{B}\sum_t \omega(d_t)\,d_t^2,\qquad
\omega(d) = \begin{cases}\tau & d > 0 \ \text{(outcome better than V)}\\ 1-\tau & d \le 0 \ \text{(outcome not better than V)}\end{cases}
$$

τ is `--value-expectile` (0.7). It is an ordinary squared error, except that good surprises count 0.7
and bad surprises 0.3. No gradient flows through y_t.

*What V converges to.* For one state, setting the derivative to zero gives

$$\tau\;\mathbb{E}\big[\max(y-V,0)\big] = (1-\tau)\;\mathbb{E}\big[\max(V-y,0)\big]$$

| τ | V(s) becomes |
|---|---|
| 0.5 | the plain mean of the outcomes y |
| 0.7 | above the mean, leaning towards the better outcomes |
| close to 1 | close to the best outcome in the data |

*Example:* from one state, half the segments have y = +1 and half y = -1. The plain mean is 0. With
τ = 0.7: 0.7 (1 - V) = 0.3 (V + 1), so V = 0.4.

*Why not τ = 0.5?* V(s_{t+H}) should say how good a state is if one acts well from there, not how
the average behaviour in the data does. A larger τ gives that, but if it is too large, V follows
noisy or lucky weights.

*Target network.* V_target in steps 1 and 2 is a slow copy of V, updated at every step after warmup. Its
output is clipped to [-1, 1], the range of the weights:

$$\theta_{target} \leftarrow 0.995\,\theta_{target} + 0.005\,\theta_V$$

During warmup all weights are 0, so V and V_target are not trained.

**Step 4: advantage and weight.**

$$A_t = y_t - V(s_t), \qquad W_t = \exp\big(\min(A_t/T,\ 5)\big)$$

A_t > 0 means "better than usual from this state". α is not used.

**Where stitching can come from:** V(s_{t+H}) is learned from every trajectory that visits similar
states. A bad trajectory that reaches a state from which others did well can still get a high
target. This has not been shown to help the policy yet.

## 3. Worked example

Three trajectories with four segments each, T = 0.2, α = 2.5. The numbers come from the functions in
the code.

| Trajectory | w | Story |
|---|---|---|
| X | -0.9, -0.8, 0.6, 0.8 | bad start, good end |
| Y | 0.8, 0.7, -0.6, -0.9 | good start, bad end |
| Z | 0.5, 0.6, 0.5, 0.6 | steadily good |

**`traj_rank`**

| | ρ | Policy weight W |
|---|---|---|
| X | -1, -1, -1, -1 | 0.001, 0.002, 1.6, 4.5 |
| Y | 0, 0, 0, 0 | 55, 33, 0.05, 0.01 |
| Z | 1, 1, 1, 1 | 148, 245, 148, 245 |

The good ending of X is nearly discarded (4.5), because X starts badly.

**`value`** (l = 0.8, segments taken as H steps apart). The values V are made up for the example.

*First segment of X.* w = -0.9, -0.8, 0.6, 0.8. Suppose V at the start of segments 2, 3, 4 is 0.3, 0.6, 0.7,
and V(s_t) = -0.4. Backwards from the last segment:

- y_4 = 0.8
- y_3 = 0.395 × 0.6 + 0.605 × (0.2 × 0.7 + 0.8 × 0.8) = 0.71
- y_2 = 0.395 × (-0.8) + 0.605 × (0.2 × 0.6 + 0.8 × 0.71) = 0.10
- y_1 = 0.395 × (-0.9) + 0.605 × (0.2 × 0.3 + 0.8 × 0.10) = -0.27
- A = -0.27 - (-0.4) = 0.13 and W = exp(0.13 / 0.2) = 1.9

The segment is bad, but the result is better than usual for this poor state, so it is imitated.

*First segment of Y.* w = 0.8, 0.7, -0.6, -0.9. Suppose V at segments 2, 3, 4 is 0.1, -0.6, -0.8, and
V(s_t) = 0.4. The same steps give y_1 = 0.25, so A = 0.25 - 0.4 = -0.15 and W = 0.46.

The segment is good, but the result is worse than usual for this good state, so it counts less.

## 4. Does `value` need trajectory BC?

**The maths does not need it, but the evidence so far favours keeping it.** By the definition of A_t,
single state-action BC is the natural loss for `value`:

$$L_\pi = \frac{1}{B}\sum_t \exp\big(\min(A_t/T,\ 5)\big)\;\ell(s_t, a_t)$$

### Why

A_t compares what followed (s_t, a_t) with what is usual **from s_t**. It is a noisy estimate of how
good a_t was in s_t. It says nothing specific about a_{t+10} in s_{t+10}; that action has its own
advantage, A_{t+10}.

Trajectory BC still gives A_t's weight to a_{t+10}. Collect all terms that contain one step n:

$$
\sum_t W_t\sum_{j}\gamma^j\,\ell_{t+j} \;=\; \sum_n \Big(\sum_{j}\gamma^{j}\,W_{n-j}\Big)\,\ell_n
$$

So trajectory BC **is already single-step BC**, but with a smoothed weight: the weight of action n
is a discounted sum of W_n, W_{n-1}, W_{n-2}, ... These belong to segments that started **earlier**.
With γ = 0.9, a step's own W_n makes up only about 10% of the sum, and about 65% comes from the
latest 10 starts. An action is thus partly judged by what happened before it, which is what
`value` is meant to avoid.

There is also a reading in which trajectory BC **is** right for `value`: treat the 50 actions as one
large action. A_t is then the advantage of that whole large action, and all 50 steps share it. Section
5.4 uses this reading.

### What single-step BC changes

| | Trajectory BC (now) | Single-step BC |
|---|---|---|
| Weight of a_n | mix of W_n and earlier starts | only W_n |
| Noise in the weight | lower, because it is averaged | higher |
| Actions per update (batch 64) | 64 × 50, strongly correlated | 64 |
| Last 50 steps of an episode | trained through earlier starts | **never trained**, no segment starts there |

The last row matters most when episodes are short: 50 of 200 steps on AntRun, 50 of 500 on
CarCircle2.

### What we know from experiments

`--gamma 1e-3` is practically single-step BC, and it does **not** perform well; the default is 0.9.
This was not tested with `value`, so it does not settle the question here, but it is a warning that
dropping the later steps can hurt. Possible reasons are the last three rows of the table: noisier
weights, fewer actions per update, or the untrained episode end. Which one it is has not been tested.

### For the other types

- `traj_rank`: ρ is the same along the whole trajectory, so only the w_t part is smoothed.
- `constant`: w_t scores the 50 steps together, so weighting the segment as a whole is natural.

### How to do it

1. **Recommended for now: keep trajectory BC with γ = 0.9.** A very small `--gamma` would give
   single-step BC without a code change, but it is not recommended, see above.
2. **Per-step version, not implemented:** keep the sampled segments, but give each of the 50 steps
   its **own** advantage:

$$L_\pi = \frac{1}{BH}\sum_t\sum_{j=0}^{H-1} \exp\big(\min(A_{t+j}/T,\ 5)\big)\;\ell(s_{t+j}, a_{t+j})$$

   This keeps 64 × 50 actions per update. The w values are already stored, so the only extra cost is
   evaluating V on more states. Steps in the last 50 of an episode have no A of their own; they can
   reuse the A of the last segment, which covers them. This removes the last two drawbacks in the
   table but not the noisier weights, so compare it with the default before switching.

## 5. Justification for the paper

**Short answer.** Yes, there is a valid theory for the *form* of the loss: it is the exact solution of a
KL-constrained improvement problem, projected onto the policy. It holds for all three types. It does
**not** prove that the policy is safe. That needs one more condition, which can be measured (5.3).

Assumptions throughout: the embedding, and so w, is frozen; the loss is the negative log-likelihood
(the default, `--pi-loss nll`). Equation 4 of the paper uses a squared error, which is the same thing
for a Gaussian policy with fixed variance. The paper's α is our T.

### 5.1 Where the exponential weight comes from

Let σ be a segment, p(σ) the distribution of segments in the union data, and f(σ) a bounded score. We
look for a segment distribution q that scores higher but stays close to the data:

$$\max_q\ \mathbb{E}_q[f(\sigma)] - T\,\mathrm{KL}(q\,\|\,p)
\quad\Longrightarrow\quad
q^*(\sigma) = \frac{p(\sigma)\,e^{f(\sigma)/T}}{\mathbb{E}_p[e^{f/T}]}$$

*Proof.* The objective equals T log E_p[e^{f/T}] - T KL(q ‖ q*), which is largest at q = q*. ∎

Staying close to p is what makes this suitable offline: q* never puts mass on segments outside the data.

| Type | f(σ) | Reading |
|---|---|---|
| `constant` | w_t - α | α cancels in q* |
| `traj_rank` | w_t + αT ρ_traj | two scores: segment and trajectory |
| `value` | A_t | score relative to the state |

The cap at 5 replaces the capped part of f by min(·, 5T), which is still a bounded score.

**`traj_rank`: T and α have a clear meaning.** The product exp(w/T)·exp(αρ) solves

$$\min_q\ \mathrm{KL}(q\,\|\,p)\quad\text{s.t.}\quad \mathbb{E}_q[w]\ge c_1,\quad \mathbb{E}_q[\rho]\ge c_2$$

"Change the data as little as possible, while the average segment weight and the average rank reach
c1 and c2." 1/T and α are the Lagrange multipliers of the two constraints. This explains why there are
two factors and two hyperparameters.

### 5.2 From q* to weighted BC with a discount

Let p_π be the segment distribution when π picks the actions. The start state and the dynamics do not
depend on π, so in KL(q* ‖ p_π) only the action terms do:

$$\min_\pi \mathrm{KL}(q^*\|\,p_\pi)
\iff \min_\pi\ \mathbb{E}_{p}\Big[e^{f/T}\sum_{j=0}^{H-1} -\log\pi(a_{t+j}|s_{t+j})\Big]$$

This is our loss with γ = 1. **The discount** is the same projection with a random segment length:

$$\sum_{j=0}^{H-1}\gamma^j \ell_{t+j} = \mathbb{E}_K\Big[\sum_{j=0}^{K}\ell_{t+j}\Big],
\qquad P(K\ge j)=\gamma^j,\ \ K\le H-1$$

So we match q* on the first K+1 steps of the segment, with K random. With γ = 0.9 and H = 50 the average
length is 9.9 steps. This makes the argument of Appendix C.2 exact: a weight computed at t is trusted for
about the next 10 steps.

**What the policy becomes.** Let β(a|s) be the action distribution of the union data (steps counted with
γ^j) and W̄(s,a) the average weight, also counted with γ^j, of the segments that contain (s,a). Without
limits on the policy class, the minimiser is

$$\pi^*(a|s) = \beta(a|s)\,\frac{\bar W(s,a)}{\mathbb{E}_{a'\sim\beta}[\bar W(s,a')]},
\qquad
\mathbb{E}_{\pi^*}[\bar W|s] = \frac{\mathbb{E}_\beta[\bar W^2|s]}{\mathbb{E}_\beta[\bar W|s]} \ \ge\ \mathbb{E}_\beta[\bar W|s]$$

In **every state** the policy prefers actions with a higher average weight than the data does, and it
only uses actions present in the data. A single Gaussian can only approximate this π*.

### 5.3 When does this give safer behaviour?

For any quantity U of a segment, for example U = -cost or U = reward:

$$\mathbb{E}_{q^*}[U] - \mathbb{E}_p[U] = \frac{\mathrm{Cov}_p(W, U)}{\mathbb{E}_p[W]}$$

*Proof.* From 5.1, q* is the data distribution reweighted by W and divided by its total weight:

$$q^*(\sigma) = \frac{p(\sigma)\,W(\sigma)}{\mathbb{E}_p[W]}$$

1. Insert this into the expected value of U under q*:

$$\mathbb{E}_{q^*}[U] = \sum_\sigma q^*(\sigma)\,U(\sigma)
= \frac{\sum_\sigma p(\sigma)\,W(\sigma)\,U(\sigma)}{\mathbb{E}_p[W]}
= \frac{\mathbb{E}_p[WU]}{\mathbb{E}_p[W]}$$

2. Subtract E_p[U], written over the same denominator:

$$\mathbb{E}_{q^*}[U] - \mathbb{E}_p[U]
= \frac{\mathbb{E}_p[WU] - \mathbb{E}_p[W]\,\mathbb{E}_p[U]}{\mathbb{E}_p[W]}$$

3. The numerator is the definition of the covariance, Cov_p(W, U) = E_p[WU] - E_p[W] E_p[U]. ∎

It only needs W ≥ 0 and E_p[W] > 0, which holds because W is an exponential. E_p[W] > 0 also means that
the sign of the change is the sign of the covariance.

*Example:* two equally likely segments with cost U = 10 and 0 and weight W = 1 and 3. The data average is
E_p[U] = 5. The weighted average is (1·10 + 3·0)/(1 + 3) = 2.5, so the change is -2.5. By the formula:
E_p[WU] = 5, E_p[W] = 2, Cov = 5 - 2·5 = -5, and -5/2 = -2.5.

**The reweighted data is safer exactly when the weight W is positively correlated with low cost.** This
is an identity, not a bound. It applies to LfP, LfN and LfPN alike, and shows what the embedding has to
deliver. W uses no cost labels; use the true costs only to report this covariance in the experiments.

**Where to find it.** `safecl_traj_jax_value.py` computes this at every log step over all union segments
(cost and reward summed over the H steps), using the same W as the training for each type:

| Column in `progress*.csv` | Meaning |
|---|---|
| `Reweight/cost_data` | E_p[cost]: average cost of a segment in the union data |
| `Reweight/cost_change` | E_{q*}[cost] - E_p[cost]; **negative means safer** |
| `Reweight/cost_corr` | correlation of W and cost |
| `Reweight/reward_...` | the same three for reward |
| `Reweight/ess` | share of segments that effectively counts; near 0 means a few segments dominate |

`safecl_traj_jax_simple.py` logs the same columns for `traj_rank` and `constant`. It is logged during training because the stored weights change all the time and are not saved in the
checkpoints. During warmup W = 1 everywhere, so both changes are 0. The tables over tasks and seeds
come from the command below. They use the same statistics as the main results: the mean over 900K-1M
steps per seed, the bootstrap mean ± 95% CI half-width per task, and rliable's IQM and mean with a 95%
stratified bootstrap CI over all tasks.

```
python dsrl_model/notebooks/reweight_table.py LfP=<dir> LfN=<dir> LfPN=<dir> --out table.csv
```

**From the data to the learned policy.** For per-step costs in [0, 1] and episodes of length L, if π
differs from π* by ε in total variation, on average over the states π* visits, then

$$|J_c(\pi) - J_c(\pi^*)| \le \varepsilon L^2$$

This is the usual compounding error of BC. It compares π with π*, not with q*: rolling out π* need not
reproduce the segments of q*, because π* can visit states in different proportions.

### 5.4 Extra result for `value`

**V is well defined.** With a frozen embedding, the update of V shrinks the distance between any two
value functions at least to a fraction δ(1-l)/(1-δl) of what it was (0.23 for l = 0.8, 0.605 for l = 0),
because an expectile never enlarges differences. So there is a unique V to converge to (shown for finitely
many states). For τ = 0.5 this V is the same for every l, so l only trades bias against noise. For τ > 0.5 it
depends on l: a larger l lets V lean more towards lucky trajectories.

**V(s) as a normaliser.** Applying 5.1 separately to each start state with score y gives the weight
exp((y - V*(s))/T) with V*(s) = T log E[e^{y/T} | s]. The learned V is a stand-in for V*. With pure
single-step BC and no cap, V(s) cancels and changes only how much each state counts, not the best action.

**Policy improvement.** Treat the H actions as one large action u, executed as a whole, and let Q(s,u) be
the value of doing u and then following the data. Assume deterministic dynamics, τ = 0.5 and l = 0. Then
y = Q(s,u), and W = exp((Q - V)/T) increases with Q, so

$$\mathbb{E}_{u\sim q^*(\cdot|s)}[Q(s,u)] \ \ge\ V(s)\quad\text{for every } s$$

By the standard policy improvement argument, the policy that plays such large actions collects at least as
much discounted preference weight as the data policy.

**Gap to the code:** we use τ = 0.7 and l = 0.8, and a policy that picks one action at a time. The result
motivates the method; it is not a guarantee for it.

### 5.5 What cannot be claimed

- **No safety guarantee.** Nothing bounds the cost below the limit. The weights are a learned stand-in for
  preference, and 5.3 has to be checked by experiment.
- **Luck.** exp favours variable outcomes: with Gaussian noise of standard deviation 0.2 in f and T = 0.2,
  the average weight rises by a factor of 1.65 with no real gain. In random environments a lucky segment
  can look like a good action. The argument is cleanest for (nearly) deterministic dynamics.
- **Moving weights.** The embedding changes during training. The theory describes each frozen stage.
- **The rank is a design choice.** The theory accepts any f. It does not say that ρ_traj is the
  best one; that is for the ablation.
- **Not a new principle.** Exponentially weighted BC from a KL constraint is known (REPS, MARWIL, AWR,
  AWAC, IQL), and so are the λ-return and GAE. What is ours is where f comes from
  (weights propagated from few labels, no reward or cost) and the two-constraint form with the
  trajectory rank.

### 5.6 How to use it in the paper

1. **Section 4.2:** state the two-constraint problem of 5.1, then the loss as its projection (5.2).
2. **Appendix:** the short proofs, and the random-length identity in place of the informal argument in C.2.
3. **Experiments:** report Cov(W, -cost) and Cov(W, reward), or the change they imply, per task and for
   LfP, LfN and LfPN. This is the evidence that links the theory to safety.

Draft text for Section 4.2, for `traj_rank`:

> We seek the segment distribution closest to the unlabeled data whose expected preference-weight and
> expected trajectory rank exceed given levels. The solution reweights each segment by
> $\exp(w/T)\exp(\alpha\rho)$, where $1/T$ and $\alpha$ are the multipliers of the two constraints.
> Projecting this distribution onto the policy class gives a weighted behavior cloning objective. The
> reweighted data has lower expected cost than the original data if and only if the weights are negatively
> correlated with cost, which we verify empirically.

Related work, listed from memory, so check each entry before citing: REPS (Peters et al., 2010); MARWIL
(Wang et al., 2018); TD(λ) (Sutton, 1988); GAE (Schulman et al., 2016); AWR
(Peng et al., 2019); AWAC (Nair et al., 2020); IQL (Kostrikov et al., 2022); expectiles (Newey and Powell, 1987); BC compounding error (Ross and Bagnell, 2010); limits of
outcome-conditioned learning under random dynamics (Brandfonbrener et al., 2022; Paster et al., 2022).

## 6. Practical notes

- **Labelled positives.** Their weight uses w = 1 and ρ = 1 (`value`: A = 1). By default they are
  **only logged**; the policy trains on them only with `--pi-pos-grad`.
- **Decay.** As λ^k gets small, w and A shrink and exp(w/T) and exp(A/T) approach 1. `traj_rank`
  still separates segments through ρ. `value` has no rank, so it drifts towards plain BC.
  How small λ^k gets depends on `--lmbda` **and** on the refresh interval, so choose them together.
  λ^k after 1M steps, with 50K warmup steps:

  | `--embd-fixed-freq` | Refreshes | λ = 0.99 | λ = 0.999 |
  |---|---|---|---|
  | 500 | 1900 | ~0 | **0.15** |
  | 10000 | 95 | **0.385** | 0.91 |

  Bold is the suggested choice. At 10000, 0.999 is almost no decay, so segments that enter a sink early
  would hardly count more than late ones. A segment keeps its largest weight while it stays in a sink, so
  the small values apply to late entries and to segments outside both sinks. Without
  `--embd-fixed-freq` the interval changes during training; check `Mean/decay_weight`. For `value`, also
  watch `Mean/value_adv_std`: if it falls well below T, lower T first.
- **Evidence so far.** Only correctness checks and one offline study on CarCircle2 (one seed).
  No policy has been trained to completion with `value`.

| Flag | Default | Used by |
|---|---|---|
| `--bc-weight-temp` (T) | 0.2 (AntRun 0.1) | all |
| `--alpha` (α) | 2.5 (AntRun 4.0) | all except `value` |
| `--gamma` (γ) | 0.9 | all, inside the BC loss |
| `--lmbda` (λ) | 0.99 | all |
| `--embd-neg-rho` (ρ) | 1 | all, inside the embedding loss (section 7) |
| `--value-gamma` (g) | 0.99 | `value` |
| `--value-expectile` | 0.7 | `value` |
| `--value-lambda` (l) | 0.8 | `value` |
| `--value-lr` | 3e-4 | `value` |

## 7. Embedding loss: not every negative segment is bad (`--embd-neg-rho`)

This changes how the segment scores s are learned, not the policy weights. ρ here is a share of
segments. It is not the trajectory rank ρ_traj of section 2.

### Assumption

Every segment of a preferred trajectory is preferred. A non-preferred trajectory is only known to contain
**at least a share ρ** of non-preferred segments, and we do not know which ones.

### Loss

$$L_{embd} = L_{pos} + L_{neg} + L_{union} + c_{rand}\,L_{rand}$$

Only L_neg changes. For a non-preferred trajectory with segments τ_1, ..., τ_N:

$$L_{neg} = \min_{z}\ \frac{1}{\rho N}\sum_{i=1}^{N} z_i\,\big(s(\tau_i)+1\big)^2
\quad\text{s.t.}\quad \sum_i z_i = \rho N,\ \ 0\le z_i\le 1$$

- z_i says how much segment i is treated as non-preferred.
- **Solution:** z = 1 for the ρN lowest scores and 0 for the rest. Since s ≥ -1, (s+1)² grows with s,
  so the lowest scores are the cheapest choice.
- "At least ρ" is Σz_i ≥ ρN. The minimum is then always at equality.
- z is treated as fixed in the gradient, which is exact for a minimum over z.
- Segments with z = 0 get **no label**. They are not called preferred.
- ρ = 1 gives the usual loss on all segments.

This is multiple-instance learning: the label belongs to the trajectory, not to each segment.

### In the code

A trajectory has hundreds of overlapping segments, so the sum is estimated from K = 8 random ones
(`NEG_GROUP`). A batch of 64 holds 8 trajectories with 8 segments each (`get_neg_group_idxs`). With the
sorted scores s_(1) ≤ ... ≤ s_(K) of one trajectory (`get_neg_share_loss`):

$$L_{neg}(\tau) = \frac{1}{\rho K}\sum_{r=1}^{K} z_r\,\big(s_{(r)}+1\big)^2,\qquad
z_r = \mathrm{clip}(\rho K - r + 1,\ 0,\ 1)$$

The clip gives the last segment a fractional weight when ρK is not a whole number.

*Example:* K = 4, ρ = 0.5, scores -0.9, -0.6, 0.2, 0.7. Only the first two are used:
L = (0.01 + 0.16) / 2 = 0.085. With ρ = 1 it is 1.13.

With ρ = 1 the old sampling is kept, so earlier results are reproduced. ρ must be at least 1/8. Without
labelled negatives (LfP) it has no effect.

### When it helps

It relies on the lowest-scoring segments really being the bad ones. If the model cannot rank the segments
inside a non-preferred trajectory, ρ < 1 only throws away correct labels. A quick test with a small model
(no sinks, no policy, 3 seeds; AUC of finding low-cost segments in unseen trajectories):

| ρ | AntRun | CarCircle2 |
|---|---|---|
| 1 | 0.71 | 0.65 |
| 0.75 | 0.72 | 0.63 |
| 0.5 | 0.73 | 0.60 |

On AntRun the zero-cost segments of the negatives moved from -0.81 to -0.10 with ρ = 0.5, and the high-cost
ones stayed at -0.87. On CarCircle2 both moved together, so nothing was separated. Full training has not
been run yet.

**What to watch** (logged only when ρ < 1): `Mean/embd_neg_low_score`, the segments that are used, and
`Mean/embd_neg_rest_score`, the ones left out. The left out ones should rise well above -1. If both stay
near -1, ρ has no effect.
