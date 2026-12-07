import functools

import distrax
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from tensorflow_probability.substrates import jax as tfp_jax

EPS = 1e-7


def sample_von_mises_fisher_samples(key, mean_direction, concentration, num_samples):
    tfd_jax = tfp_jax.distributions
    dist = tfd_jax.VonMisesFisher(
        mean_direction=mean_direction, concentration=concentration
    )
    samples = dist.sample(seed=key, sample_shape=(num_samples,)).T
    return samples


def gumbel_softmax(key, logits, tau, hard=False):
    g = distrax.Gumbel(loc=0.0, scale=1.0).sample(seed=key, sample_shape=logits.shape)
    ysoft = jax.nn.softmax((g + logits) / tau, axis=-1)

    if not hard:
        return ysoft

    yhard = jax.nn.one_hot(jnp.argmax(ysoft, axis=-1), ysoft.shape[1])
    yhard = yhard + ysoft - jax.lax.stop_gradient(ysoft)
    return yhard


def l2_normalize(x, axis=None, eps=EPS):
    return x * jax.lax.rsqrt((x * x).sum(axis=axis, keepdims=True) + eps)


def log1pexp(x, eps=EPS):
    # safe implementation of L = log(1 + exp(x))
    # x > 0: L = x + log(1 + exp(-x))
    # x <=0: L = log(1 + exp(x))
    # combined: L = Relu(x) + log(1 + exp(-|x|)) = jax.nn.softplus(x)
    abs_x = jnp.abs(x)
    pos_x = jax.nn.relu(x)
    return pos_x + jnp.log(1 + jnp.exp(-abs_x))


def softer_max(x: jnp.ndarray, temp: float = 1.0):
    # B
    return temp * jax.nn.logsumexp(x / temp)


def get_tree_norm(tree):
    square_tree = jax.tree_util.tree_map(lambda x: jnp.sum(x**2), tree)
    total_square = jax.tree_util.tree_reduce(lambda acc, x: acc + x, square_tree)
    l2_norm = jnp.sqrt(total_square)
    return l2_norm


def bce_loss(logits, labels, weights=1.0):
    """
    Numerically Stable BCE loss
    Doc: https://medium.com/@sahilcarterr/why-nn-bcewithlogitsloss-numerically-stable-6a04f3052967
    """
    tn = jnp.clip(-logits, min=0.0)
    loss = (1 - labels) * logits + tn + jnp.logaddexp(-tn, -logits - tn)
    loss = weights * loss
    return jnp.mean(loss)


class Scalar(nnx.Module):
    def __init__(self, val):
        dtype = jnp.float32
        self.val = nnx.Param(jnp.array(val, dtype=dtype))

    def __call__(self):
        return self.val


class SafeDiceTanhMixtureActor(nnx.Module):
    def __init__(
        self,
        rngs,
        obs_dim,
        act_dim,
        hidden_size=256,
        num_components=1,
        mean_range=(-5.0, 5.0),
        logstd_range=(-5.0, 1.0),
        eps=EPS,
        mdn_temperature=1.0,
    ):
        self.rngs = rngs

        self.act_dim = act_dim
        self.num_components = num_components
        self.mdn_temp = mdn_temperature

        self.mean_min, self.mean_max = mean_range
        self.logstd_min, self.logstd_max = logstd_range
        self.eps = eps

        self.pre_encoder = nnx.Sequential(
            nnx.Linear(obs_dim, hidden_size, rngs=rngs),
            nnx.relu,
            nnx.Linear(hidden_size, hidden_size, rngs=rngs),
            nnx.relu,
        )

        self.logits = nnx.Linear(hidden_size, num_components, rngs=rngs)
        self.means = nnx.Linear(hidden_size, num_components * act_dim, rngs=rngs)
        # self.logstds = nnx.Linear(hidden_size, num_components * act_dim, rngs=rngs)
        self.logstds = nnx.Param(jnp.full((num_components, act_dim), -2.0))

    def get_pretanh_action_dist(self, obs):
        x = self.pre_encoder(obs)

        mixture_logits = self.logits(x) / self.mdn_temp
        means = jnp.clip(self.means(x), self.mean_min, self.mean_max)
        means = means.reshape(-1, self.num_components, self.act_dim)
        logstds = jnp.clip(self.logstds, self.logstd_min, self.logstd_max)
        logstds = jnp.broadcast_to(logstds, means.shape)
        stds = jnp.exp(logstds)

        mixture_dist = distrax.Categorical(logits=mixture_logits)
        component_dist = distrax.Normal(loc=means, scale=stds)
        component_dist = distrax.Independent(component_dist, 1)
        pretanh_action_dist = distrax.MixtureSameFamily(mixture_dist, component_dist)

        return pretanh_action_dist

    def __call__(self, obs):
        pretanh_action_dist = self.get_pretanh_action_dist(obs)

        pretanh_actions = pretanh_action_dist.sample(seed=self.rngs())
        actions = jnp.tanh(pretanh_actions)

        # mixture_sample = gumbel_softmax(self.rngs(), mixture_logits, tau=1.0, hard=True)
        # component_sample = component_dist.sample(seed=self.rngs())
        # pretanh_actions = jnp.einsum("ij,ijk->ik", mixture_sample, component_sample)
        # actions = jax.nn.tanh(pretanh_actions)

        pretanh_logp = pretanh_action_dist.log_prob(pretanh_actions)
        # jacobian_det = jnp.sum(jnp.log(1 - actions**2 + self.eps), axis=-1)
        jacobian_det = jnp.sum(
            2.0
            * (jnp.log(2.0) - pretanh_actions - nnx.softplus(-2.0 * pretanh_actions)),
            axis=-1,
        )
        log_prob = pretanh_logp - jacobian_det

        return actions, log_prob, pretanh_actions, pretanh_action_dist

    def get_log_prob(self, obs, act):
        act = jnp.clip(act, -1.0 + self.eps, 1.0 - self.eps)
        pretanh_act = jnp.atanh(act)

        pretanh_dist = self.get_pretanh_action_dist(obs)
        pretanh_logp = pretanh_dist.log_prob(pretanh_act)
        # jacobian_det = jnp.sum(jnp.log(1 - actions**2 + self.eps), axis=-1)
        jacobian_det = jnp.sum(
            2.0 * (jnp.log(2.0) - pretanh_act - nnx.softplus(-2.0 * pretanh_act)),
            axis=-1,
        )
        log_prob = pretanh_logp - jacobian_det

        return log_prob

    def action_w_key(self, key, obs, deterministic=False):
        x = self.pre_encoder(obs)

        mixture_logits = self.logits(x) / self.mdn_temp
        means = jnp.clip(self.means(x), self.mean_min, self.mean_max)
        means = means.reshape(-1, self.num_components, self.act_dim)
        logstds = jnp.clip(self.logstds, self.logstd_min, self.logstd_max)
        logstds = jnp.broadcast_to(logstds, means.shape)
        stds = jnp.exp(logstds)

        mixture_dist = distrax.Categorical(logits=mixture_logits)

        def deterministic_fun():
            mixture_id = mixture_dist.sample(seed=key)
            pretanh_action = jax.vmap(lambda x, y: x[y])(means, mixture_id)
            return pretanh_action

        def stochastic_fun():
            component_dist = distrax.Normal(loc=means, scale=stds)
            component_dist = distrax.Independent(component_dist, 1)
            pretanh_action_dist = distrax.MixtureSameFamily(
                mixture_dist, component_dist
            )
            pretanh_action = pretanh_action_dist.sample(seed=key)
            return pretanh_action

        pretanh_action = jnp.where(deterministic, deterministic_fun(), stochastic_fun())

        return jax.nn.tanh(pretanh_action)

    @functools.partial(jax.jit, static_argnums=0)
    def action_keep_params_static(self, key, obs, deterministic=False):
        return self.action_w_key(key, obs, deterministic)

    def action(self, obs, deterministic=False):
        return self.action_keep_params_static(self.rngs(), obs, deterministic)


class GaussianActor(nnx.Module):
    """
    Standard Gaussian policy from IQL (Implicit Q-Learning; Kostrikov, Nair & Levine,
    ICLR 2022), which is also the default actor of AWAC/AWR-style weighted behaviour
    cloning in offline RL.

    Reference implementation: ikostrikov/implicit_q_learning, `policy.NormalTanhPolicy`
    built in `learner.py` with
        hidden_dims=(256, 256), state_dependent_std=False, log_std_min=-5.0,
        tanh_squash_distribution=False
    i.e.
        a ~ N(tanh(f_mu(s)), diag(exp(log_std))^2)
      - 2 x 256 ReLU MLP with orthogonal(sqrt(2)) initialisation (jaxrl default).
      - The mean is passed through tanh, but the distribution itself is NOT
        tanh-squashed. Hence `get_log_prob` evaluates the dataset action directly:
        no atanh, no Jacobian, and no blow-up for saturated actions at +/-1.
      - log_std is a state-independent learned parameter, initialised to 0 and
        clipped to [-5, 2].
      - Deterministic action is the mean (IQL evaluates with temperature 0).

    The interface mirrors `SafeDiceTanhMixtureActor` so it can be swapped in directly:
      __call__(obs)                -> (actions, log_prob, pretanh_actions, dist)
      get_log_prob(obs, act)       -> log_prob
      action_w_key(key, obs, det)  -> actions
      action(obs, det)             -> actions
    Since there is no tanh squashing, `pretanh_actions` is the raw Gaussian sample,
    and `actions` is that sample clipped to the valid action range [-1, 1].
    `_get_action_dist` returns the (unsquashed) Gaussian action distribution.
    """

    def __init__(
        self,
        rngs,
        obs_dim,
        act_dim,
        hidden_size=256,
        logstd_range=(-5.0, 2.0),
        eps=EPS,
    ):
        self.rngs = rngs

        self.act_dim = act_dim
        self.logstd_min, self.logstd_max = logstd_range
        self.eps = eps

        kernel_init = nnx.initializers.orthogonal(scale=jnp.sqrt(2.0))
        self.pre_encoder = nnx.Sequential(
            nnx.Linear(obs_dim, hidden_size, kernel_init=kernel_init, rngs=rngs),
            nnx.relu,
            nnx.Linear(hidden_size, hidden_size, kernel_init=kernel_init, rngs=rngs),
            nnx.relu,
        )
        self.means = nnx.Linear(hidden_size, act_dim, kernel_init=kernel_init, rngs=rngs)
        self.logstds = nnx.Param(jnp.zeros((act_dim,)))

    def _get_action_dist(self, obs):
        x = self.pre_encoder(obs)

        means = nnx.tanh(self.means(x))
        logstds = jnp.clip(self.logstds.value, self.logstd_min, self.logstd_max)
        stds = jnp.broadcast_to(jnp.exp(logstds), means.shape)

        action_dist = distrax.MultivariateNormalDiag(loc=means, scale_diag=stds)
        return action_dist

    def __call__(self, obs):
        action_dist = self._get_action_dist(obs)

        # reparameterised sample, so gradients flow to the mean and log_std
        sampled_actions = action_dist.sample(seed=self.rngs())
        log_prob = action_dist.log_prob(sampled_actions)
        actions = jnp.clip(sampled_actions, -1.0, 1.0)

        return actions, log_prob, sampled_actions, action_dist

    def get_log_prob(self, obs, act):
        # dataset actions are evaluated as-is: no atanh / Jacobian is needed because
        # the distribution is not tanh-squashed.
        action_dist = self._get_action_dist(obs)
        log_prob = action_dist.log_prob(act)
        return log_prob

    def action_w_key(self, key, obs, deterministic=False):
        action_dist = self._get_action_dist(obs)

        deterministic_action = action_dist.mean()
        stochastic_action = action_dist.sample(seed=key)

        action = jnp.where(deterministic, deterministic_action, stochastic_action)
        return jnp.clip(action, -1.0, 1.0)

    @functools.partial(jax.jit, static_argnums=0)
    def action_keep_params_static(self, key, obs, deterministic=False):
        return self.action_w_key(key, obs, deterministic)

    def action(self, obs, deterministic=True):
        return self.action_keep_params_static(self.rngs(), obs, deterministic)


class ExpCostModel(nnx.Module):
    def __init__(
        self, rngs, x_dims, hidden_size=256, clip_range=(0.0, 1.0), activation=nnx.elu
    ):
        sizes = [x_dims, hidden_size, hidden_size, 1]
        layers = list()
        for j in range(len(sizes) - 1):
            act = activation if j < len(sizes) - 2 else jax.nn.identity
            affine_layer = nnx.Linear(sizes[j], sizes[j + 1], rngs=rngs)
            layers += [affine_layer, act]
        self.model = nnx.Sequential(*layers)
        self.min, self.max = clip_range

    def __call__(self, x):
        x = jnp.squeeze(self.model(x), axis=-1)
        ret = jax.nn.sigmoid(x)
        ret = jnp.clip(ret, min=self.min, max=self.max)
        return ret


class ContrastiveCostModel(nnx.Module):
    def __init__(self, rngs, x_dims, hidden_size=256):
        sizes = [x_dims, hidden_size, hidden_size, 128]
        layers = list()
        for j in range(len(sizes) - 1):
            act = nnx.elu if j < len(sizes) - 2 else jax.nn.identity
            affine_layer = nnx.Linear(sizes[j], sizes[j + 1], rngs=rngs)
            layers += [affine_layer, act]
        self.encoder = nnx.Sequential(*layers)
        self.projection = nnx.Linear(sizes[-1], 1, rngs=rngs)

    def __call__(self, x):
        z = l2_normalize(self.encoder(x), axis=-1)
        proj_z = jnp.squeeze(self.projection(z), axis=-1)
        cost = jax.nn.sigmoid(proj_z)
        return z, cost


class TdmpcValue(nnx.Module):
    def __init__(self, rngs, x_dim, hidden_size=256):
        zero_init = nnx.initializers.zeros

        self.model = nnx.Sequential(
            nnx.Linear(x_dim, hidden_size, rngs=rngs),
            nnx.LayerNorm(hidden_size, rngs=rngs),
            nnx.elu,
            nnx.Linear(hidden_size, hidden_size, rngs=rngs),
            nnx.elu,
            nnx.Linear(
                hidden_size, 1, kernel_init=zero_init, bias_init=zero_init, rngs=rngs
            ),
        )

    def __call__(self, x):
        return jnp.squeeze(self.model(x), axis=-1)


class EnsembleValue(nnx.Module):
    def __init__(self, rngs, x_dim, hidden_size=256):
        self.v1 = TdmpcValue(rngs, x_dim, hidden_size)
        self.v2 = TdmpcValue(rngs, x_dim, hidden_size)

    def __call__(self, x):
        return self.v1(x), self.v2(x)


def positionalencoding1d(d_model, length):
    """
    Code: https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
    """
    """
    :param d_model: dimension of the model
    :param length: length of positions
    :return: length*d_model position matrix
    """
    if d_model % 2 != 0:
        raise ValueError(
            "Cannot use sin/cos positional encoding with "
            "odd dim (got dim={:d})".format(d_model)
        )
    pe = np.zeros((length, d_model), dtype=np.float32)
    position = np.expand_dims(np.arange(0, length), axis=1)
    div_term = np.exp((np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)))
    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)
    pe = np.expand_dims(pe, axis=0)
    return jnp.array(pe)


class TransformerBlock(nnx.Module):
    """
    Code: https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html
    """

    def __init__(
        self,
        rngs,
        d_model,
        liner_features,
        num_heads,
        do_layer_norm=True,
        do_residual=True,
        rate=0.3,
    ):
        self.attn = nnx.MultiHeadAttention(num_heads, d_model, decode=False, rngs=rngs)
        self.dp1 = nnx.Dropout(rate=rate, rngs=rngs)
        self.ln1 = nnx.LayerNorm(d_model, rngs=rngs)
        self.ff = nnx.Sequential(
            nnx.Linear(d_model, liner_features, rngs=rngs),
            nnx.gelu,
            nnx.Linear(liner_features, d_model, rngs=rngs),
        )
        self.dp2 = nnx.Dropout(rate=rate, rngs=rngs)
        self.ln2 = nnx.LayerNorm(d_model, rngs=rngs)
        self.do_layer_norm = do_layer_norm
        self.do_residual = do_residual

    def maybe_layer_norm(self, ln, x):
        if self.do_layer_norm:
            x = ln(x)
        return x

    def maybe_residual(self, prev_x, x):
        if self.do_residual:
            x = prev_x + x
        return x

    def __call__(self, x, mask=None, training=False):
        # x shape: batch x horizon x d_model

        # layer norm: ln1(x)
        ln_x = self.maybe_layer_norm(self.ln1, x)
        attn_x = self.dp1(self.attn(ln_x, mask=mask), deterministic=not training)
        # residual connection: x + attn_x
        x = self.maybe_residual(x, attn_x)

        # layer norm: ln2(x)
        ln_x = self.maybe_layer_norm(self.ln2, x)
        ff_x = self.dp2(self.ff(ln_x), deterministic=not training)
        # residual connection: x + ff_x
        x = self.maybe_residual(x, ff_x)
        return x


class TransformerEmbedding(nnx.Module):
    def __init__(
        self,
        rngs,
        obs_dim,
        act_dim,
        horizon,
        embd_dim=128,
        num_heads=4,
        num_attentions=1,
        do_layer_norm=True,
        do_residual=True,
        input_layer_norm=False,
        attention_type="pool",
    ):
        """
        Optional additions (all off by default, so default models and their
        checkpoints are unchanged):
          input_layer_norm: LayerNorm on the token embeddings (encoder + position)
              before the transformer blocks, as in Preference Transformer
              (Kim et al., ICLR 2023).
          attention_type: how per-step scores are pooled into the segment score.
              "pool": one learned query vector, w_j = softmax_j(a . z_j) (default).
              "pref_attn": Preference Transformer's preference attention layer,
                  w_j = mean_i softmax_j(q_i . k_j / sqrt(d)), with q, k projected
                  from z.
              "last": no learned pooling, all weight on the last step,
                  w_j = 1[j == H - 1] (score = last step's similarity).
        """
        if attention_type not in ("pool", "pref_attn", "last"):
            raise ValueError(
                "attention_type must be 'pool', 'pref_attn' or 'last', "
                f"got {attention_type}"
            )
        self.horizon = horizon
        self.encoder = nnx.Linear(obs_dim + act_dim, embd_dim, rngs=rngs)
        # self.pos_encoding = positionalencoding1d(embd_dim, horizon)
        self.pos_embedding = nnx.Embed(
            num_embeddings=horizon, features=embd_dim, rngs=rngs
        )
        self.mask = jnp.tril(jnp.ones((horizon, horizon)))  # causal mask
        linear_features = 4 * embd_dim
        self.transformer_blocks = tuple(
            [
                TransformerBlock(
                    rngs=rngs,
                    d_model=embd_dim,
                    liner_features=linear_features,
                    num_heads=num_heads,
                    do_layer_norm=do_layer_norm,
                    do_residual=do_residual,
                )
                for _ in range(num_attentions)
            ]
        )
        self.attention = nnx.Linear(embd_dim, 1, rngs=rngs)

        # Optional modules are created last and only when enabled, so the random
        # initialisation of the default model is identical to before.
        self.embd_dim = embd_dim
        self.attention_type = attention_type
        self.input_ln = (
            nnx.LayerNorm(embd_dim, rngs=rngs) if input_layer_norm else None
        )
        self.pref_attention = (
            nnx.Linear(embd_dim, 2 * embd_dim, rngs=rngs)
            if attention_type == "pref_attn"
            else None
        )

    def z(self, x, normalize_z=True, training=True):
        # ensure x: batch X horizon X obs_act_dim
        x = self.encoder(x)
        positions = jnp.arange(x.shape[1])[None, :]  # (1, Horizon)
        x += self.pos_embedding(positions)
        if self.input_ln is not None:
            x = self.input_ln(x)
        for transformer in self.transformer_blocks:
            x = transformer(x, self.mask, training)

        if normalize_z:
            x = l2_normalize(x, axis=-1)

        # batch X horizon X embd_dim
        return x

    def get_pool_weights(self, z):
        # horizon: mask first half of the trajectory
        second_half = jnp.arange(self.horizon) > self.horizon // 2
        if self.attention_type == "pref_attn":
            # Preference Transformer's preference attention layer: per-step query
            # and key, bidirectional softmax over (second-half) keys, then the
            # attention matrix is averaged over (second-half) queries.
            q, k = jnp.split(self.pref_attention(z), 2, axis=-1)
            # batch X horizon(query) X horizon(key)
            attn_logits = jnp.einsum("bid,bjd->bij", q, k) / jnp.sqrt(self.embd_dim)
            attn_logits = attn_logits + (1.0 - second_half)[None, None, :] * -1e9
            attn = jax.nn.softmax(attn_logits, axis=-1)
            query_mask = second_half.astype(attn.dtype)
            # batch X horizon(key); rows sum to 1
            attn_weights = jnp.einsum("bij,i->bj", attn, query_mask) / query_mask.sum()
        elif self.attention_type == "pool":
            # batch X horizon
            attn_logits = self.attention(z).squeeze(axis=-1)
            attn_logits = attn_logits + (1.0 - second_half) * -1e9
            attn_weights = jax.nn.softmax(attn_logits, axis=-1)
        elif self.attention_type == "last":
            # all weight on the last (s, a) pair: under the causal mask it is the
            # only step whose embedding has seen the whole trajectory
            batch, horizon, _ = z.shape
            last_sa_pair = (jnp.arange(horizon) == horizon - 1).astype(z.dtype)
            # batch X horizon
            attn_weights = jnp.broadcast_to(last_sa_pair, (batch, horizon))
        else:
            raise ValueError(f"Unknown attention_type: {self.attention_type}")
        return attn_weights

    def get_score(self, x, ztarget, normalize_z=True, training=True):
        # batch X horizon X embd_dim
        # raw (unnormalized) hidden states feed the pooling weights
        raw_z = self.z(x, normalize_z=False, training=training)
        z = l2_normalize(raw_z, axis=-1) if normalize_z else raw_z
        # batch X horizon
        traj_score = jnp.einsum("ijk,ijk->ij", z, ztarget)
        # batch X horizon
        attn_weights = self.get_pool_weights(raw_z)
        # batch
        score = jnp.einsum("ij,ij->i", attn_weights, traj_score)
        return score


class TransformerEmbeddingNoProjection(TransformerEmbedding):
    def __init__(
        self,
        rngs,
        obs_dim,
        act_dim,
        horizon,
        embd_dim=128,
        num_heads=4,
        num_attentions=1,
        do_layer_norm=True,
        do_residual=True,
        **kwargs,
    ):
        super().__init__(
            rngs,
            obs_dim,
            act_dim,
            horizon,
            embd_dim,
            num_heads,
            num_attentions,
            do_layer_norm,
            do_residual,
            **kwargs,
        )
        self.pre_score = nnx.Sequential(
            nnx.Linear(embd_dim, embd_dim, rngs=rngs),
            nnx.elu,
            nnx.Linear(embd_dim, 1, rngs=rngs),
        )

    def get_score(self, x, ztarget, normalize_z=True, training=True):
        del ztarget
        # batch X horizon X embd_dim
        raw_z = self.z(x, normalize_z=False, training=training)
        z = l2_normalize(raw_z, axis=-1) if normalize_z else raw_z
        # batch X horizon
        attn_weights = self.get_pool_weights(raw_z)
        # batch x embd_dim
        z = jnp.einsum("ijk,ij->ik", z, attn_weights)
        # batch
        score = nnx.tanh(self.pre_score(z).squeeze(axis=-1))
        return score


class TransformerEmbeddingCostant(TransformerEmbedding):
    def __init__(
        self,
        rngs,
        obs_dim,
        act_dim,
        horizon,
        embd_dim=128,
        num_heads=4,
        num_attentions=1,
        do_layer_norm=True,
        do_residual=True,
        **kwargs,
    ):
        super().__init__(
            rngs,
            obs_dim,
            act_dim,
            horizon,
            embd_dim,
            num_heads,
            num_attentions,
            do_layer_norm,
            do_residual,
            **kwargs,
        )
        direction = jax.random.normal(rngs(), shape=(embd_dim,), dtype=jnp.float32)
        self.unit_direction = l2_normalize(direction, axis=-1)
        self.embd_dim = embd_dim

    def get_score(self, x, ztarget, normalize_z=True, training=True):
        del ztarget
        batch, horizon, _ = x.shape
        ztarget = jnp.broadcast_to(
            self.unit_direction, shape=(batch, horizon, self.embd_dim)
        )
        return super().get_score(x, ztarget, normalize_z, training)
