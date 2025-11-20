from typing import NamedTuple, Any

import jax
import jax.numpy as jnp
from jax import Array
from flax import nnx, struct
import optax
import matplotlib.pyplot as plt
import os

"""Pure-JAX CartPole-v1 environment (no gym / gymnax dependency). Inspired by Gymnax implementation (https://github.com/RobertTLange/gymnax/blob/main/gymnax/environments/classic_control/cartpole.py)"""

PRNGKey = jax.Array

class Discrete:
    """Simple discrete space, similar to gym/gymnax Discrete."""

    def __init__(self, n: int):
        self.n = int(n)
        self.shape = ()
        self.dtype = jnp.int32

    def sample(self, key: PRNGKey) -> jax.Array:
        return jax.random.randint(
            key,
            shape=(),
            minval=0,
            maxval=self.n,
            dtype=self.dtype,
        )


class Box:
    """Simple continuous box space."""

    def __init__(self, low, high, shape=None, dtype=jnp.float32):
        low = jnp.array(low, dtype=dtype)
        high = jnp.array(high, dtype=dtype)
        if shape is None:
            shape = low.shape
        self.low = low
        self.high = high
        self.shape = tuple(shape)
        self.dtype = dtype

    def sample(self, key: PRNGKey) -> jax.Array:
        return jax.random.uniform(
            key,
            shape=self.shape,
            minval=self.low,
            maxval=self.high,
            dtype=self.dtype,
        )


class Dict:
    """Dictionary of spaces."""

    def __init__(self, spaces: dict[str, Any]):
        self.spaces = spaces

@struct.dataclass
class EnvState:
    x: jax.Array
    x_dot: jax.Array
    theta: jax.Array
    theta_dot: jax.Array
    time: jax.Array


@struct.dataclass
class EnvParams:
    gravity: float = 9.8
    masscart: float = 1.0
    masspole: float = 0.1
    length: float = 0.5  # actually half the pole length
    force_mag: float = 10.0
    tau: float = 0.02  # seconds between state updates

    theta_threshold_radians: float = 12 * 2 * jnp.pi / 360.0
    x_threshold: float = 2.4

    # v1 uses 500 steps per episode (v0 used 200)
    max_steps_in_episode: int = 500


class CartPole:
    """JAX implementation of CartPole-v1 environment.

    - Pure functional API (no mutable state on the Python side).
    - Fully jittable, vmappable, and scan-able.
    - Very close to the OpenAI Gym / gymnax CartPole dynamics.
    """

    def __init__(self):
        self.obs_shape = (4,)

    @property
    def default_params(self) -> EnvParams:
        """Default environment parameters for CartPole-v1."""
        return EnvParams()

    def step_env(
        self,
        key: PRNGKey,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[str, Any]]:
        """Performs one environment step.

        Args:
            key: PRNGKey (not used here but kept for API compatibility).
            state: current EnvState.
            action: 0 or 1 (left / right).
            params: EnvParams.

        Returns:
            obs, next_state, reward, done, info
        """
        del key

        # Reward depends on whether previous state was terminal
        prev_terminal = self.is_terminal(state, params)

        # Convert action to JAX array (0 or 1)
        action = jnp.asarray(action, dtype=jnp.float32)

        # Derived params (computed here so they stay consistent if you
        # ever change masscart/masspole/length at runtime).
        total_mass = params.masscart + params.masspole
        polemass_length = params.masspole * params.length

        # Force is either -force_mag or +force_mag
        # action=0 -> -force_mag, action=1 -> +force_mag
        force = params.force_mag * action - params.force_mag * (1.0 - action)

        costheta = jnp.cos(state.theta)
        sintheta = jnp.sin(state.theta)

        temp = (force + polemass_length * state.theta_dot**2 * sintheta) / total_mass
        thetaacc = (params.gravity * sintheta - costheta * temp) / (
            params.length
            * (4.0 / 3.0 - params.masspole * costheta**2 / total_mass)
        )
        xacc = temp - polemass_length * thetaacc * costheta / total_mass

        # Euler integration
        x = state.x + params.tau * state.x_dot
        x_dot = state.x_dot + params.tau * xacc
        theta = state.theta + params.tau * state.theta_dot
        theta_dot = state.theta_dot + params.tau * thetaacc

        # Reward is based on termination of *previous* state
        reward = 1.0 - prev_terminal.astype(jnp.float32)

        # Update state and compute termination for new state
        new_state = EnvState(
            x=x,
            x_dot=x_dot,
            theta=theta,
            theta_dot=theta_dot,
            time=state.time + jnp.array(1, dtype=jnp.int32),
        )
        done = self.is_terminal(new_state, params)

        obs = self.get_obs(new_state)

        # If you want the env to be non-differentiable, stop gradients here.
        obs = jax.lax.stop_gradient(obs)
        new_state = jax.tree_util.tree_map(jax.lax.stop_gradient, new_state)

        return (
            obs,
            new_state,
            jnp.asarray(reward, dtype=jnp.float32),
            done,
            {"discount": self.discount(new_state, params)},
        )

    def reset_env(self, key: PRNGKey, params: EnvParams) -> tuple[jax.Array, EnvState]:
        """Reset environment state.

        Returns:
            obs, state
        """
        init_state_vec = jax.random.uniform(
            key, minval=-0.05, maxval=0.05, shape=(4,)
        )
        state = EnvState(
            x=init_state_vec[0],
            x_dot=init_state_vec[1],
            theta=init_state_vec[2],
            theta_dot=init_state_vec[3],
            time=jnp.array(0, dtype=jnp.int32),
        )
        obs = self.get_obs(state)
        return obs, state

    def step(
        self,
        key: PRNGKey,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams | None = None,
    ):
        """Step with optional params (defaults to self.default_params)."""
        if params is None:
            params = self.default_params
        return self.step_env(key, state, action, params)

    def reset(
        self,
        key: PRNGKey,
        params: EnvParams | None = None,
    ) -> tuple[jax.Array, EnvState]:
        """Reset with optional params (defaults to self.default_params)."""
        if params is None:
            params = self.default_params
        return self.reset_env(key, params)

    def init(
        self,
        key: PRNGKey,
        params: EnvParams | None = None,
    ) -> EnvState:
        """Gymnax-style init: returns state only (no observation)."""
        if params is None:
            params = self.default_params
        _, state = self.reset_env(key, params)
        return state

    def get_obs(
        self,
        state: EnvState,
        params: EnvParams | None = None,
        key: PRNGKey | None = None,
    ) -> jax.Array:
        """Construct observation from state."""
        del params, key  # unused, kept for API compatibility
        return jnp.stack(
            [state.x, state.x_dot, state.theta, state.theta_dot],
            axis=-1,
        )

    def is_terminal(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Check whether state is terminal."""
        done_x = jnp.logical_or(
            state.x < -params.x_threshold,
            state.x > params.x_threshold,
        )
        done_theta = jnp.logical_or(
            state.theta < -params.theta_threshold_radians,
            state.theta > params.theta_threshold_radians,
        )
        done_steps = state.time >= params.max_steps_in_episode
        done = jnp.logical_or(jnp.logical_or(done_x, done_theta), done_steps)
        return done

    def discount(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Standard terminal-absorbing discount."""
        done = self.is_terminal(state, params).astype(jnp.float32)
        return 1.0 - done

    @property
    def name(self) -> str:
        """Environment name."""
        return "CartPole-v1"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 2

    def action_space(self, params: EnvParams | None = None) -> Discrete:
        """Action space of the environment."""
        del params
        return Discrete(2)

    def observation_space(self, params: EnvParams | None = None) -> Box:
        """Observation space of the environment."""
        if params is None:
            params = self.default_params
        high = jnp.array(
            [
                params.x_threshold * 2.0,
                jnp.finfo(jnp.float32).max,
                params.theta_threshold_radians * 2.0,
                jnp.finfo(jnp.float32).max,
            ],
            dtype=jnp.float32,
        )
        return Box(-high, high, (4,), dtype=jnp.float32)

    def state_space(self, params: EnvParams | None = None) -> Dict:
        """State space of the environment."""
        if params is None:
            params = self.default_params
        high = jnp.array(
            [
                params.x_threshold * 2.0,
                jnp.finfo(jnp.float32).max,
                params.theta_threshold_radians * 2.0,
                jnp.finfo(jnp.float32).max,
            ],
            dtype=jnp.float32,
        )
        return Dict(
            {
                "x": Box(-high[0], high[0], (), jnp.float32),
                "x_dot": Box(-high[1], high[1], (), jnp.float32),
                "theta": Box(-high[2], high[2], (), jnp.float32),
                "theta_dot": Box(-high[3], high[3], (), jnp.float32),
                "time": Discrete(params.max_steps_in_episode + 1),
            }
        )
    def render(
        self,
        state: EnvState,
        params: EnvParams | None = None,
        screen_height: int = 400,
        screen_width: int = 600,
    ) -> jax.Array:
        """Pure-JAX RGB render of the CartPole state.
        
        Returns:
            (H, W, 3) uint8 image array.
        """
        if params is None:
            params = self.default_params

        H = int(screen_height)
        W = int(screen_width)

        # ----------------------------------------------------------------------------
        # Coordinate grid (image space, y downwards, x rightwards)
        # ----------------------------------------------------------------------------
        ys = jnp.arange(H, dtype=jnp.float32)  # rows
        xs = jnp.arange(W, dtype=jnp.float32)  # cols
        grid_y = ys[:, None]                   # (H,1)
        grid_x = xs[None, :]                   # (1,W)

        # Background: white
        img = jnp.ones((H, W, 3), dtype=jnp.float32) * 255.0

        def paint(mask: jax.Array, color_rgb, base_img: jax.Array) -> jax.Array:
            """Paint color on base_img where mask is True."""
            color = jnp.array(color_rgb, dtype=jnp.float32)
            return jnp.where(mask[..., None], color, base_img)

        # ----------------------------------------------------------------------------
        # Map world x (state.x in [-x_threshold, x_threshold]) to pixel x
        # ----------------------------------------------------------------------------
        x_threshold = jnp.asarray(params.x_threshold, dtype=jnp.float32)
        world_width = 2.0 * x_threshold
        scale = jnp.asarray(W, jnp.float32) / world_width

        cartwidth = 50.0
        cartheight = 30.0
        polewidth = 10.0
        polelen = scale * (2.0 * jnp.asarray(params.length, jnp.float32))
        axleoffset = cartheight / 4.0

        # Cart horizontal position
        cartx = state.x * scale + jnp.asarray(W, jnp.float32) / 2.0

        # Use "top-of-cart" y coordinate like Gym (but in image coordinates)
        cart_top = jnp.asarray(H, jnp.float32) * 0.75
        cart_bottom = cart_top + cartheight
        cart_center_y = (cart_top + cart_bottom) / 2.0

        # ----------------------------------------------------------------------------
        # Track (ground) line
        # ----------------------------------------------------------------------------
        ground_y = cart_bottom + 5.0
        ground_mask = jnp.abs(grid_y - ground_y) <= 0.5
        img = paint(ground_mask, (0, 0, 0), img)

        # ----------------------------------------------------------------------------
        # Cart rectangle
        # ----------------------------------------------------------------------------
        cart_left = cartx - cartwidth / 2.0
        cart_right = cartx + cartwidth / 2.0

        in_cart = (
            (grid_x >= cart_left)
            & (grid_x <= cart_right)
            & (grid_y >= cart_top)
            & (grid_y <= cart_bottom)
        )
        img = paint(in_cart, (0, 0, 0), img)

        # ----------------------------------------------------------------------------
        # Pole as a rotated rectangle around pivot at top center of cart
        # ----------------------------------------------------------------------------
        pivot_x = cartx
        pivot_y = cart_top + axleoffset

        # Direction of the pole. In the dynamics, theta=0 is vertical;
        # here we define an angle so that theta=0 means "pole straight up".
        angle = state.theta - jnp.pi / 2.0  # rotate so 0 => pointing up
        ux = jnp.cos(angle)                 # pole direction x
        uy = jnp.sin(angle)                 # pole direction y

        # Vector from pivot to each pixel
        vx = grid_x - pivot_x
        vy = grid_y - pivot_y

        # Projection of each pixel onto pole axis (0 at pivot)
        proj = vx * ux + vy * uy
        # Perpendicular distance from pole axis
        perp = vx * uy - vy * ux

        half_width = polewidth / 2.0
        in_pole = (
            (proj >= 0.0)
            & (proj <= polelen)
            & (jnp.abs(perp) <= half_width)
        )

        # Pole color (similar to Gym's brownish pole)
        img = paint(in_pole, (202, 152, 101), img)

        # ----------------------------------------------------------------------------
        # Axle (circle at pivot)
        # ----------------------------------------------------------------------------
        axle_radius = polewidth / 2.0
        dx = grid_x - pivot_x
        dy = grid_y - pivot_y
        in_axle = dx**2 + dy**2 <= axle_radius**2

        img = paint(in_axle, (129, 132, 203), img)

        # Clip and cast
        img = jnp.clip(img, 0.0, 255.0)
        return img.astype(jnp.uint8)

# ---------------------------------------------------------------------------
# PPO hp
# ---------------------------------------------------------------------------

value_coef = 0.5
eps_clip   = 0.2
gamma      = 0.99

B = 64    # number of parallel environments
T = 500   # rollout length
epochs = 1000
k_update_iterations = 4

env = CartPole()
params = env.default_params
obs_dim = env.obs_shape[0]        # 4 for CartPole
action_dim = env.num_actions      # 2 for CartPole


class TrainEnvState(NamedTuple):
    """Env state + RNG key for resets, JAX-friendly."""
    env_state: EnvState
    key: Array   # PRNGKey


def init_env_state(key: Array) -> TrainEnvState:
    """Initialize a single environment state with its own RNG."""
    key_reset, key_state = jax.random.split(key)
    # We ignore the initial obs; we can always derive it via env.get_obs.
    _, env_state = env.reset(key_reset, params)
    return TrainEnvState(env_state=env_state, key=key_state)


batched_init = jax.vmap(init_env_state, in_axes=0, out_axes=0)


def get_obs_from_state(s: TrainEnvState) -> Array:
    """Get observation from TrainEnvState (just delegates to env.get_obs)."""
    return env.get_obs(s.env_state)


batched_get_obs = jax.vmap(get_obs_from_state, in_axes=0, out_axes=0)


def step_env_state(
    s: TrainEnvState, action: Array
) -> tuple[TrainEnvState, tuple[Array, Array]]:
    """One environment step with auto-reset when done.

    Returns:
        next_train_state, (reward, done)
    """
    env_state, key = s
    key, key_step, key_reset = jax.random.split(key, 3)

    # Step environment (we ignore obs_next; we use obs_t from state for the policy).
    obs_next, next_env_state, reward, done, info = env.step(
        key_step, env_state, action, params
    )

    # Auto-reset env if done, so training can keep rolling.
    _, reset_env_state = env.reset(key_reset, params)
    final_env_state = jax.lax.cond(
        done,
        lambda _: reset_env_state,
        lambda _: next_env_state,
        operand=None,
    )

    next_state = TrainEnvState(env_state=final_env_state, key=key)
    return next_state, (reward, done)


batched_step = jax.vmap(step_env_state, in_axes=(0, 0), out_axes=(0, 0))
batched_render = jax.vmap(lambda s: env.render(s.env_state), in_axes=0)

class FeedForwardNN(nnx.Module):
    def __init__(self, din: int, dout: int, *, rngs=nnx.Rngs):
        self.linear1 = nnx.Linear(in_features=din, out_features=64, rngs=rngs)
        self.linear2 = nnx.Linear(in_features=64, out_features=64, rngs=rngs)
        self.linear3 = nnx.Linear(in_features=64, out_features=dout, rngs=rngs)

    # vmap over batch dimension of obs
    @nnx.vmap(in_axes=(None, 0), out_axes=0)
    def __call__(self, obs: Array):
        h1 = nnx.relu(self.linear1(obs))
        h2 = nnx.relu(self.linear2(h1))
        return self.linear3(h2)


rngs = nnx.Rngs(0)
actor  = FeedForwardNN(din=obs_dim, dout=action_dim, rngs=rngs)
critic = FeedForwardNN(din=obs_dim, dout=1,          rngs=rngs)

tx = optax.adam(3e-4)
opt_actor  = nnx.Optimizer(actor,  tx, wrt=nnx.Param)
opt_critic = nnx.Optimizer(critic, tx, wrt=nnx.Param)

@nnx.scan(in_axes=(nnx.Carry, 0, 0), out_axes=(nnx.Carry, 0), reverse=True)
def _rtg_scan(carry, r_t, d_t):
    """
    carry, r_t, d_t are (B,) slices. reverse=True scans from T-1->0.
    """
    carry = r_t + gamma * carry * (1.0 - d_t)  # cut chain at terminals
    return carry, carry


def reward_to_go_with_dones(rewards: Array, dones: Array) -> Array:
    """
    rewards, dones: (T,B) -> rtg: (T,B) with (1-done) gating.
    """
    r = rewards.astype(jnp.float32)
    d = dones.astype(jnp.float32)
    _, rtg = _rtg_scan(jnp.zeros_like(r[0]), r, d)
    return rtg

def episode_stats_from_rollout(cum_rew: Array, cum_done: Array):
    """
    cum_rew, cum_done: (T,B)
    Returns:
      avg_episode_reward, avg_episode_length, num_episodes
    Includes all episodes that terminate within the T-step rollout (across all B envs).
    """
    T_, B_ = cum_rew.shape
    r = cum_rew.astype(jnp.float32)
    d = cum_done.astype(jnp.float32)

    # Scan to accumulate return within an episode and reset at done.
    def ret_scan(carry, inputs):
        ret_carry, len_carry = carry       # (B,), (B,)
        r_t, d_t = inputs                  # (B,), (B,)

        ret_carry_new = ret_carry + r_t
        len_carry_new = len_carry + 1.0

        # These are the episode return/length *at* this timestep (before reset).
        ret_t = ret_carry_new
        len_t = len_carry_new

        # Reset after done
        ret_carry_next = ret_carry_new * (1.0 - d_t)
        len_carry_next = len_carry_new * (1.0 - d_t)

        return (ret_carry_next, len_carry_next), (ret_t, len_t)

    (_, _), (all_rets, all_lens) = jax.lax.scan(
        ret_scan,
        (jnp.zeros_like(r[0]), jnp.zeros_like(r[0])),
        (r, d),
    )
    # all_rets, all_lens: (T,B)

    done_mask = cum_done
    sum_ep_returns = jnp.where(done_mask, all_rets, 0.0).sum()
    sum_ep_lengths = jnp.where(done_mask, all_lens, 0.0).sum()
    num_episodes = done_mask.sum()

    avg_episode_reward = sum_ep_returns / jnp.maximum(num_episodes, 1)
    avg_episode_length = sum_ep_lengths / jnp.maximum(num_episodes, 1)

    return avg_episode_reward, avg_episode_length, num_episodes


@nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
def train_epoch(carry, _):
    actor, critic, opt_actor, opt_critic, rngs = carry

    # New keys for this epoch's parallel envs
    epoch_key = rngs()
    keys = jax.random.split(epoch_key, B)

    # Initialize envs
    init_states = batched_init(keys)

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def roll(carry, _):
        actor, rngs, states = carry

        # s_t -> obs_t
        obs_t = batched_get_obs(states)                     # (B, obs_dim)
        logits_t = actor(obs_t.astype(jnp.float32))         # (B, action_dim)

        # Sample actions from policy
        key = rngs()
        actions = jax.random.categorical(key, logits_t, axis=-1)  # (B,)
        logp_t = jax.nn.log_softmax(logits_t, axis=-1)            # (B, action_dim)
        old_lp_t = logp_t[jnp.arange(actions.shape[0]), actions]  # (B,)

        # Step env (with auto-reset)
        next_states, (rew, done) = batched_step(states, actions)  # rew, done: (B,)

        return (actor, rngs, next_states), (obs_t, rew, done, actions, old_lp_t)

    (_, out) = roll((actor, rngs, init_states), jnp.arange(T))
    (cum_obs, cum_rew, cum_done, cum_actions, cum_chosen_logp) = out  # shapes: (T,B,...)

    # Reward-to-go / returns
    rew_to_go = reward_to_go_with_dones(cum_rew, cum_done)           # (T,B)

    # Flatten time & batch: (T,B,obs_dim) -> (TB, obs_dim)
    T_, B_, obs_d = cum_obs.shape
    obs_flat = cum_obs.reshape(T_ * B_, obs_d)                       # (TB, obs_dim)
    returns = rew_to_go.reshape(T_ * B_)                             # (TB,)
    acts = cum_actions.reshape(T_ * B_)                              # (TB,)
    old_logp = cum_chosen_logp.reshape(T_ * B_)                      # (TB,)

    # Critic predictions (for advantage) with current critic params
    values = critic(obs_flat).squeeze(-1)                            # (TB,)

    # Advantages (then normalized)
    adv = returns - values
    adv_normalized = (adv - adv.mean()) / (adv.std() + 1e-8)

    # Normalization stats for returns (for value loss stabilization)
    returns_mean = returns.mean()
    returns_std = returns.std() + 1e-8

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def ppo_update(carry, _):
        actor, critic, opt_actor, opt_critic = carry

        def loss_fn(a, c):
            logits = a(obs_flat)                                     # (TB, action_dim)
            logp = jax.nn.log_softmax(logits, axis=-1)               # (TB, action_dim)
            curr_lp = logp[jnp.arange(acts.size), acts]              # (TB,)
            ratio = jnp.exp(curr_lp - old_logp)                      # (TB,)

            surr1 = ratio * adv_normalized
            surr2 = jnp.clip(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_normalized
            policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))

            v_pred = c(obs_flat).squeeze(-1)                         # (TB,)

            # ----- Normalized returns for stable value loss -----
            returns_norm = (returns - returns_mean) / returns_std
            v_pred_norm  = (v_pred  - returns_mean) / returns_std
            value_loss = 0.5 * jnp.mean((returns_norm - v_pred_norm) ** 2)

            total = policy_loss + value_coef * value_loss
            return total, (policy_loss, value_loss)

        (grads_a, grads_c), (act_loss, value_loss) = nnx.grad(
            loss_fn, argnums=(0, 1), has_aux=True
        )(actor, critic)

        # Optional diagnostics: grad norms
        grad_norm_a = jnp.sqrt(
            sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads_a))
        )
        grad_norm_c = jnp.sqrt(
            sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads_c))
        )

        # NNX Optimizer updates (module + grads)
        opt_actor.update(grads_a)
        opt_critic.update(grads_c)

        total_loss = act_loss + value_coef * value_loss
        return (actor, critic, opt_actor, opt_critic), (
            total_loss,
            act_loss,
            value_loss,
            grad_norm_a,
            grad_norm_c,
        )

    (actor, critic, opt_actor, opt_critic), (
        totals,
        acts_loss,
        vals_loss,
        grad_norms_a,
        grad_norms_c,
    ) = ppo_update(
        (actor, critic, opt_actor, opt_critic),
        jnp.arange(k_update_iterations),
    )

    avg_episode_reward, avg_episode_length, num_episodes = episode_stats_from_rollout(
        cum_rew, cum_done
    )

    # "Success rate": fraction of envs that had at least one episode end in this rollout
    num_envs_with_done = jnp.sum(jnp.any(cum_done, axis=0))
    success_rate = num_envs_with_done / B

    # Max episode reward among completed episodes
    # (approximate: use avg reward * length; or we can derive from episode_stats if needed)
    # Here we estimate by: max return over T steps treating each step as 1 reward.
    max_episode_reward = avg_episode_reward  # for CartPole with r=1/step, these track length

    # Entropy of action distribution on first rollout timestep
    final_logits = actor(cum_obs[0])                      # (B, action_dim)
    action_probs = jax.nn.softmax(final_logits, axis=-1)
    action_entropy = -jnp.sum(
        action_probs * jnp.log(action_probs + 1e-8),
        axis=-1,
    ).mean()

    grad_norm_actor = grad_norms_a.mean()
    grad_norm_critic = grad_norms_c.mean()

    return (actor, critic, opt_actor, opt_critic, rngs), (
        totals,
        acts_loss,
        vals_loss,
        avg_episode_reward,
        avg_episode_length,
        success_rate,
        max_episode_reward,
        action_entropy,
        grad_norm_actor,
        grad_norm_critic,
    )


(carry_out, logs) = train_epoch(
    (actor, critic, opt_actor, opt_critic, rngs),
    jnp.arange(epochs),
)

final_actor, final_critic, final_opt_actor, final_opt_critic, final_rngs = carry_out
(
    epoch_total_losses,
    epoch_act_losses,
    epoch_value_losses,
    epoch_avg_rewards,
    epoch_avg_lengths,
    epoch_success_rates,
    epoch_max_rewards,
    epoch_action_entropy,
    epoch_grad_norm_actor,
    epoch_grad_norm_critic,
) = logs

print("done training")


## save loss curve plots

if not os.path.exists("./plots"):
    os.makedirs("./plots")
plt.title("Total Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.plot(epoch_total_losses)
plt.savefig("./plots/total_loss.png", bbox_inches="tight")
plt.close()

plt.title("Average Reward")
plt.xlabel("Epoch")
plt.ylabel("Reward")
plt.plot(epoch_avg_rewards)
plt.savefig("./plots/avg_reward.png", bbox_inches="tight")
plt.close()
plt.title("Average Length")
plt.xlabel("Epoch")
plt.ylabel("Length")
plt.plot(epoch_avg_lengths)
plt.savefig("./plots/avg_length.png", bbox_inches="tight")
plt.close()

# eval policy

B_eval = 4           # number of eval envs
T_eval = 200         # rollout length
rng_eval = final_rngs  # reuse RNG container

keys_eval = jax.random.split(rng_eval(), B_eval)
init_eval_states = batched_init(keys_eval)

@nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
def eval_roll(carry, _):
    actor, rngs, states = carry

    obs_t = batched_get_obs(states)                    # (B_eval, obs_dim)
    logits_t = actor(obs_t.astype(jnp.float32))        # deterministic
    actions = jnp.argmax(logits_t, axis=-1)            # no sampling, purely greedy

    next_states, (rew, done) = batched_step(states, actions)

    return (actor, rngs, next_states), (states, actions, rew, done)


(actor_eval, rngs_eval, final_eval_states), (eval_states, eval_actions,
                                             eval_rew, eval_done) = eval_roll(
    (final_actor, rng_eval, init_eval_states),
    jnp.arange(T_eval)
)
# eval_states shape: (T_eval, B_eval)

batched_render = jax.vmap(lambda s: env.render(s), in_axes=0)
render_single = lambda s: env.render(s.env_state)
render_batch  = jax.vmap(render_single, in_axes=0, out_axes=0)   # (B,H,W,3)
render_time   = jax.vmap(render_batch, in_axes=0, out_axes=0)    # (T,B,H,W,3)
frames_tb = render_time(eval_states)      # (T_eval, B_eval, H, W, 3)
frames_tb = jnp.asarray(frames_tb)
# save frames as gif
import numpy as np

def four_panel(frame_b):
    # frame_b: (B_eval,H,W,3) where B_eval = 4
    f0, f1, f2, f3 = frame_b
    top  = np.concatenate([f0, f1], axis=1)
    bot  = np.concatenate([f2, f3], axis=1)
    out  = np.concatenate([top, bot], axis=0)
    return out

frames_panel = np.stack([four_panel(np.array(frames_tb[t])) for t in range(T_eval)], axis=0)
import imageio

fps = 60
imageio.mimsave("./plots/cartpole_eval.gif", list(frames_panel), duration=1.0/fps)
print("Saved eval GIF as cartpole_eval.gif")
