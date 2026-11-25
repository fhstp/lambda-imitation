"""Fixed-replay port of the critic from 2e9857b (feat/battleship-b200-sweep)."""

import jax
import jax.numpy as jnp
from flax import nnx

from lambda_imitation.actor_critic import _nnx_data


ATOMS = 51
SUPPORT = (-1.5, 1.5)


class FlashCritic(nnx.Module):
    """Residual RMS blocks with final unit-L2 feature normalization."""

    def __init__(self, features, width, actions, *, rngs):
        self.actions = actions
        self.embed = nnx.Linear(features, width, rngs=rngs)
        self.blocks = _nnx_data([
            (nnx.Linear(width, 4 * width, rngs=rngs), nnx.Linear(4 * width, width, rngs=rngs))
            for _ in range(2)
        ])
        self.output = nnx.Linear(width, actions * ATOMS, rngs=rngs)

    def __call__(self, x):
        def rms(y):
            return y * jax.lax.rsqrt(jnp.mean(y**2, axis=-1, keepdims=True) + 1e-6)

        x = self.embed(x)
        for expand, contract in self.blocks:
            x = x + contract(nnx.relu(rms(expand(rms(x)))))
        x = rms(x)
        x = x * jax.lax.rsqrt(jnp.maximum((x**2).sum(axis=-1, keepdims=True), 1e-16))
        return self.output(x).reshape(*x.shape[:-1], self.actions, ATOMS)


def categorical_mean(logits):
    atoms = jnp.linspace(*SUPPORT, ATOMS, dtype=logits.dtype)
    return (jax.nn.softmax(logits, axis=-1) * atoms).sum(axis=-1)


def two_hot(values):
    """Place each scalar target on its two neighboring support atoms."""
    lo, hi = SUPPORT
    coordinate = (jnp.clip(values, lo, hi) - lo) / (hi - lo) * (ATOMS - 1)
    return jnp.maximum(1 - jnp.abs(coordinate[..., None] - jnp.arange(ATOMS)), 0)
