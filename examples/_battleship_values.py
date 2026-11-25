"""Exact uniform-legal action values from visible Battleship shot histories."""

import json

import numpy as np


def load_prior(path, env):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["rows"], data["cols"], tuple(data["ship_lengths"])) != (env.rows, env.cols, env.ship_lengths):
        raise ValueError("Placement prior does not match the Battleship task")
    ids = [row["board_bits"] for row in data["outcomes"]]
    weights = np.asarray([row["probability"] for row in data["outcomes"]], dtype=float)
    if (not ids or any(not isinstance(x, int) or not 0 < x < 1 << env.num_actions
                       or x.bit_count() != sum(env.ship_lengths) for x in ids)
            or not np.all(np.isfinite(weights) & (weights > 0)) or abs(weights.sum() - 1) > 1e-12):
        raise ValueError("Invalid placement prior")
    boards, rows = np.unique(ids, return_inverse=True)
    return boards, np.bincount(rows, weights=weights) / weights.sum()


def continuation_values(cells, ship_cells, gamma):
    """Uniform continuation depends only on how many cells and hits remain."""
    value = np.zeros((cells + 1, ship_cells + 1))
    hit = value.copy()
    miss = value.copy()
    for n in range(1, cells + 1):
        for k in range(1, min(n, ship_cells) + 1):
            hit[n, k] = cells if k == 1 else -1 + gamma * value[n - 1, k - 1]
            # A miss is impossible when all remaining cells are occupied.
            if k < n:
                miss[n, k] = -1 + gamma * value[n - 1, k]
            value[n, k] = (k * hit[n, k] + (n - k) * miss[n, k]) / n
    return value, hit, miss


def exact_values(prior, known_hits, legal, valid, ship_cells, gamma):
    """Apply Bayes to past hits and misses only; zero all non-legal slots."""
    boards, weights = prior
    cells = legal.shape[-1]
    cell_bits = 1 << np.arange(cells)
    occupied = (boards[:, None] & cell_bits) != 0
    available = legal[valid]
    hits = known_hits[valid].astype(bool)
    h = hits @ cell_bits
    m = (~(hits | available)) @ cell_bits
    n, k = available.sum(-1), ship_cells - hits.sum(-1)
    if np.any(hits & available) or np.any((k < 1) | (k > n)):
        raise ValueError("Invalid active Battleship history")
    _, hit, miss = continuation_values(cells, ship_cells, gamma)
    result = np.zeros(legal.shape)
    flat = np.empty(available.shape)
    # Bound the temporary posterior array independently of the replay size.
    for start in range(0, len(h), 1024):
        s = slice(start, start + 1024)
        consistent = ((boards & h[s, None]) == h[s, None]) & ((boards & m[s, None]) == 0)
        mass = consistent * weights
        total = mass.sum(axis=-1, keepdims=True)
        if np.any(total == 0):
            raise ValueError("A visible history is impossible under the placement prior")
        p_hit = np.clip((mass @ occupied) / total, 0, 1)
        flat[s] = p_hit * hit[n[s], k[s], None] + (1 - p_hit) * miss[n[s], k[s], None]
    result[valid] = flat * available
    return result


def layout_groups(prior, seed):
    """Partition unique layouts before drawing any episode in a split."""
    order = np.random.default_rng(seed).permutation(len(prior[0]))
    groups = np.split(order, [7 * len(order) // 10, 17 * len(order) // 20])
    if not all(len(g) for g in groups):
        raise ValueError("Placement prior has too few layouts for three disjoint groups")
    return dict(zip(("train", "validation", "heldout"), groups))


def draw_boards(prior, group, count, seed, shape):
    ids, weights = (a[group] for a in prior)
    bits = np.random.default_rng(seed).choice(ids, size=count, p=weights / weights.sum())
    cells = (bits[:, None] & (1 << np.arange(np.prod(shape)))) != 0
    return cells.reshape(count, *shape).astype(np.int32)
