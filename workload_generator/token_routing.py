"""
Per-token MoE routing generator.

This module is the source of truth for the three traffic patterns used by the
AICB workload generators:

  * uniform : every sender sends the same amount of data to every receiver
  * sparse  : top-k selection matrix with a controllable column sparsity
  * skewed  : Zipf distribution on both the sender and receiver side

It produces, for every MoE layer, the per-token top-k expert assignment
(`topk_ids`) together with an inverted index (expert -> tokens) and the
aggregated sender x expert matrix.  The per-token trace is meant for
*external analysis*; the aggregated matrix / imbalance factors can be used to
scale the SimAI workload message sizes.

Typical standalone usage:

    python -m workload_generator.token_routing \
        --pattern sparse --sparse-s 0.0 \
        --num-senders 64 --num-experts 128 --topk 8 \
        --tokens-per-sender 4096 --hidden-size 7168 \
        --num-layers 80 --layer-mode per_layer --emit-tokens full \
        --out-dir results/routing
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


PATTERNS = ("uniform", "sparse", "skewed")
ASSIGN_MODES = ("stochastic", "balanced")
LAYER_MODES = ("shared", "per_layer")
EMIT_MODES = ("none", "sample", "full")
SPARSE_MODES = ("active_ratio", "column_deviation")
EXPERT_PLACEMENTS = ("contiguous", "round_robin", "random")

# Bounds of the sparse column-sparsity knob, as specified by the user.
SPARSE_S_MIN = -0.6
SPARSE_S_MAX = 0.2


@dataclasses.dataclass
class RoutingConfig:
    """Configuration of a per-token routing run."""

    pattern: str = "uniform"
    num_senders: int = 1          # S, number of EP ranks
    num_experts: int = 1          # E, number of experts
    topk: int = 1                 # K, experts per token
    tokens_per_sender: int = 1    # m, tokens held by one sender
    hidden_size: int = 1          # H
    dtype_bytes: int = 2          # B
    seed: int = 0

    # sparse pattern
    sparse_mode: str = "active_ratio"
    sparse_s: float = 0.0
    hot_experts: int = 0

    # skewed pattern
    zipf_alpha_sender: float = 1.0
    zipf_alpha_receiver: float = 1.0
    zipf_q: float = 1.0
    hot_boost: float = 3.0
    sender_receiver_corr: float = 0.0

    # assignment / scope
    assign: str = "stochastic"
    layer_mode: str = "per_layer"
    num_layers: int = 1
    emit_tokens: str = "full"
    token_sample_size: int = 1000
    chunk_size: int = 65536

    # expert -> EP rank placement, used for the communication bottleneck
    expert_placement: str = "contiguous"

    # statistics
    elephant_pct: float = 99.0
    mice_pct: float = 50.0

    def validate(self) -> None:
        if self.pattern not in PATTERNS:
            raise ValueError(f"pattern must be one of {PATTERNS}, got {self.pattern!r}")
        if self.assign not in ASSIGN_MODES:
            raise ValueError(f"assign must be one of {ASSIGN_MODES}, got {self.assign!r}")
        if self.layer_mode not in LAYER_MODES:
            raise ValueError(f"layer_mode must be one of {LAYER_MODES}, got {self.layer_mode!r}")
        if self.emit_tokens not in EMIT_MODES:
            raise ValueError(f"emit_tokens must be one of {EMIT_MODES}, got {self.emit_tokens!r}")
        if self.sparse_mode not in SPARSE_MODES:
            raise ValueError(f"sparse_mode must be one of {SPARSE_MODES}, got {self.sparse_mode!r}")
        if self.expert_placement not in EXPERT_PLACEMENTS:
            raise ValueError(
                f"expert_placement must be one of {EXPERT_PLACEMENTS}, got {self.expert_placement!r}"
            )
        if self.num_senders < 1:
            raise ValueError("num_senders must be >= 1")
        if self.num_experts < 1:
            raise ValueError("num_experts must be >= 1")
        if not 1 <= self.topk <= self.num_experts:
            raise ValueError("topk must satisfy 1 <= topk <= num_experts")
        if self.tokens_per_sender < 1:
            raise ValueError("tokens_per_sender must be >= 1")
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be >= 1")
        if self.dtype_bytes < 1:
            raise ValueError("dtype_bytes must be >= 1")
        if not SPARSE_S_MIN <= self.sparse_s <= SPARSE_S_MAX:
            raise ValueError(
                f"sparse_s must be in [{SPARSE_S_MIN}, {SPARSE_S_MAX}], got {self.sparse_s}"
            )
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------

def _largest_remainder(total: int, weights: np.ndarray) -> np.ndarray:
    """Integer allocation of `total` proportional to `weights`, summing to total."""
    weights = np.asarray(weights, dtype=np.float64)
    if weights.size == 0:
        return np.zeros(0, dtype=np.int64)
    weights = np.clip(weights, 0.0, None)
    s = weights.sum()
    if s <= 0:
        out = np.zeros(weights.size, dtype=np.int64)
        out[0] = total
        return out
    raw = weights / s * total
    base = np.floor(raw).astype(np.int64)
    rem = int(total - base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base), kind="stable")
        base[order[:rem]] += 1
    return base


def _zipf_weights(n: int, alpha: float, q: float) -> np.ndarray:
    """Normalized Zipf weights p_i proportional to 1 / (i + q)^alpha."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if alpha == 0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    ranks = np.arange(n, dtype=np.float64) + float(q)
    w = 1.0 / np.power(ranks, alpha)
    return w / w.sum()


def _gini(values: np.ndarray) -> float:
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = x.size
    if n == 0 or x.sum() <= 0:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2.0 * np.sum(cum) / cum[-1]) / n)


def _cv(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0 or x.mean() == 0:
        return 0.0
    return float(x.std() / x.mean())


# ---------------------------------------------------------------------------
# routing generator
# ---------------------------------------------------------------------------

class TokenRouting:
    """Generate per-token top-k routing for one or more MoE layers."""

    def __init__(self, cfg: RoutingConfig):
        cfg.validate()
        self.cfg = cfg

    # -- per-layer seeds ---------------------------------------------------
    def _layer_seed(self, layer_id: int) -> int:
        # A large odd multiplier keeps per-layer streams independent.
        return int(self.cfg.seed + layer_id * 1_000_003)

    def _rng(self, layer_id: int) -> np.random.Generator:
        return np.random.default_rng(self._layer_seed(layer_id))

    # -- distributions -----------------------------------------------------
    def _active_set(self, rng: np.random.Generator, n_active: int) -> np.ndarray:
        E = self.cfg.num_experts
        n_active = int(max(1, min(n_active, E)))
        hot = int(max(0, min(self.cfg.hot_experts, E)))
        hot = min(hot, n_active)
        if hot >= n_active:
            # the active set is exactly the deterministic hot prefix
            return np.arange(n_active, dtype=np.int64)
        chosen = rng.permutation(E)[:n_active]
        # Always include the configured hot experts.
        hot_ids = np.arange(hot)
        chosen = np.setdiff1d(chosen, hot_ids, assume_unique=False)
        chosen = np.concatenate([hot_ids, chosen[: n_active - hot]])
        return chosen.astype(np.int64)

    def _expert_probs(self, rng: np.random.Generator) -> np.ndarray:
        cfg = self.cfg
        E = cfg.num_experts
        if cfg.pattern == "uniform":
            p = np.ones(E, dtype=np.float64)
        elif cfg.pattern == "sparse":
            if cfg.sparse_mode == "active_ratio":
                # s = -0.6 -> 0% sparse (all experts), s = 0.2 -> 80% sparse.
                column_sparsity = float(np.clip(cfg.sparse_s + 0.6, 0.0, 0.8))
                n_active = int(round(E * (1.0 - column_sparsity)))
                # a token needs K distinct experts, so keep at least K active
                n_active = int(max(cfg.topk, min(n_active, E)))
                active = self._active_set(rng, n_active)
                p = np.zeros(E, dtype=np.float64)
                p[active] = 1.0
            else:
                # Column deviation sigma_j in [-0.6, 0.2], sum(sigma) = 0.
                sigma = rng.uniform(SPARSE_S_MIN, SPARSE_S_MAX, E)
                for _ in range(32):
                    sigma = np.clip(sigma, SPARSE_S_MIN, SPARSE_S_MAX)
                    sigma = sigma - sigma.mean()
                p = np.clip(1.0 - sigma, 1e-9, None)
        else:  # skewed
            p = _zipf_weights(E, cfg.zipf_alpha_receiver, cfg.zipf_q)
            hot = int(max(0, min(cfg.hot_experts, E)))
            if hot > 0:
                p[:hot] *= cfg.hot_boost
        p = np.clip(p, 0.0, None)
        total = p.sum()
        if total <= 0:
            p = np.ones(E, dtype=np.float64)
            total = p.sum()
        return p / total

    def _expert_rank_map(self) -> np.ndarray:
        """Map every expert id to the EP rank that hosts it."""
        cfg = self.cfg
        S, E = cfg.num_senders, cfg.num_experts
        if S == 1:
            return np.zeros(E, dtype=np.int64)
        if cfg.expert_placement == "round_robin":
            return (np.arange(E, dtype=np.int64) % S)
        if cfg.expert_placement == "random":
            rng = np.random.default_rng(cfg.seed)
            return rng.integers(0, S, size=E).astype(np.int64)
        # contiguous, balanced split
        base, rem = divmod(E, S)
        ranks = np.empty(E, dtype=np.int64)
        start = 0
        for r in range(S):
            cnt = base + (1 if r < rem else 0)
            ranks[start:start + cnt] = r
            start += cnt
        return ranks

    def _sender_token_counts(self, rng: np.random.Generator) -> np.ndarray:
        cfg = self.cfg
        S, m = cfg.num_senders, cfg.tokens_per_sender
        if cfg.pattern != "skewed" or cfg.zipf_alpha_sender == 0:
            return np.full(S, m, dtype=np.int64)
        p = _zipf_weights(S, cfg.zipf_alpha_sender, cfg.zipf_q)
        return _largest_remainder(S * m, p)

    def _sender_expert_probs(
        self, rng: np.random.Generator, sender_id: int, base_p: np.ndarray
    ) -> np.ndarray:
        """Optional sender/receiver correlation via a Gaussian-copula-like tilt."""
        cfg = self.cfg
        if cfg.pattern != "skewed" or cfg.sender_receiver_corr == 0:
            return base_p
        S, E = cfg.num_senders, cfg.num_experts
        z_i = 0.0 if S <= 1 else 2.0 * sender_id / (S - 1) - 1.0
        z_j = np.zeros(E) if E <= 1 else 2.0 * np.arange(E) / (E - 1) - 1.0
        logits = np.log(np.maximum(base_p, 1e-300)) + cfg.sender_receiver_corr * z_i * z_j
        logits -= logits.max()
        p = np.exp(logits)
        return p / p.sum()

    # -- assignment --------------------------------------------------------
    def _assign_stochastic(
        self, rng: np.random.Generator, n_tokens: int, p: np.ndarray
    ) -> np.ndarray:
        """Weighted sampling without replacement via the Gumbel top-k trick."""
        E, K = self.cfg.num_experts, self.cfg.topk
        if np.count_nonzero(p > 0) < K:
            # cannot draw K distinct experts from the support; fall back to uniform
            p = np.ones(E, dtype=np.float64) / E
        out = np.empty((n_tokens, K), dtype=np.int32)
        logp = np.log(np.maximum(p, 1e-300))
        chunk = self.cfg.chunk_size
        for start in range(0, n_tokens, chunk):
            end = min(start + chunk, n_tokens)
            c = end - start
            keys = logp[None, :] + rng.gumbel(size=(c, E))
            # take the K largest keys (argpartition is ascending, hence the sign)
            idx = np.argpartition(-keys, K - 1, axis=1)[:, :K]
            out[start:end] = idx.astype(np.int32)
        return out

    def _assign_balanced(
        self, rng: np.random.Generator, n_tokens: int, p: np.ndarray
    ) -> np.ndarray:
        """Assign tokens so that per-expert counts follow p as closely as possible."""
        E, K = self.cfg.num_experts, self.cfg.topk
        support = np.flatnonzero(p > 0)
        if support.size < K:
            # Not enough active experts to give every token K distinct experts.
            support = np.arange(E)
            p = np.ones(E, dtype=np.float64) / E

        uniform_on_support = np.allclose(
            p[support], 1.0 / support.size, rtol=1e-9, atol=1e-12
        )
        if uniform_on_support:
            # Exact cyclic schedule: every window of K consecutive residues is
            # distinct, and every expert gets floor/ceil(n_tokens*K/|support|).
            perm = rng.permutation(support)
            residues = (np.arange(n_tokens * K, dtype=np.int64) % perm.size).reshape(
                n_tokens, K
            )
            return perm[residues].astype(np.int32)

        # Non-uniform target: exact quotas + greedy assignment.  Because every
        # expert quota is capped at n_tokens and the total is n_tokens*K, at
        # least K experts always have remaining quota, so each token can be
        # given K distinct experts without ever running out.
        counts = _largest_remainder(n_tokens * K, p)
        counts = np.minimum(counts, n_tokens)
        for _ in range(64):
            excess = n_tokens * K - int(counts.sum())
            if excess <= 0:
                break
            room = n_tokens - counts
            idx = np.flatnonzero(room > 0)
            if idx.size == 0:
                break
            add = _largest_remainder(excess, room[idx])
            add = np.minimum(add, room[idx])
            if add.sum() == 0:
                add[int(np.argmax(room[idx]))] = 1
            counts[idx] += add

        remaining = counts.astype(np.int64).copy()
        topk = np.empty((n_tokens, K), dtype=np.int32)
        for t in range(n_tokens):
            # random jitter only breaks ties; it does not change the quotas
            jitter = rng.random(E) * 1e-6
            cand = np.argpartition(-(remaining + jitter), K - 1)[:K]
            topk[t] = cand.astype(np.int32)
            remaining[cand] -= 1
        return topk

    def _assign(
        self, rng: np.random.Generator, n_tokens: int, p: np.ndarray
    ) -> np.ndarray:
        if self.cfg.assign == "balanced":
            return self._assign_balanced(rng, n_tokens, p)
        return self._assign_stochastic(rng, n_tokens, p)

    # -- public API --------------------------------------------------------
    def generate(self, layer_id: int = 0) -> Dict[str, np.ndarray]:
        """Generate the per-token routing trace for one layer.

        Returns a dict with:
          topk_ids      [N, K] int32
          sender_rank   [N]    int32
          token_id      [N]    int64
        """
        cfg = self.cfg
        rng = self._rng(layer_id)
        token_counts = self._sender_token_counts(rng)
        base_p = self._expert_probs(rng)

        all_topk: List[np.ndarray] = []
        all_sender: List[np.ndarray] = []
        all_token: List[np.ndarray] = []
        offset = 0
        for sender_id, n_tokens in enumerate(token_counts):
            n_tokens = int(n_tokens)
            if n_tokens <= 0:
                continue
            p = self._sender_expert_probs(rng, sender_id, base_p)
            topk = self._assign(rng, n_tokens, p)
            all_topk.append(topk)
            all_sender.append(np.full(n_tokens, sender_id, dtype=np.int32))
            all_token.append(np.arange(offset, offset + n_tokens, dtype=np.int64))
            offset += n_tokens

        topk_ids = np.concatenate(all_topk, axis=0) if all_topk else np.zeros((0, cfg.topk), np.int32)
        sender_rank = np.concatenate(all_sender) if all_sender else np.zeros(0, np.int32)
        token_id = np.concatenate(all_token) if all_token else np.zeros(0, np.int64)
        return {"topk_ids": topk_ids, "sender_rank": sender_rank, "token_id": token_id}

    def aggregate(self, trace: Dict[str, np.ndarray]) -> np.ndarray:
        """Aggregate a per-token trace into a sender x expert count matrix."""
        S, E = self.cfg.num_senders, self.cfg.num_experts
        topk = trace["topk_ids"].astype(np.int64)
        sender = trace["sender_rank"].astype(np.int64)
        if topk.size == 0:
            return np.zeros((S, E), dtype=np.int64)
        flat = (sender[:, None] * E + topk).ravel()
        return np.bincount(flat, minlength=S * E).reshape(S, E).astype(np.int64)

    def inverted_index(
        self, trace: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a CSR inverted index (expert -> token ids / sender ranks)."""
        cfg = self.cfg
        E, K = cfg.num_experts, cfg.topk
        topk = trace["topk_ids"].astype(np.int64)
        if topk.size == 0:
            return (
                np.zeros(E + 1, dtype=np.int64),
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.int32),
            )
        flat = topk.ravel()
        order = np.argsort(flat, kind="stable")
        sorted_flat = flat[order]
        counts = np.bincount(sorted_flat, minlength=E)
        ptr = np.zeros(E + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        token_flat = np.repeat(trace["token_id"], K)[order].astype(np.int32)
        sender_flat = np.repeat(trace["sender_rank"], K)[order].astype(np.int32)
        return ptr, token_flat, sender_flat

    def stats(self, matrix: np.ndarray) -> Dict:
        cfg = self.cfg
        S, E = matrix.shape
        row_load = matrix.sum(axis=1)
        col_load = matrix.sum(axis=0)
        unit = float(cfg.hidden_size * cfg.dtype_bytes)
        # matrix holds token counts; the uniform per-sender load is m * K.
        baseline = float(cfg.tokens_per_sender * cfg.topk)
        expert_rank = self._expert_rank_map()
        rank_send = row_load.astype(np.float64)                       # [S]
        rank_recv = np.bincount(
            expert_rank, weights=col_load.astype(np.float64), minlength=S
        )                                                              # [S]
        f_d = float(rank_send.max() / baseline) if baseline > 0 else 0.0
        f_c = float(rank_recv.max() / baseline) if baseline > 0 else 0.0
        # per-expert concentration relative to the uniform expert load
        uniform_expert_load = float(S * cfg.tokens_per_sender * cfg.topk) / E if E else 0.0
        expert_load_factor = (
            float(col_load.max() / uniform_expert_load) if uniform_expert_load > 0 else 0.0
        )

        flows = matrix[matrix > 0].astype(np.float64) * unit
        if flows.size > 0:
            eleph_thr = float(np.percentile(flows, cfg.elephant_pct))
            mice_thr = float(np.percentile(flows, cfg.mice_pct))
            eleph = flows[flows >= eleph_thr]
            mice = flows[flows <= mice_thr]
            flow_stats = {
                "num_flows": int(flows.size),
                "min": float(flows.min()),
                "max": float(flows.max()),
                "mean": float(flows.mean()),
                "elephant_threshold": eleph_thr,
                "elephant_count": int(eleph.size),
                "elephant_byte_share": float(eleph.sum() / flows.sum()),
                "mice_threshold": mice_thr,
                "mice_count": int(mice.size),
                "mice_count_share": float(mice.size / flows.size),
            }
        else:
            flow_stats = {}

        active_experts = int((col_load > 0).sum())
        return {
            "num_senders": S,
            "num_experts": E,
            "num_tokens": int(matrix.sum() / max(cfg.topk, 1)),
            "num_assignments": int(matrix.sum()),
            "row_load": {
                "min": int(row_load.min()) if row_load.size else 0,
                "max": int(row_load.max()) if row_load.size else 0,
                "mean": float(row_load.mean()) if row_load.size else 0.0,
                "gini": _gini(row_load),
                "cv": _cv(row_load),
            },
            "col_load": {
                "min": int(col_load.min()) if col_load.size else 0,
                "max": int(col_load.max()) if col_load.size else 0,
                "mean": float(col_load.mean()) if col_load.size else 0.0,
                "gini": _gini(col_load),
                "cv": _cv(col_load),
            },
            "rank_load": {
                "send_min": int(rank_send.min()) if rank_send.size else 0,
                "send_max": int(rank_send.max()) if rank_send.size else 0,
                "recv_min": int(rank_recv.min()) if rank_recv.size else 0,
                "recv_max": int(rank_recv.max()) if rank_recv.size else 0,
                "gini_send": _gini(rank_send),
                "gini_recv": _gini(rank_recv),
            },
            "dispatch_factor": f_d,
            "combine_factor": f_c,
            "imbalance_factor": max(f_d, f_c),
            "expert_load_factor": expert_load_factor,
            "active_experts": active_experts,
            "column_sparsity": float(1.0 - active_experts / E) if E else 0.0,
            "flows": flow_stats,
        }

    def factors(self, layer_id: int = 0) -> Tuple[float, float, float]:
        """Return (dispatch_factor, combine_factor, imbalance_factor) for a layer.

        The uniform pattern is the reference workload, so it always returns
        exactly (1.0, 1.0, 1.0) regardless of the sampling noise.
        """
        if self.cfg.pattern == "uniform":
            return 1.0, 1.0, 1.0
        matrix = self.aggregate(self.generate(layer_id=layer_id))
        st = self.stats(matrix)
        return st["dispatch_factor"], st["combine_factor"], st["imbalance_factor"]

    # -- dumping -----------------------------------------------------------
    @staticmethod
    def _write_json(path: str, obj: Dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)

    def _dump_layer(
        self,
        layer_id: int,
        trace: Dict[str, np.ndarray],
        matrix: np.ndarray,
        out_dir: str,
    ) -> str:
        cfg = self.cfg
        layers_dir = os.path.join(out_dir, "layers")
        os.makedirs(layers_dir, exist_ok=True)
        ptr, expert_tokens, expert_senders = self.inverted_index(trace)
        path = os.path.join(layers_dir, f"layer_{layer_id:04d}.npz")
        np.savez_compressed(
            path,
            topk_ids=trace["topk_ids"].astype(np.int32),
            sender_rank=trace["sender_rank"].astype(np.int32),
            token_id=trace["token_id"].astype(np.int64),
            expert_ptr=ptr,
            expert_token_ids=expert_tokens,
            expert_token_senders=expert_senders,
            matrix=matrix.astype(np.int64),
            meta_json=np.array(json.dumps({
                "layer_id": layer_id,
                "num_senders": cfg.num_senders,
                "num_experts": cfg.num_experts,
                "topk": cfg.topk,
                "pattern": cfg.pattern,
                "assign": cfg.assign,
            })),
        )

        if cfg.emit_tokens in ("sample", "full"):
            samples_dir = os.path.join(out_dir, "samples")
            os.makedirs(samples_dir, exist_ok=True)
            n = trace["topk_ids"].shape[0]
            limit = n if cfg.emit_tokens == "full" else min(n, cfg.token_sample_size)
            sample_path = os.path.join(samples_dir, f"layer_{layer_id:04d}.jsonl")
            with open(sample_path, "w", encoding="utf-8") as f:
                for t in range(limit):
                    f.write(json.dumps({
                        "layer_id": layer_id,
                        "token_id": int(trace["token_id"][t]),
                        "sender_rank": int(trace["sender_rank"][t]),
                        "topk_ids": trace["topk_ids"][t].tolist(),
                    }, ensure_ascii=False) + "\n")
        return path

    def run(self, out_dir: str) -> Dict:
        """Generate and dump all layers, returning a summary dict."""
        cfg = self.cfg
        os.makedirs(out_dir, exist_ok=True)
        started = time.time()

        meta = {
            "format_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": dataclasses.asdict(cfg),
            "units": {
                "topk_ids": "expert id in [0, num_experts)",
                "matrix": "token count, shape [num_senders, num_experts]",
                "expert_ptr": "CSR pointer, shape [num_experts + 1]",
                "expert_token_ids": "token id per (expert, slot)",
                "expert_token_senders": "sender rank per (expert, slot)",
            },
        }
        self._write_json(os.path.join(out_dir, "meta.json"), meta)

        manifest: List[Dict] = []
        per_layer_stats: List[Dict] = []
        if cfg.layer_mode == "shared":
            trace = self.generate(layer_id=0)
            matrix = self.aggregate(trace)
            st = self.stats(matrix)
            path = self._dump_layer(0, trace, matrix, out_dir)
            for layer_id in range(cfg.num_layers):
                manifest.append({
                    "layer_id": layer_id,
                    "file": os.path.relpath(path, out_dir),
                    "shared": True,
                })
                per_layer_stats.append({"layer_id": layer_id, **st})
        else:
            for layer_id in range(cfg.num_layers):
                trace = self.generate(layer_id=layer_id)
                matrix = self.aggregate(trace)
                st = self.stats(matrix)
                path = self._dump_layer(layer_id, trace, matrix, out_dir)
                manifest.append({
                    "layer_id": layer_id,
                    "file": os.path.relpath(path, out_dir),
                    "shared": False,
                })
                per_layer_stats.append({"layer_id": layer_id, **st})

        self._write_json(os.path.join(out_dir, "manifest.json"), {"layers": manifest})

        def _agg(key: str) -> Dict[str, float]:
            vals = [s[key] for s in per_layer_stats]
            return {
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "mean": float(np.mean(vals)),
            }

        summary = {
            "config": dataclasses.asdict(cfg),
            "elapsed_sec": round(time.time() - started, 3),
            "dispatch_factor": _agg("dispatch_factor"),
            "combine_factor": _agg("combine_factor"),
            "imbalance_factor": _agg("imbalance_factor"),
            "column_sparsity": _agg("column_sparsity"),
            "layers": per_layer_stats,
        }
        self._write_json(os.path.join(out_dir, "stats.json"), summary)
        return summary


# ---------------------------------------------------------------------------
# integration helpers
# ---------------------------------------------------------------------------

def config_from_args(
    args: argparse.Namespace,
    *,
    num_senders: int,
    num_experts: int,
    topk: int,
    tokens_per_sender: int,
    hidden_size: int,
    num_layers: int,
    dtype_bytes: Optional[int] = None,
) -> RoutingConfig:
    """Build a RoutingConfig from a parsed argument namespace."""
    return RoutingConfig(
        pattern=getattr(args, "traffic_pattern", "uniform"),
        num_senders=num_senders,
        num_experts=num_experts,
        topk=topk,
        tokens_per_sender=tokens_per_sender,
        hidden_size=hidden_size,
        dtype_bytes=dtype_bytes if dtype_bytes is not None else getattr(args, "pattern_dtype_bytes", 2),
        seed=getattr(args, "pattern_seed", 0),
        sparse_mode=getattr(args, "pattern_sparse_mode", "active_ratio"),
        sparse_s=getattr(args, "pattern_sparse_s", 0.0),
        hot_experts=getattr(args, "pattern_hot_experts", 0),
        zipf_alpha_sender=getattr(args, "pattern_zipf_alpha_sender", 1.0),
        zipf_alpha_receiver=getattr(args, "pattern_zipf_alpha_receiver", 1.0),
        zipf_q=getattr(args, "pattern_zipf_q", 1.0),
        hot_boost=getattr(args, "pattern_hot_boost", 3.0),
        sender_receiver_corr=getattr(args, "pattern_sender_receiver_corr", 0.0),
        assign=getattr(args, "pattern_assign", "stochastic"),
        layer_mode=getattr(args, "pattern_layer_mode", "per_layer"),
        expert_placement=getattr(args, "pattern_expert_placement", "contiguous"),
        num_layers=num_layers,
        emit_tokens=getattr(args, "pattern_emit_tokens", "none"),
        token_sample_size=getattr(args, "pattern_token_sample_size", 1000),
        elephant_pct=getattr(args, "pattern_flow_elephant_pct", 99.0),
        mice_pct=getattr(args, "pattern_flow_mice_pct", 50.0),
    )


def add_pattern_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the traffic-pattern CLI options on an argument parser."""
    g = parser.add_argument_group("traffic pattern")
    g.add_argument(
        "--traffic_pattern", default="uniform", choices=list(PATTERNS),
        help="Traffic pattern used for MoE routing (default: uniform).",
    )
    g.add_argument("--pattern_seed", type=int, default=0)
    g.add_argument("--pattern_dtype_bytes", type=int, default=2)
    g.add_argument("--pattern_assign", default="stochastic", choices=list(ASSIGN_MODES))
    g.add_argument("--pattern_layer_mode", default="per_layer", choices=list(LAYER_MODES))
    g.add_argument("--pattern_expert_placement", default="contiguous",
                   choices=list(EXPERT_PLACEMENTS))
    g.add_argument("--pattern_emit_tokens", default="none", choices=list(EMIT_MODES),
                   help="Dump per-token routing: none / sample / full (default: none).")
    g.add_argument("--pattern_token_sample_size", type=int, default=1000)
    g.add_argument("--pattern_out_dir", default="results/routing")
    g.add_argument("--pattern_flow_elephant_pct", type=float, default=99.0)
    g.add_argument("--pattern_flow_mice_pct", type=float, default=50.0)

    g.add_argument("--pattern_sparse_mode", default="active_ratio", choices=list(SPARSE_MODES))
    g.add_argument("--pattern_sparse_s", type=float, default=0.0,
                   help="Column sparsity knob in [-0.6, 0.2].")
    g.add_argument("--pattern_hot_experts", type=int, default=0)

    g.add_argument("--pattern_zipf_alpha_sender", type=float, default=1.0)
    g.add_argument("--pattern_zipf_alpha_receiver", type=float, default=1.0)
    g.add_argument("--pattern_zipf_q", type=float, default=1.0)
    g.add_argument("--pattern_hot_boost", type=float, default=3.0)
    g.add_argument("--pattern_sender_receiver_corr", type=float, default=0.0)


# ---------------------------------------------------------------------------
# standalone CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate per-token MoE top-k routing for AICB/SimAI analysis."
    )
    p.add_argument("--pattern", default="uniform", choices=list(PATTERNS))
    p.add_argument("--num-senders", type=int, required=True)
    p.add_argument("--num-experts", type=int, required=True)
    p.add_argument("--topk", type=int, required=True)
    p.add_argument("--tokens-per-sender", type=int, required=True)
    p.add_argument("--hidden-size", type=int, default=1)
    p.add_argument("--dtype-bytes", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--assign", default="stochastic", choices=list(ASSIGN_MODES))
    p.add_argument("--layer-mode", default="per_layer", choices=list(LAYER_MODES))
    p.add_argument("--expert-placement", default="contiguous", choices=list(EXPERT_PLACEMENTS))
    p.add_argument("--emit-tokens", default="full", choices=list(EMIT_MODES))
    p.add_argument("--token-sample-size", type=int, default=1000)
    p.add_argument("--chunk-size", type=int, default=65536)
    p.add_argument("--out-dir", default="results/routing")
    p.add_argument("--sparse-mode", default="active_ratio", choices=list(SPARSE_MODES))
    p.add_argument("--sparse-s", type=float, default=0.0)
    p.add_argument("--hot-experts", type=int, default=0)
    p.add_argument("--zipf-alpha-sender", type=float, default=1.0)
    p.add_argument("--zipf-alpha-receiver", type=float, default=1.0)
    p.add_argument("--zipf-q", type=float, default=1.0)
    p.add_argument("--hot-boost", type=float, default=3.0)
    p.add_argument("--sender-receiver-corr", type=float, default=0.0)
    p.add_argument("--elephant-pct", type=float, default=99.0)
    p.add_argument("--mice-pct", type=float, default=50.0)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    cfg = RoutingConfig(
        pattern=args.pattern,
        num_senders=args.num_senders,
        num_experts=args.num_experts,
        topk=args.topk,
        tokens_per_sender=args.tokens_per_sender,
        hidden_size=args.hidden_size,
        dtype_bytes=args.dtype_bytes,
        seed=args.seed,
        sparse_mode=args.sparse_mode,
        sparse_s=args.sparse_s,
        hot_experts=args.hot_experts,
        zipf_alpha_sender=args.zipf_alpha_sender,
        zipf_alpha_receiver=args.zipf_alpha_receiver,
        zipf_q=args.zipf_q,
        hot_boost=args.hot_boost,
        sender_receiver_corr=args.sender_receiver_corr,
        assign=args.assign,
        layer_mode=args.layer_mode,
        expert_placement=args.expert_placement,
        num_layers=args.num_layers,
        emit_tokens=args.emit_tokens,
        token_sample_size=args.token_sample_size,
        chunk_size=args.chunk_size,
        elephant_pct=args.elephant_pct,
        mice_pct=args.mice_pct,
    )
    summary = TokenRouting(cfg).run(args.out_dir)
    print(json.dumps({
        "out_dir": args.out_dir,
        "elapsed_sec": summary["elapsed_sec"],
        "imbalance_factor": summary["imbalance_factor"],
        "column_sparsity": summary["column_sparsity"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
