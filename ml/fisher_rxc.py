"""Fisher's exact test for an r x c contingency table, as R's fisher.test.

SciPy's `stats.fisher_exact` is exact only for a 2x2 table. For a larger
table it returns an unseeded Monte Carlo estimate by default (9,999 random
tables), and its permutation option enumerates the n! orderings of the
observations, which no Table 1 can afford. R's `fisher.test` computes the
r x c p-value exactly with the network algorithm of Mehta and Patel (1983,
the FEXACT code), and this module does the same.

The p-value is the probability, under independence with both margins fixed,
of every table whose probability is no larger than the observed table's:

    P(x) = prod(r_i!) prod(c_j!) / (n! prod(x_ij!))
    p    = sum of P(x) over tables with P(x) <= P(observed)

with FEXACT's tolerance for ties (3.45254e-7 on the log scale).

The network algorithm fills the table one column at a time. A node is the
multiset of row totals still to be filled, so tables that reach the same
remaining totals share one node. At each node two bounds decide whole
families of completions at once: if even the most probable completion stays
under the observed probability, every completion counts and their total is
a closed form; if even the least probable one is above it, none counts. Only
the paths in between are expanded. With two columns left, the completions
are sorted once and each path reads its qualifying mass off a cumulative sum.

A table too large for the exact algorithm within `MAX_PATHS` gets R's
`fisher.test(simulate.p.value = TRUE)` estimator instead:
(1 + #{simulated tables at most as probable as the observed}) / (B + 1),
over `MC_REPLICATES` tables drawn with fixed margins (Patefield's algorithm,
via `scipy.stats.random_table`) from a fixed seed. The result says which
method produced the p-value, and B, so a label can state it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import special, stats

#: FEXACT's tolerance on the log probability ("the square root of the smallest
#: relative spacing"): a table this close to the observed one counts as a tie.
LOG_TOL = 3.45254e-7
#: Path log-weights that agree to 1e-9 are merged into one path.
_MERGE_SCALE = 1e9
#: Work budget for the exact algorithm: path expansions and nodes per column.
#: Counted, not timed, so the same table always gets the same method.
MAX_PATHS = 4_000_000
MAX_NODES = 50_000
#: Monte Carlo fallback: replicates and seed (the app's default seed).
MC_REPLICATES = 100_000
MC_SEED = 42


@dataclass(frozen=True)
class FisherResult:
    p_value: float
    method: str                 # "exact" or "monte_carlo"
    replicates: Optional[int] = None
    seed: Optional[int] = None

    @property
    def label(self) -> str:
        """The test's name as a table states it."""
        if self.method == "monte_carlo":
            return f"Fisher's exact (Monte Carlo, B = {self.replicates:,})"
        return "Fisher's exact"


class _TooLarge(Exception):
    pass


def _clean(table) -> np.ndarray:
    t = np.asarray(table)
    if t.ndim != 2:
        raise ValueError("a contingency table must be two-dimensional")
    if np.any(t < 0) or not np.all(np.equal(np.mod(t, 1), 0)):
        raise ValueError("a contingency table holds non-negative integer counts")
    t = t.astype(np.int64)
    return t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]


def fisher_exact_rxc(table, max_paths: int = MAX_PATHS,
                     replicates: int = MC_REPLICATES,
                     seed: int = MC_SEED) -> FisherResult:
    """Two-sided Fisher's exact test for any r x c table, as R's fisher.test.

    Exact (network algorithm) when the work stays within `max_paths`; R's
    simulated p-value with `replicates` tables from `seed` otherwise.
    """
    t = _clean(table)
    if min(t.shape) < 2:
        # One row or column left once empty margins are dropped: a single
        # table has these margins.
        return FisherResult(1.0, "exact")
    try:
        return FisherResult(_network_p_value(t, max_paths), "exact")
    except _TooLarge:
        return FisherResult(_monte_carlo_p_value(t, replicates, seed),
                            "monte_carlo", replicates, seed)


# ── the network algorithm ────────────────────────────────────────────────

def _even_split(total: int, caps, lf) -> float:
    """max of -sum log(v_i!) over v with sum(v) = total and v_i <= caps_i.

    -log(k!) is concave, so the most even split the caps allow is optimal.
    """
    caps = sorted(caps)
    m = len(caps)
    remaining = total
    out = 0.0
    for idx, cap in enumerate(caps):
        left = m - idx
        share, extra = divmod(remaining, left)
        if cap <= share:
            out -= lf[cap]
            remaining -= cap
        else:
            out -= (left - extra) * lf[share] + extra * lf[share + 1]
            remaining = 0
            break
    return out if remaining == 0 else -math.inf


def _concentrated(total: int, caps, lf) -> float:
    """min of -sum log(v_i!) over the same set: fill the largest caps first."""
    out = 0.0
    remaining = total
    for cap in sorted(caps, reverse=True):
        take = min(cap, remaining)
        out -= lf[take]
        remaining -= take
        if remaining == 0:
            break
    return out if remaining == 0 else math.inf


def _column_vectors(total: int, caps) -> np.ndarray:
    """Every v with sum(v) = total and 0 <= v_i <= caps_i, one per row."""
    caps = np.asarray(caps, dtype=np.int64)
    r = len(caps)
    suffix = np.concatenate([np.cumsum(caps[::-1])[::-1], [0]])
    partial = np.zeros((1, 0), dtype=np.int64)
    left = np.array([total], dtype=np.int64)
    for i in range(r - 1):
        lo = np.maximum(0, left - suffix[i + 1])
        hi = np.minimum(caps[i], left)
        counts = np.maximum(hi - lo + 1, 0)
        rep = np.repeat(np.arange(len(left)), counts)
        start = np.repeat(np.cumsum(counts) - counts, counts)
        x = lo[rep] + (np.arange(int(counts.sum())) - start)
        partial = np.column_stack([partial[rep], x])
        left = left[rep] - x
    return np.column_stack([partial, left])


def _network_p_value(t: np.ndarray, max_paths: int) -> float:
    if t.shape[0] > t.shape[1]:
        t = t.T                      # fewer rows: fewer distinct nodes
    rows = [int(x) for x in t.sum(axis=1)]
    cols = sorted(int(x) for x in t.sum(axis=0))
    n = sum(rows)
    lf_arr = special.gammaln(np.arange(n + 2, dtype=float) + 1.0)
    lf = lf_arr.tolist()
    log_k = sum(lf[r] for r in rows) + sum(lf[c] for c in cols) - lf[n]
    # A completion counts when its log-weight -sum(log x!) is at most this.
    threshold = -float(lf_arr[t.ravel()].sum()) + LOG_TOL
    n_cols = len(cols)
    suffix_lf = [0.0] * (n_cols + 1)
    for j in range(n_cols - 1, -1, -1):
        suffix_lf[j] = suffix_lf[j + 1] + lf[cols[j]]

    terms = []
    work = 0
    nodes = [tuple(sorted(rows))]
    nid = np.zeros(1, dtype=np.int64)
    lp = np.zeros(1)
    mult = np.ones(1)

    for k in range(n_cols):
        rem = cols[k:]
        # Merge paths that reach the same node with the same weight.
        if len(lp) > 1:
            q = np.round(lp * _MERGE_SCALE).astype(np.int64)
            order = np.lexsort((q, nid))
            nid, q, mult = nid[order], q[order], mult[order]
            new = np.ones(len(q), dtype=bool)
            new[1:] = (nid[1:] != nid[:-1]) | (q[1:] != q[:-1])
            starts = np.flatnonzero(new)
            mult = np.add.reduceat(mult, starts)
            nid, lp = nid[starts], q[starts] / _MERGE_SCALE

        if len(nodes) > MAX_NODES:
            raise _TooLarge(work)
        log_total = np.empty(len(nodes))
        upper = np.empty(len(nodes))
        lower = np.empty(len(nodes))
        for i, s in enumerate(nodes):
            log_total[i] = lf[sum(s)] - sum(lf[x] for x in s) - suffix_lf[k]
            upper[i] = min(sum(_even_split(c, s, lf) for c in rem),
                           sum(_even_split(r, rem, lf) for r in s))
            lower[i] = max(sum(_concentrated(c, s, lf) for c in rem),
                           sum(_concentrated(r, rem, lf) for r in s))

        every = lp + upper[nid] <= threshold
        if every.any():
            terms.append(mult[every] * np.exp(log_k + log_total[nid[every]] + lp[every]))
        open_ = ~every & (lp + lower[nid] <= threshold)
        if not open_.any() or k == n_cols - 1:
            break
        nid, lp, mult = nid[open_], lp[open_], mult[open_]

        if k == n_cols - 2:
            # Two columns left: this column's vector fixes the last one.
            for node in np.unique(nid):
                s = nodes[node]
                sel = nid == node
                v = _column_vectors(cols[k], s)
                vals = np.sort(-lf_arr[v].sum(axis=1)
                               - lf_arr[np.asarray(s) - v].sum(axis=1))
                top = vals[-1]
                cum = np.cumsum(np.exp(vals - top))
                idx = np.searchsorted(vals, threshold - lp[sel], side="right")
                ok = idx > 0
                if ok.any():
                    terms.append(mult[sel][ok] * cum[idx[ok] - 1]
                                 * np.exp(log_k + top + lp[sel][ok]))
                work += len(vals)
            break

        # Expand every open path by every vector the next column can take.
        next_index = {}
        next_nodes = []
        edge_child, edge_d, edge_start, edge_count = [], [], {}, {}
        offset = 0
        open_nodes, open_counts = np.unique(nid, return_counts=True)
        for node, n_open in zip(open_nodes.tolist(), open_counts.tolist()):
            s = nodes[node]
            v = _column_vectors(cols[k], s)
            # Give up as soon as the expansion is known to exceed the budget,
            # not after building it.
            work += len(v) * n_open
            if work > max_paths:
                raise _TooLarge(work)
            d = -lf_arr[v].sum(axis=1)
            children = np.sort(np.asarray(s) - v, axis=1)
            keys, inv = np.unique(children, axis=0, return_inverse=True)
            ids = np.empty(len(keys), dtype=np.int64)
            for j, key in enumerate(map(tuple, keys.tolist())):
                cid = next_index.get(key)
                if cid is None:
                    cid = next_index[key] = len(next_nodes)
                    next_nodes.append(key)
                ids[j] = cid
            edge_child.append(ids[np.ravel(inv)])
            edge_d.append(d)
            edge_start[node] = offset
            edge_count[node] = len(d)
            offset += len(d)
        edge_child = np.concatenate(edge_child)
        edge_d = np.concatenate(edge_d)
        starts = np.array([edge_start[x] for x in nid.tolist()], dtype=np.int64)
        counts = np.array([edge_count[x] for x in nid.tolist()], dtype=np.int64)
        total_new = int(counts.sum())
        rep = np.repeat(np.arange(len(nid)), counts)
        within = np.arange(total_new) - np.repeat(np.cumsum(counts) - counts, counts)
        edge = starts[rep] + within
        nid = edge_child[edge]
        lp = lp[rep] + edge_d[edge]
        mult = mult[rep]
        nodes = next_nodes

    if not terms:
        return 0.0
    return float(min(1.0, math.fsum(np.concatenate(terms).tolist())))


# ── R's simulated p-value ────────────────────────────────────────────────

def _monte_carlo_p_value(t: np.ndarray, replicates: int, seed: int) -> float:
    """R's fisher.test(simulate.p.value = TRUE, B = replicates)."""
    rows, cols = t.sum(axis=1), t.sum(axis=0)
    dist = stats.random_table(rows, cols, seed=np.random.default_rng(seed))
    lf = special.gammaln(np.arange(int(t.sum()) + 1, dtype=float) + 1.0)
    observed = -float(lf[t].sum())
    almost_one = 1.0 + 64.0 * np.finfo(float).eps
    hits = 0
    done = 0
    while done < replicates:
        size = min(10_000, replicates - done)
        sims = dist.rvs(size=size)
        stat = -lf[sims].sum(axis=(1, 2))
        hits += int(np.sum(stat <= observed / almost_one))
        done += size
    return (1.0 + hits) / (replicates + 1.0)
