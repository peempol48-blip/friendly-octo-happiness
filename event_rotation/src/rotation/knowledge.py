"""Point-in-time retrieval. First checkpoints form a frozen case bank."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .study import blocks


def cases(x, y, c, clock, h):
    base = x[x.offset == 0][
        [
            "cluster",
            "checkpoint",
            "family",
            "scope",
            "headline",
            "key",
            "security_id",
            "competitor",
            "supplier",
        ]
    ].merge(
        y[y.horizon == h][["key", "entry", "exit", "excess", "available_session"]],
        on="key",
        validate="1:1",
    )
    # The index never grows past training, including during final replay.
    cutoff = clock.bounds(c.splits.train)[1] - c.splits.embargo_sessions
    start = clock.bounds(c.splits.train)[0]
    base = base[
        (base.checkpoint >= start)
        & (base.available_session < cutoff)
        & (base.exit < cutoff)
        & base.excess.notna()
    ].copy()
    # A retrieved cluster can contain multiple securities with different reporting delays.
    base["known"] = base.groupby("cluster").available_session.transform("max")
    bank = base.drop_duplicates("cluster").sort_values("checkpoint").reset_index(drop=True)
    returns = base.pivot(index="cluster", columns="security_id", values="excess")
    ret = returns.reindex(index=bank.cluster).to_numpy()
    peers = base[base.competitor.notna()].groupby("cluster").excess.mean()
    cols = {sid: i for i, sid in enumerate(returns.columns)}
    rows = []
    for (cluster, q), group in x.groupby(["cluster", "checkpoint"], sort=False):
        first = group.iloc[0]
        pool = bank[
            (bank.exit < q - c.splits.embargo_sessions)
            & (bank.known < q - c.splits.embargo_sessions)
            & (bank.cluster != cluster)
            & (bank.family == first.family)
            & (bank.scope == first.scope)
        ]
        ids = np.empty(0, int)
        similarity = np.nan
        support = 0
        if len(pool):
            vector = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
            docs = (pool.family + " " + pool.headline).tolist()
            mat = vector.fit_transform(docs)
            score = (mat @ vector.transform([first.family + " " + first.headline]).T).toarray().ravel()
            similarity = score.max()
            ranked = pool.index.to_numpy()[np.argsort(-score, kind="stable")]
            ids = ranked[: c.models.retrieval_k]
            support = len(np.unique(blocks(list(zip(pool.entry, pool.exit)))))
        keys = bank.iloc[ids].cluster.tolist()
        prior = peers.reindex(keys).dropna()
        positive = "|".join(prior[prior > 0].index)
        contrary = "|".join(prior[prior <= 0].index)
        for r in group.itertuples():
            hist = ret[ids, cols[r.security_id]] if r.security_id in cols else np.array([])
            hist = hist[np.isfinite(hist)]
            rows.append(
                (
                    r.key,
                    h,
                    support,
                    similarity,
                    "|".join(keys),
                    positive,
                    contrary,
                    hist.mean() if len(hist) else np.nan,
                    prior.mean() if len(prior) else np.nan,
                )
            )
    return pd.DataFrame(
        rows,
        columns=[
            "key",
            "horizon",
            "evidence_count",
            "similarity",
            "cases",
            "supporting_peer_ids",
            "contrary_peer_ids",
            "history",
            "peer_history",
        ],
    )
