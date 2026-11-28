"""Alphalens view of a formula (design §5.7), on the same months and forward returns as the lab.

Alphalens gets the lab's own inputs: the formula's values at each decision date T (members priced at T,
months the scorer uses) and the lab's forward return R = adj_open(T'+1) / adj_open(T+1) - 1, with
terminated names valued at their exit (haircut). So its IC equals the lab's IC. Its quantiles come from
pandas qcut, which can differ slightly from the lab's quintiles on ties. Alphalens has no transaction
costs; the lab's active return (Q5 net of 7 bps minus EW) is the cost-aware number.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.mining.score import ScoreContext, _usable, factor_values

PERIOD = "21D"   # Alphalens needs a period label; one holding month (month-end to month-end, open to open)


def _inputs(ctx: ScoreContext, node) -> tuple[pd.Series, pd.DataFrame]:
    vals = factor_values(ctx, node)
    fs, rs = [], []
    for t in ctx.ts:
        v = vals[t]
        if not _usable(v, ctx.cfg.universe.min_eligible):
            continue
        idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex([t] * len(v)), list(v.index)], names=["date", "asset"])
        fs.append(pd.Series(v.to_numpy(float), index=idx))
        rs.append(pd.Series(ctx.fwd[t].reindex(v.index).to_numpy(float), index=idx))
    if not fs:
        raise ValueError("the formula has no usable month in this period")
    factor = pd.concat(fs).rename("factor")
    fwd = pd.concat(rs).to_frame(PERIOD)
    return factor, fwd[np.isfinite(fwd[PERIOD])]


def export_alphalens(ctx: ScoreContext, node, out_dir) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import alphalens.performance as perf
    import alphalens.plotting as plotting
    import alphalens.utils as autils
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    factor, fwd = _inputs(ctx, node)
    data = autils.get_clean_factor(factor, fwd, quantiles=5, max_loss=1.0)
    ic = perf.factor_information_coefficient(data)
    qret, qse = perf.mean_return_by_quantile(data, by_date=False, demeaned=False)
    turn = pd.DataFrame({f"Q{q}": perf.quantile_turnover(data["factor_quantile"], q, period=1)
                         for q in sorted(data["factor_quantile"].dropna().unique().astype(int))})

    files = []
    p = out / "alphalens_ic.csv"
    ic.rename_axis("date").to_csv(p, lineterminator="\n")
    files.append(p)
    p = out / "alphalens_quantile_returns.csv"
    pd.DataFrame({"mean": qret[PERIOD], "std_err": qse[PERIOD]}).rename_axis("quantile").to_csv(p, lineterminator="\n")
    files.append(p)
    p = out / "alphalens_turnover.csv"
    turn.rename_axis("date").to_csv(p, lineterminator="\n")
    files.append(p)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    s = ic[PERIOD]
    ax.bar(s.index, s.values, width=20, color=np.where(s.values >= 0, "#2b6cb0", "#c05621"))
    ax.plot(s.index, s.rolling(12, min_periods=6).mean(), color="#1a202c", lw=1.5, label="12-month mean")
    ax.axhline(0, color="#718096", lw=0.8)
    ax.set_title(f"Monthly Rank IC ({ctx.period}); mean {s.mean():.3f}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    p = out / "ic.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    files.append(p)

    ax = plotting.plot_quantile_returns_bar(qret)
    p = out / "quantile_returns.png"
    ax.figure.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(ax.figure)
    files.append(p)

    p = out / "README.md"
    p.write_text(
        f"# Alphalens view ({ctx.period} period)\n\n"
        f"- Forward return per month: the lab's own (adj_open at T+1 to adj_open after the next month-end;\n"
        f"  terminated names at their exit value with the base haircut). Column label `{PERIOD}` = one month.\n"
        f"- Months: the ones the lab scores (enough priced names with a finite, non-constant value).\n"
        f"- Quantiles: Alphalens qcut into 5; may differ slightly from the lab's quintiles on ties.\n"
        f"- No transaction costs here. The lab's cost-aware number is the active return of the Q5 sleeve\n"
        f"  net of the base cost minus the EW benchmark (candidates.csv: active_sharpe_m).\n"
        f"- Files: alphalens_ic.csv, alphalens_quantile_returns.csv, alphalens_turnover.csv, ic.png,\n"
        f"  quantile_returns.png.\n", encoding="utf-8")
    files.append(p)
    return files
