"""评审后的稳健性补充 B：多重检验折算用到的统计量（纯函数，测试在合成数据上检查）。

1. **Probabilistic / Deflated Sharpe Ratio**（Bailey & López de Prado 2012, 2014）

   夏普都用**每期**（日）口径，不年化。T 期收益、样本偏度 γ3、峰度 γ4（不是超额峰度，正态 = 3）：

       PSR(SR*) = Φ( (SR̂ − SR*) √(T − 1) / √(1 − γ3 SR̂ + (γ4 − 1)/4 · SR̂²) )

   N 次独立试验、各试验夏普的方差 V 时，纯属运气的最大夏普的期望（γ_E = 0.5772 欧拉常数）：

       SR0 = √V · ( (1 − γ_E) Φ⁻¹(1 − 1/N) + γ_E Φ⁻¹(1 − 1/(N e)) )

   DSR = PSR(SR0)：「在试了 N 次的前提下，真实夏普 > 0 的概率」。N = 1 时 SR0 = 0，DSR = PSR(0)。

2. **多重检验 p 值折算**：Bonferroni（p × N）、Holm（逐步向下）、Benjamini–Hochberg（FDR，逐步向上）。
   ``n_total`` 可以大于给出的 p 值个数：没列出 p 值的试验按 p = 1 处理（对给出的 p 值是保守的）。

3. **White's Reality Check / Hansen SPA**（Hansen 2005）：K 个策略相对基准的日超额 d_{t,k}，
   原假设「没有一个策略的期望超额 > 0」。平稳 bootstrap（Politis & Romano 1994）。
   SPA 报三个版本：l（最宽松）、c（一致，Hansen 推荐）、u（最保守，相当于标准化的 Reality Check）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# ----------------------------------------------------------------------------
# 1. PSR / DSR
# ----------------------------------------------------------------------------
def sharpe_moments(r) -> dict:
    """每期夏普、T、偏度、峰度（非超额，正态 = 3）。"""
    x = np.asarray(pd.Series(r).dropna(), dtype=float)
    sd = x.std(ddof=1)
    return {"sr": float(x.mean() / sd), "T": len(x), "skew": float(stats.skew(x, bias=False)),
            "kurt": float(stats.kurtosis(x, fisher=False, bias=False))}


def psr(sr: float, sr_star: float, T: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Probabilistic Sharpe Ratio：P(真实夏普 > sr_star)。全部用每期口径。"""
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    z = (sr - sr_star) * np.sqrt(T - 1) / np.sqrt(den)
    return float(stats.norm.cdf(z))


def expected_max_sr(n_trials: float, var_sr: float) -> float:
    """N 次独立试验（真实夏普都是 0、估计的方差 var_sr）中最大夏普的期望（每期口径）。"""
    if n_trials <= 1:
        return 0.0
    n = float(n_trials)
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                                    + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(sr: float, T: int, skew: float, kurt: float, n_trials: float, var_sr: float) -> dict:
    """DSR = PSR(SR0)。返回 SR0、DSR，以及等价的单边 p 值 1 − DSR。"""
    sr0 = expected_max_sr(n_trials, var_sr)
    d = psr(sr, sr0, T, skew, kurt)
    return {"sr0": sr0, "dsr": d, "p": 1 - d, "psr0": psr(sr, 0.0, T, skew, kurt)}


# ----------------------------------------------------------------------------
# 2. p 值折算
# ----------------------------------------------------------------------------
def p_from_t(t: float, df: int | None = None, one_sided: bool = True) -> float:
    """t 统计量 → p 值（单边：H1 为正）。df=None 用正态。"""
    sf = stats.norm.sf(t) if df is None else stats.t.sf(t, df)
    return float(sf if one_sided else 2 * (stats.norm.sf(abs(t)) if df is None else stats.t.sf(abs(t), df)))


def _pad(p, n_total):
    p = np.asarray(p, dtype=float)
    n = len(p) if n_total is None else int(n_total)
    if n < len(p):
        raise ValueError("n_total 不能小于给出的 p 值个数")
    return p, n


def bonferroni(p, n_total: int | None = None) -> np.ndarray:
    p, n = _pad(p, n_total)
    return np.minimum(1.0, p * n)


def holm(p, n_total: int | None = None) -> np.ndarray:
    """Holm 逐步向下的折算 p 值（控制族错误率 FWER）。没列出的试验按 p = 1 排在最后。"""
    p, n = _pad(p, n_total)
    order = np.argsort(p, kind="stable")
    adj_sorted = np.maximum.accumulate(np.minimum(1.0, (n - np.arange(len(p))) * p[order]))
    out = np.empty_like(p)
    out[order] = adj_sorted
    return out


def benjamini_hochberg(p, n_total: int | None = None) -> np.ndarray:
    """BH 逐步向上的 q 值（控制错误发现率 FDR）。没列出的试验按 p = 1。"""
    p, n = _pad(p, n_total)
    full = np.concatenate([p, np.ones(n - len(p))])
    order = np.argsort(full, kind="stable")
    ranks = np.arange(1, n + 1)
    q = full[order] * n / ranks
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(1.0, q)
    return out[:len(p)]


# ----------------------------------------------------------------------------
# 3. Reality Check / SPA
# ----------------------------------------------------------------------------
def stationary_bootstrap_indices(T: int, n_boot: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, T) 的下标矩阵：块长服从均值 ``block`` 的几何分布，首尾循环。"""
    p = 1.0 / block
    idx = np.empty((n_boot, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, n_boot)
    new = rng.random((n_boot, T)) < p
    jump = rng.integers(0, T, (n_boot, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def spa_test(d: np.ndarray, n_boot: int = 2000, block: float = 10.0, seed: int = 0) -> dict:
    """White's Reality Check 和 Hansen SPA。``d``：(T, K)，策略 k 第 t 天相对基准的超额（越大越好）。

    返回 p 值：``rc``（White，不标准化）、``spa_l`` / ``spa_c`` / ``spa_u``（Hansen，标准化），
    以及观测统计量、表现最好的策略下标。
    """
    d = np.asarray(d, dtype=float)
    if d.ndim == 1:
        d = d[:, None]
    T, K = d.shape
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(T, n_boot, block, rng)
    dbar = d.mean(axis=0)
    boot = np.stack([d[i].mean(axis=0) for i in idx])          # (B, K)：每次 bootstrap 的均值
    omega = np.sqrt(T) * boot.std(axis=0, ddof=1)               # √T · d̄ 的标准差
    omega = np.where(omega > 0, omega, np.inf)
    sqT = np.sqrt(T)
    # White RC：V = max √T d̄_k；V* = max √T (d̄*_k − d̄_k)
    v = float(np.max(sqT * dbar))
    v_star = np.max(sqT * (boot - dbar), axis=1)
    # Hansen SPA：T_spa = max(0, max √T d̄_k / ω_k)；按 l / c / u 三种方式把均值移回原假设
    t_obs = max(0.0, float(np.max(sqT * dbar / omega)))
    thr = -np.sqrt(omega ** 2 / T * 2 * np.log(np.log(T)))
    g = {"l": np.maximum(dbar, 0.0), "c": np.where(dbar >= thr, dbar, 0.0), "u": dbar}
    out = {"rc": float(np.mean(v_star >= v)), "stat_rc": v, "stat_spa": t_obs, "T": T, "K": K,
           "best": int(np.argmax(dbar)), "n_boot": n_boot, "block": block}
    for k, gk in g.items():
        z = sqT * (boot - gk) / omega
        t_star = np.maximum(0.0, z.max(axis=1))
        out[f"spa_{k}"] = float(np.mean(t_star >= t_obs))
    return out
