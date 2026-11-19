"""R2 模型拟合 + R3 前向滤波。

* :func:`fit_hmm`：hmmlearn ``GaussianHMM``（``covariance_type="full"``），10 个随机初值取对数似然最高的，
  拟合后按各状态收益的波动率从低到高重新编号（状态 0 = 最平静，状态 K-1 = 波动最大）。
* :func:`forward_filter`：自己实现的前向滤波，返回 P(s_t | x_1..x_t)。**回测只能用它。**
  hmmlearn 的 ``predict`` / ``predict_proba`` 是前向-后向（平滑）算法，第 t 天的结果用到了 t 之后的数据，
  这里只在 :func:`smoothed_probs` 里用来画对比图。
* :func:`walk_forward_filter`：每年用扩展窗口重新拟合一次（标准化参数也只用训练窗口），
  当年每天的滤波概率只用到当天及以前的数据。
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from regime import settings

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
from regime.features import Scaler


@dataclass(frozen=True)
class HMMParams:
    """高斯 HMM 的参数（numpy 数组，和 hmmlearn 无关）。观测是标准化后的 (ret, log_rv)。"""

    startprob: np.ndarray   # (K,)
    transmat: np.ndarray    # (K, K)，transmat[i, j] = P(s_{t+1}=j | s_t=i)
    means: np.ndarray       # (K, D)
    covars: np.ndarray      # (K, D, D)
    loglik: float = np.nan  # 训练数据上的对数似然
    info: dict = field(default_factory=dict, compare=False)

    @property
    def n_states(self) -> int:
        return len(self.startprob)

    @classmethod
    def from_model(cls, m: GaussianHMM, loglik: float = np.nan, info: dict | None = None) -> "HMMParams":
        return cls(np.array(m.startprob_), np.array(m.transmat_), np.array(m.means_),
                   np.array(m.covars_), float(loglik), dict(info or {}))

    def permuted(self, order) -> "HMMParams":
        o = np.asarray(order)
        return HMMParams(self.startprob[o], self.transmat[np.ix_(o, o)], self.means[o], self.covars[o],
                         self.loglik, self.info)

    def sorted_by_vol(self) -> "HMMParams":
        """按收益（第 0 列）的方差从低到高重新编号。"""
        return self.permuted(np.argsort(self.covars[:, 0, 0], kind="stable"))

    def to_hmmlearn(self) -> GaussianHMM:
        m = GaussianHMM(n_components=self.n_states, covariance_type="full", init_params="", params="")
        m.n_features = self.means.shape[1]
        m.startprob_ = self.startprob
        m.transmat_ = self.transmat
        m.means_ = self.means
        m.covars_ = self.covars
        return m

    def state_summary(self, scaler: Scaler) -> pd.DataFrame:
        """模型隐含的各状态特征，换算回原始单位（年化）。"""
        a = np.diag(self.transmat)
        ret_mu = self.means[:, 0] * scaler.std[0] + scaler.mean[0]
        ret_sd = np.sqrt(self.covars[:, 0, 0]) * scaler.std[0]
        rv = np.exp(self.means[:, 1] * scaler.std[1] + scaler.mean[1])
        return pd.DataFrame({
            "隐含年化收益": ret_mu * settings.TRADING_DAYS,
            "隐含年化波动": ret_sd * np.sqrt(settings.TRADING_DAYS),
            "隐含 20 天 RV": rv,
            "停留概率": a,
            "隐含平均持续天数": 1.0 / (1.0 - a),
            "平稳分布": stationary_distribution(self.transmat),
        }, index=pd.RangeIndex(self.n_states, name="状态"))


def stationary_distribution(transmat: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(np.asarray(transmat).T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    return pi / pi.sum()


# ----------------------------------------------------------------------------
# R2 拟合
# ----------------------------------------------------------------------------
def fit_hmm(X: np.ndarray, n_states: int, n_init: int = settings.N_INIT, seed: int = settings.SEED,
            n_iter: int = settings.N_ITER, tol: float = settings.TOL) -> HMMParams:
    """用 ``n_init`` 个随机初值（random_state = seed, seed+1, ...）拟合，取训练对数似然最高的一个。"""
    # 复制成新的 C 连续数组：numpy 的求和结果会随内存布局/对齐差一两个 ulp，
    # 不复制的话，同样的训练数据从不同长度的表里切出来，拟合结果可能在最后一位不同。
    X = np.array(X, dtype="float64", order="C", copy=True)
    best, best_ll, lls, conv = None, -np.inf, [], []
    for i in range(n_init):
        m = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=n_iter, tol=tol,
                        random_state=seed + i)
        # 单线程：多线程 BLAS / OpenMP 的求和顺序不固定，同样的输入两次拟合会差一两个 ulp
        with warnings.catch_warnings(), threadpool_limits(1):
            warnings.simplefilter("ignore")
            try:
                m.fit(X)
                ll = float(m.score(X))
            except (ValueError, np.linalg.LinAlgError):
                ll = -np.inf
        lls.append(ll)
        conv.append(bool(getattr(m.monitor_, "converged", False)) if np.isfinite(ll) else False)
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError("all HMM initialisations failed")
    info = {"init_logliks": lls, "converged": conv, "best_init": int(np.argmax(lls)), "n_obs": len(X)}
    return HMMParams.from_model(best, best_ll, info).sorted_by_vol()


# ----------------------------------------------------------------------------
# R3 前向滤波
# ----------------------------------------------------------------------------
def emission_logprob(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """log N(x_t; mu_k, Sigma_k)，形状 (T, K)。

    二次型只用逐元素的加减乘（不用矩阵乘法），保证每一行的结果和数组长度无关、逐位一致，
    「追加未来数据」测试因此可以要求完全相等。
    """
    X = np.atleast_2d(np.asarray(X, dtype="float64"))
    T, D = X.shape
    out = np.empty((T, params.n_states))
    for k in range(params.n_states):
        P = np.linalg.inv(params.covars[k])
        _, logdet = np.linalg.slogdet(params.covars[k])
        z = [X[:, d] - params.means[k, d] for d in range(D)]
        q = np.zeros(T)
        for d in range(D):
            for e in range(D):
                q = q + P[d, e] * z[d] * z[e]
        out[:, k] = -0.5 * (D * np.log(2 * np.pi) + logdet + q)
    return out


def forward_filter(X: np.ndarray, params: HMMParams, return_loglik: bool = False):
    """滤波概率 P(s_t = k | x_1..x_t)，形状 (T, K)。

    递推（对数空间，避免下溢）：
        alpha_1 ∝ pi * b(x_1)
        alpha_t ∝ (alpha_{t-1} @ A) * b(x_t)
    每一行只依赖第 1..t 行的观测，所以在 t 之后追加任何数据，第 t 行都不变。
    """
    log_b = emission_logprob(X, params)
    with np.errstate(divide="ignore"):
        log_A = np.log(params.transmat)
    T, K = log_b.shape
    log_alpha = np.empty((T, K))
    probs = np.empty((T, K))
    loglik = 0.0
    with np.errstate(divide="ignore"):
        prev = np.log(params.startprob)
    for t in range(T):
        if t > 0:
            prev = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0)   # 预测：P(s_t | x_1..x_{t-1})
        a = prev + log_b[t]
        c = logsumexp(a)
        log_alpha[t] = a - c
        probs[t] = np.exp(log_alpha[t])     # 逐行取指数，同样保证逐位一致
        loglik += c
    return (probs, loglik) if return_loglik else probs


def smoothed_probs(X: np.ndarray, params: HMMParams) -> np.ndarray:
    """平滑概率 P(s_t | x_1..x_T)（hmmlearn 的前向-后向）。**用了未来数据，只能用来画图对比。**"""
    return params.to_hmmlearn().predict_proba(np.asarray(X, dtype="float64"))


# ----------------------------------------------------------------------------
# 扩展窗口、每年重新拟合
# ----------------------------------------------------------------------------
@dataclass
class Fit:
    year: int
    train_end: pd.Timestamp     # 训练数据的最后一天
    n_train: int
    scaler: Scaler
    params: HMMParams


@dataclass
class WalkForwardResult:
    filtered: pd.DataFrame      # 日期 × 状态，样本外滤波概率
    fits: list                  # [Fit, ...]

    @property
    def p_high(self) -> pd.Series:
        """波动最大的那个状态的滤波概率。"""
        return self.filtered.iloc[:, -1].rename("p_high")


def walk_forward_filter(obs: pd.DataFrame, n_states: int, first_test_year: int = settings.FIRST_TEST_YEAR,
                        n_init: int = settings.N_INIT, seed: int = settings.SEED) -> WalkForwardResult:
    """第 Y 年：用 Y 年 1 月 1 日之前的全部观测拟合标准化参数和 HMM，
    再把 Y 年年底之前的观测送进前向滤波，取 Y 年各天的滤波概率。"""
    years = sorted(set(obs.index.year))
    out, fits = [], []
    for y in years:
        if y < first_test_year:
            continue
        start, nxt = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y + 1}-01-01")
        train = obs[obs.index < start]
        if len(train) < 100:
            continue
        scaler = Scaler.fit(train)
        params = fit_hmm(scaler.transform(train), n_states, n_init=n_init, seed=seed)
        upto = obs[obs.index < nxt]
        probs = forward_filter(scaler.transform(upto), params)
        keep = upto.index >= start
        out.append(pd.DataFrame(probs[keep], index=upto.index[keep],
                                columns=[f"p{k}" for k in range(n_states)]))
        fits.append(Fit(y, train.index[-1], len(train), scaler, params))
    filtered = pd.concat(out) if out else pd.DataFrame(columns=[f"p{k}" for k in range(n_states)])
    return WalkForwardResult(filtered.rename_axis("date"), fits)


def full_sample_fit(obs: pd.DataFrame, n_states: int, n_init: int = settings.N_INIT,
                    seed: int = settings.SEED):
    """在给定的全部观测上拟合一次（只用于描述性统计和滤波/平滑对比图，不用于回测）。

    返回 (scaler, params, filtered DataFrame, smoothed DataFrame)。
    """
    scaler = Scaler.fit(obs)
    X = scaler.transform(obs)
    params = fit_hmm(X, n_states, n_init=n_init, seed=seed)
    cols = [f"p{k}" for k in range(n_states)]
    filt = pd.DataFrame(forward_filter(X, params), index=obs.index, columns=cols)
    smooth = pd.DataFrame(smoothed_probs(X, params), index=obs.index, columns=cols)
    return scaler, params, filt, smooth
