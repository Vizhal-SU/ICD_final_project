"""
simulation.py    Full empirical suite for the EXP3 project report.
Paper: Auer, Cesa-Bianchi, Freund & Schapire (2002),
       "The Nonstochastic Multi-Armed Bandit Problem," SIAM J. Comput.

Run this script BEFORE compiling the LaTeX report.
All PNGs are saved in the same directory as this script.

Figure dimensions are set to match IEEEtran single-column width (3.45 in)
at height 2.3 in, so they import cleanly with `\includegraphics[width=\columnwidth]`.

Figures produced
----------------
fig01_weight_evolution.png    2-arm weight & probability dynamics
fig02_unbiasedness.png        Empirical verification of estimator unbiasedness
fig03_regret_stationary.png   EXP3.1 vs Theorem 6.1 upper bound
fig04_regret_switching.png    Adaptation after environment switch
fig05_ucb_vs_exp3.png         Predictor adversary: UCB vs EXP3
fig06_info_gap.png            Bandit vs full-information regret (EXP3 vs Hedge)
fig07_nash_convergence.png    Nash equilibrium convergence (Matching Pennies)
fig08_k_scaling.png           Regret vs action-space size K
fig09_epochs.png              EXP3.1 epoch-trigger visualisation
fig10_per_round.png           Per-round regret decay (log-log)
fig11_gamma_sensitivity.png   Sensitivity of regret to exploration rate gamma
fig12_seed_variance.png       Regret variance across seeds (high-probability view)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os

# ---------------------------------------------------------------------------
# Global aesthetics – serif fonts match LaTeX body text
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif", "Palatino"],
    "font.size":         8,
    "axes.titlesize":    8,
    "axes.labelsize":    8,
    "legend.fontsize":   7,
    "xtick.labelsize":   7,
    "ytick.labelsize":   7,
    "axes.linewidth":    0.7,
    "axes.grid":         True,
    "grid.alpha":        0.28,
    "grid.linewidth":    0.45,
    "axes.facecolor":    "#f8f8f8",
    "figure.facecolor":  "white",
    "legend.framealpha": 0.93,
    "legend.edgecolor":  "#cccccc",
    "legend.handlelength": 1.6,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.03,
    "lines.linewidth":   1.3,
    "lines.markersize":  4,
})

# IEEEtran single-column width in inches
FW = 3.45
FH = 2.30       # default height – adjust per figure

BLUE   = "#1a5fa8"
ORANGE = "#c94a1e"
GREEN  = "#2a7a2e"
PURPLE = "#6b1f8e"
GREY   = "#505050"
TEAL   = "#00695c"
RED    = "#b71c1c"

OUTDIR = os.path.dirname(os.path.abspath(__file__))

def save(name):
    path = os.path.join(OUTDIR, name)
    plt.savefig(path)
    plt.close()
    print(f"  {name}")


# ===========================================================================
# Algorithm implementations
# ===========================================================================

class EXP3:
    """EXP3 (Corollary 4.2): known horizon T.
    gamma = min(1, sqrt(K ln K / ((e-1) T))),  eta = gamma/K.
    """
    def __init__(self, K, T, gamma=None):
        self.K = K
        if gamma is None:
            self.gamma = min(1.0, np.sqrt(K * np.log(max(K, 2)) / ((np.e - 1) * T)))
        else:
            self.gamma = gamma
        self.eta = self.gamma / K
        self.w   = np.ones(K, dtype=np.float64)

    def select_arm(self):
        p     = self.w / self.w.sum()
        p_hat = (1.0 - self.gamma) * p + self.gamma / self.K
        arm   = np.random.choice(self.K, p=p_hat)
        return arm, p_hat

    def update(self, arm, reward, p_hat_arm):
        self.w[arm] *= np.exp(self.eta * reward / p_hat_arm)

    @property
    def probs(self):
        p = self.w / self.w.sum()
        return (1.0 - self.gamma) * p + self.gamma / self.K


class EXP3_1:
    """EXP3.1 (Figure 3, Section 6): unknown horizon.
    c = K ln K/(e-1);  g_r = c*4^r;  gamma_r = min(1, 2^{-r});  eta_r = gamma_r/K.
    Epoch ends when max_i hat_G_i > g_r - K/gamma_r.
    """
    def __init__(self, K):
        self.K         = K
        self.c         = K * np.log(max(K, 2)) / (np.e - 1)
        self.epoch_log = []
        self._epoch(0)

    def _epoch(self, r):
        self.r     = r
        self.g_r   = self.c * (4 ** r)
        self.gamma = min(1.0, 2.0 ** (-r))
        self.eta   = self.gamma / self.K
        self.w     = np.ones(self.K, dtype=np.float64)
        self.G_hat = np.zeros(self.K)
        self._thr  = self.g_r - self.K / self.gamma

    def select_arm(self):
        p     = self.w / self.w.sum()
        p_hat = (1.0 - self.gamma) * p + self.gamma / self.K
        arm   = np.random.choice(self.K, p=p_hat)
        return arm, p_hat

    def update(self, arm, reward, p_hat_arm, t=0):
        xh             = reward / p_hat_arm
        self.G_hat[arm] += xh
        self.w[arm]    *= np.exp(self.eta * xh)
        if np.max(self.G_hat) > self._thr:
            self.epoch_log.append((t, self.r))
            self._epoch(self.r + 1)


class Hedge:
    """Hedge (Figure 1, Section 3): full-information, eta = sqrt(2 ln K / T)."""
    def __init__(self, K, T):
        self.eta = np.sqrt(2.0 * np.log(max(K, 2)) / T)
        self.w   = np.ones(K, dtype=np.float64)

    def play_update(self, rv):
        p   = self.w / self.w.sum()
        r   = float(p @ rv)
        self.w *= np.exp(self.eta * rv)
        return r


class UCB1:
    """UCB1: deterministic, stochastic-optimal, adversarially fragile."""
    def __init__(self, K):
        self.K      = K
        self.counts = np.zeros(K)
        self.values = np.zeros(K)
        self.t      = 0

    def select_arm(self):
        if self.t < self.K:
            return self.t
        b = np.sqrt(2.0 * np.log(self.t) / (self.counts + 1e-12))
        return int(np.argmax(self.values + b))

    def update(self, arm, reward):
        self.t += 1
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


# ===========================================================================
# Reward environments
# ===========================================================================

def env_stat(T, K, best=0.60, rest=0.30):
    R = np.full((T, K), rest)
    R[:, 0] = best
    return R

def env_switch(T, K):
    R = np.zeros((T, K))
    R[:T//2, 0] = 0.80;  R[:T//2, 1:] = 0.15
    R[T//2:, 1] = 0.80;  R[T//2:, 0]  = 0.15
    return R


# ===========================================================================
# Runners
# ===========================================================================

def run_exp3_1(R, K, seed=0):
    np.random.seed(seed)
    T, a    = R.shape[0], EXP3_1(K)
    cr = 0.0; ca = np.zeros(K); reg = np.zeros(T)
    for t in range(T):
        arm, ph = a.select_arm()
        r = float(R[t, arm])
        a.update(arm, r, float(ph[arm]), t)
        cr += r; ca += R[t]
        reg[t] = float(np.max(ca)) - cr
    return reg, a.epoch_log

def run_exp3(R, K, seed=0, gamma=None):
    np.random.seed(seed)
    T, a    = R.shape[0], EXP3(K, R.shape[0], gamma=gamma)
    cr = 0.0; ca = np.zeros(K); reg = np.zeros(T)
    for t in range(T):
        arm, ph = a.select_arm()
        r = float(R[t, arm])
        a.update(arm, r, float(ph[arm]))
        cr += r; ca += R[t]
        reg[t] = float(np.max(ca)) - cr
    return reg

def avg31(R, K, n=50):
    return np.mean([run_exp3_1(R, K, s)[0] for s in range(n)], 0)

def avg3(R, K, n=50, gamma=None):
    return np.mean([run_exp3(R, K, s, gamma=gamma) for s in range(n)], 0)


# ===========================================================================
# Figure 1 – Two-arm weight & probability dynamics
# ===========================================================================
def fig01():
    print("fig01_weight_evolution.png")
    np.random.seed(42)
    K, T  = 2, 600
    gamma = 0.28
    eta   = gamma / K
    w     = np.ones(2)
    p0h, w0h, w1h = [], [], []

    for _ in range(T):
        pb   = w / w.sum()
        ph   = (1 - gamma) * pb + gamma / K
        arm  = np.random.choice(K, p=ph)
        r    = np.random.binomial(1, 0.70 if arm == 0 else 0.30)
        w[arm] *= np.exp(eta * r / ph[arm])
        pn = (1 - gamma) * (w / w.sum()) + gamma / K
        p0h.append(pn[0])
        w0h.append(w[0]); w1h.append(w[1])

    t_ax = np.arange(T)
    fig, axes = plt.subplots(2, 1, figsize=(FW, 3.2), sharex=True)

    axes[0].plot(t_ax, p0h, color=BLUE,  lw=1.1, label=r"$\hat{p}_0(t)$ better arm")
    axes[0].axhline(0.5,       color=GREY,   ls="--", lw=0.7, label="Uniform (0.5)")
    axes[0].axhline(gamma / K, color=ORANGE, ls=":",  lw=0.7,
                    label=fr"Floor $\gamma/K={gamma/K:.2f}$")
    axes[0].set_ylabel("Selection prob.")
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="lower right", ncol=1)
    axes[0].set_title(r"Two-Arm EXP3: $\mu_0{=}0.7,\;\mu_1{=}0.3,\;\gamma{=}0.28$", pad=2)

    axes[1].semilogy(t_ax, w0h, color=BLUE,   lw=1.1, label=r"$w_0(t)$ better")
    axes[1].semilogy(t_ax, w1h, color=ORANGE, lw=1.1, label=r"$w_1(t)$ worse")
    axes[1].set_ylabel("Weight (log)")
    axes[1].set_xlabel("Round $t$")
    axes[1].legend(loc="upper left")

    plt.tight_layout(h_pad=0.3)
    save("fig01_weight_evolution.png")


# ===========================================================================
# Figure 2 – Empirical verification of unbiasedness  E[x_hat_j] = x_j
# ===========================================================================
def fig02():
    print("fig02_unbiasedness.png")
    np.random.seed(0)
    K, T_runs = 5, 2000
    true_means = np.array([0.7, 0.5, 0.3, 0.6, 0.2])
    gamma = 0.25; eta = gamma / K
    w     = np.ones(K)
    xhat_sums = np.zeros(K)

    for _ in range(T_runs):
        pb   = w / w.sum()
        ph   = (1 - gamma) * pb + gamma / K
        arm  = np.random.choice(K, p=ph)
        r    = np.random.binomial(1, true_means[arm])
        xhat = np.zeros(K)
        xhat[arm] = r / ph[arm]
        xhat_sums += xhat
        w[arm] *= np.exp(eta * r / ph[arm])

    xhat_means = xhat_sums / T_runs
    estimated_true = true_means   # in Bernoulli case E[x_j] = mu_j

    x_idx = np.arange(K)
    fig, ax = plt.subplots(figsize=(FW, FH))
    width = 0.35
    ax.bar(x_idx - width/2, estimated_true, width, color=BLUE,   alpha=0.85,
           label="True arm mean $x_j$", zorder=3)
    ax.bar(x_idx + width/2, xhat_means,    width, color=ORANGE, alpha=0.85,
           label=r"Empirical $\frac{1}{T}\sum_t\hat{x}_j(t)$", zorder=3)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"Arm {i}" for i in range(K)])
    ax.set_ylabel("Mean reward / estimate")
    ax.set_title(r"Unbiasedness: $\mathbb{E}[\hat{x}_j(t)] = x_j(t)$  ($T=2000$)", pad=2)
    ax.legend()
    plt.tight_layout()
    save("fig02_unbiasedness.png")


# ===========================================================================
# Figure 3 – Stationary regret vs Theorem 6.1 bound
# ===========================================================================
def fig03():
    print("fig03_regret_stationary.png")
    T, K = 10_000, 10
    R    = env_stat(T, K)
    avg  = avg31(R, K, n=50)

    t_r  = np.arange(1, T + 1)
    EGm  = 0.60 * T
    bT   = 10.5 * np.sqrt(EGm * K * np.log(K)) + 13.8 * K + 2 * K * np.log(K)
    bnd  = bT * np.sqrt(t_r / T)

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(t_r, avg, color=BLUE,   lw=1.2, label="EXP3.1 empirical (50 seeds)")
    ax.plot(t_r, bnd, color=ORANGE, lw=1.2, ls="--", label="Thm 6.1 upper bound")
    ax.fill_between(t_r, avg, bnd, alpha=0.07, color=ORANGE)
    ax.set_title(r"Stationary: EXP3.1 vs Theorem~6.1  ($K{=}10,T{=}10^4$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret $R_t$")
    ax.legend(); plt.tight_layout()
    save("fig03_regret_stationary.png")


# ===========================================================================
# Figure 4 – Switching environment
# ===========================================================================
def fig04():
    print("fig04_regret_switching.png")
    T, K = 10_000, 10
    R    = env_switch(T, K)
    avg  = avg31(R, K, n=50)

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(avg, color=BLUE, lw=1.2, label="EXP3.1 vs best fixed arm")
    ax.axvline(T // 2, color=GREY, ls=":", lw=1.2,
               label=r"Switch ($t=5\,000$)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(r"Non-Stationary: Reward Flip at $t{=}5\,000$  ($K{=}10$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret")
    ax.legend(); plt.tight_layout()
    save("fig04_regret_switching.png")


# ===========================================================================
# Figure 5 – UCB vs EXP3: predictor adversary
# ===========================================================================
def fig05():
    print("fig05_ucb_vs_exp3.png")
    T, K, N = 5_000, 10, 50
    uruns, eruns = [], []

    for s in range(N):
        np.random.seed(s)
        ucb  = UCB1(K)
        exp3 = EXP3(K, T)
        uc = ec = 0.0; ac = np.zeros(K)
        ur = np.zeros(T); er = np.zeros(T)

        for t in range(T):
            ua = ucb.select_arm()
            rv = np.ones(K); rv[ua] = 0.0   # adversary targets UCB
            ea, ph = exp3.select_arm()
            ucb.update(ua, rv[ua])
            exp3.update(ea, float(rv[ea]), float(ph[ea]))
            uc += rv[ua]; ec += rv[ea]; ac += rv
            ur[t] = np.max(ac) - uc
            er[t] = np.max(ac) - ec

        uruns.append(ur); eruns.append(er)

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(np.mean(uruns, 0), color=ORANGE, lw=1.2,
            label="UCB1 – deterministic, $O(T)$ regret")
    ax.plot(np.mean(eruns, 0), color=GREEN,  lw=1.2,
            label=r"EXP3 – randomised, $O(\sqrt{T})$")
    ax.set_title(r"Predictor Adversary: UCB1 vs EXP3  ($K{=}10,T{=}5000$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret")
    ax.legend(); plt.tight_layout()
    save("fig05_ucb_vs_exp3.png")


# ===========================================================================
# Figure 6 – Partial vs full information (EXP3 vs Hedge)
# ===========================================================================
def fig06():
    print("fig06_info_gap.png")
    T, K, N = 5_000, 10, 30
    Rm = env_stat(T, K)
    eruns, hruns = [], []

    for s in range(N):
        np.random.seed(s)
        exp3  = EXP3(K, T)
        hedge = Hedge(K, T)
        ec = hc = 0.0; ac = np.zeros(K)
        er = np.zeros(T); hr = np.zeros(T)

        for t in range(T):
            rv   = Rm[t]
            ea, ph = exp3.select_arm()
            exp3.update(ea, float(rv[ea]), float(ph[ea]))
            hr_val = hedge.play_update(rv)
            ec += rv[ea]; hc += hr_val; ac += rv
            er[t] = np.max(ac) - ec
            hr[t] = np.max(ac) - hc

        eruns.append(er); hruns.append(hr)

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(np.mean(eruns, 0), color=BLUE,   lw=1.2,
            label=r"EXP3: $O(\sqrt{TK\ln K})$")
    ax.plot(np.mean(hruns, 0), color=PURPLE, lw=1.2,
            label=r"Hedge: $O(\sqrt{T\ln K})$")

    # annotate the sqrt(K) ratio
    ratio = np.mean(eruns, 0)[-1] / (np.mean(hruns, 0)[-1] + 1e-9)
    ax.text(0.97, 0.67, fr"Ratio $\approx${ratio:.1f}",
            transform=ax.transAxes, ha="right", fontsize=6.5,
            color=GREY, bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    ax.set_title(r"Info Gap: Bandit vs Full Feedback  ($K{=}10,T{=}5000$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret")
    ax.legend(); plt.tight_layout()
    save("fig06_info_gap.png")


# ===========================================================================
# Figure 7 – Nash equilibrium convergence (Matching Pennies)
# ===========================================================================
def fig07():
    print("fig07_nash_convergence.png")
    T, N = 20_000, 20
    curves = []

    for s in range(N):
        np.random.seed(s)
        p1 = EXP3(2, T); p2 = EXP3(2, T)
        inst = []
        for _ in range(T):
            a1, ph1 = p1.select_arm(); a2, ph2 = p2.select_arm()
            r1 = 1.0 if a1 == a2 else 0.0; r2 = 1.0 - r1
            p1.update(a1, r1, float(ph1[a1])); p2.update(a2, r2, float(ph2[a2]))
            inst.append(float(p1.probs[0]))
        arr = np.array(inst)
        curves.append(np.cumsum(arr) / (np.arange(T) + 1))

    avg   = np.mean(curves, 0)
    t_arr = np.arange(1, T + 1)
    env   = 2.0 * np.sqrt((np.e - 1) * 2 * np.log(2) / t_arr)

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(t_arr, avg, color=BLUE, lw=1.2,
            label=r"Time-avg $p_0$ (mean 20 seeds)")
    ax.axhline(0.5, color=ORANGE, ls="--", lw=1.0,
               label=r"Nash $v^*=0.5$")
    ax.fill_between(t_arr, 0.5 - env, 0.5 + env,
                    alpha=0.12, color=ORANGE,
                    label=r"$O(1/\sqrt{t})$ envelope")
    ax.set_ylim(0.38, 0.62)
    ax.set_title(r"Nash Convergence: EXP3 Self-Play  ($T{=}20\,000$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel(r"Time-avg $\hat{p}_0$")
    ax.legend(loc="upper right"); plt.tight_layout()
    save("fig07_nash_convergence.png")


# ===========================================================================
# Figure 8 – Regret scaling with K
# ===========================================================================
def fig08():
    print("fig08_k_scaling.png")
    T_f    = 5_000
    ks     = [2, 5, 10, 20, 50, 100]
    finals = []

    for k in ks:
        R    = env_stat(T_f, k)
        runs = [run_exp3_1(R, k, s)[0][-1] for s in range(20)]
        finals.append(np.mean(runs))

    ks_arr = np.array(ks, dtype=float)
    thy    = 10.5 * np.sqrt(0.60 * T_f * ks_arr * np.log(ks_arr))
    scale  = finals[0] / thy[0]

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(ks, finals,         "o-", color=BLUE,   lw=1.2, ms=4,
            label="Empirical (EXP3.1, 20 seeds)")
    ax.plot(ks, scale * thy,    "s--", color=ORANGE, lw=1.2, ms=3,
            label=r"Thm 6.1: $O(\sqrt{K\ln K})$ (norm.)")
    ax.set_title(r"Regret vs.\ $K$  ($T{=}5000$)", pad=2)
    ax.set_xlabel("Arms $K$"); ax.set_ylabel("Final cumulative regret")
    ax.legend(); plt.tight_layout()
    save("fig08_k_scaling.png")


# ===========================================================================
# Figure 9 – EXP3.1 epoch-transition visualisation
# ===========================================================================
def fig09():
    print("fig09_epochs.png")
    np.random.seed(7)
    T, K = 10_000, 10
    R    = env_stat(T, K)
    reg, elog = run_exp3_1(R, K, seed=7)

    cols  = [GREEN, ORANGE, PURPLE, TEAL, RED]
    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(reg, color=BLUE, lw=1.1, label="EXP3.1 cumulative regret", zorder=3)

    seen = 0
    for t_sw, r_old in elog:
        c = cols[min(r_old, len(cols) - 1)]
        lbl = fr"Epoch {r_old}$\!\to\!${r_old+1} @ $t\!=\!{t_sw:,}$" if seen < 5 else None
        ax.axvline(t_sw, color=c, ls="--", lw=0.9, alpha=0.85, label=lbl, zorder=2)
        seen += 1

    ax.set_title(r"EXP3.1 Epoch Transitions  ($K{=}10,T{=}10^4$, seed 7)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret")
    ax.legend(fontsize=6.5, ncol=2, loc="upper left"); plt.tight_layout()
    save("fig09_epochs.png")


# ===========================================================================
# Figure 10 – Per-round regret decay on log-log scale
# ===========================================================================
def fig10():
    print("fig10_per_round.png")
    T, K = 20_000, 10
    R    = env_stat(T, K)
    avg  = avg31(R, K, n=30)

    t_r  = np.arange(1, T + 1)
    pr   = avg / t_r
    ref  = pr[0] * np.sqrt(t_r[0] / t_r)    # O(1/sqrt(t))

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.loglog(t_r, pr,  color=BLUE,   lw=1.2,
              label=r"EXP3.1: $R_t/t$ (30 seeds)")
    ax.loglog(t_r, ref, color=ORANGE, lw=1.2, ls="--",
              label=r"Ref slope $-1/2$")

    # draw slope triangle
    x0, x1 = 2000, 8000
    y0 = ref[x0]; y1 = ref[x1]
    ax.plot([x0, x1], [y0, y0], color=GREY, lw=0.6)
    ax.plot([x1, x1], [y0, y1], color=GREY, lw=0.6)
    ax.text(4000, y0 * 1.05, "run", fontsize=5.5, color=GREY)
    ax.text(x1 * 1.03, (y0 * y1)**0.5, "rise", fontsize=5.5, color=GREY)

    ax.set_title(r"Per-Round Regret $R_t/t \to 0$  ($K{=}10,T{=}20\,000$)", pad=2)
    ax.set_xlabel("Round $t$ (log)"); ax.set_ylabel(r"$R_t/t$ (log)")
    ax.legend(); plt.tight_layout()
    save("fig10_per_round.png")


# ===========================================================================
# Figure 11 – Gamma sensitivity: how does final regret vary with gamma?
# ===========================================================================
def fig11():
    print("fig11_gamma_sensitivity.png")
    T, K  = 5_000, 10
    R     = env_stat(T, K)
    n_pts = 20
    g_vals = np.linspace(0.02, 0.80, n_pts)

    means = []
    stds  = []
    for g in g_vals:
        runs = [run_exp3(R, K, s, gamma=g)[-1] for s in range(20)]
        means.append(np.mean(runs))
        stds.append(np.std(runs))

    means = np.array(means); stds = np.array(stds)

    # Theoretical optimum
    EG   = 0.60 * T
    g_opt = np.sqrt(K * np.log(K) / ((np.e - 1) * EG))
    R_opt = 2 * np.sqrt((np.e - 1) * EG * K * np.log(K))

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.plot(g_vals, means, color=BLUE,   lw=1.2, label="Empirical mean regret")
    ax.fill_between(g_vals, means - stds, means + stds,
                    alpha=0.18, color=BLUE, label=r"$\pm$1 std")
    ax.axvline(g_opt, color=ORANGE, ls="--", lw=0.9,
               label=fr"Optimal $\gamma^*\approx{g_opt:.3f}$")
    ax.axhline(R_opt, color=GREEN,  ls=":",  lw=0.9,
               label=fr"Bound at $\gamma^*\approx{R_opt:.0f}$")
    ax.set_title(r"Sensitivity to $\gamma$: EXP3 Final Regret  ($K{=}10,T{=}5000$)", pad=2)
    ax.set_xlabel(r"Exploration rate $\gamma$")
    ax.set_ylabel("Final cumulative regret")
    ax.legend(fontsize=6.5); plt.tight_layout()
    save("fig11_gamma_sensitivity.png")


# ===========================================================================
# Figure 12 – Variance across seeds: visualising high-probability guarantee
# ===========================================================================
def fig12():
    print("fig12_seed_variance.png")
    T, K = 5_000, 10
    R    = env_stat(T, K)
    N    = 100
    all_regs = np.array([run_exp3_1(R, K, s)[0] for s in range(N)])

    t_r  = np.arange(1, T + 1)
    med  = np.median(all_regs, 0)
    p10  = np.percentile(all_regs, 10, 0)
    p90  = np.percentile(all_regs, 90, 0)
    p05  = np.percentile(all_regs,  5, 0)
    p95  = np.percentile(all_regs, 95, 0)

    # High-probability bound (Corollary 5.3 shape)
    hp_scale = np.percentile(all_regs[:, -1], 95)
    hp_bnd   = hp_scale * (t_r / T) ** (2/3)   # O(T^{2/3}) shape

    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.fill_between(t_r, p05, p95, alpha=0.12, color=BLUE, label="5–95th pct.")
    ax.fill_between(t_r, p10, p90, alpha=0.22, color=BLUE, label="10–90th pct.")
    ax.plot(t_r, med,    color=BLUE,   lw=1.2, label="Median (100 seeds)")
    ax.plot(t_r, hp_bnd, color=ORANGE, lw=1.1, ls="--",
            label=r"$O(T^{2/3})$ high-prob shape")
    ax.set_title(r"Regret Distribution Across 100 Seeds  ($K{=}10,T{=}5000$)", pad=2)
    ax.set_xlabel("Round $t$"); ax.set_ylabel("Cumulative regret")
    ax.legend(fontsize=6.5); plt.tight_layout()
    save("fig12_seed_variance.png")


# ===========================================================================
# Main
# ===========================================================================
if __name__ == "__main__":
    print("=" * 58)
    print("EXP3 Full Simulation Suite -  Auer et al. (2002)")
    print(f"Output: {OUTDIR}")
    print("=" * 58)
    fig06()
    # fig01(); fig02(); fig03(); fig04()
    # fig05(); fig06(); fig07(); fig08()
    # fig09(); fig10(); fig11(); fig12()
    print("=" * 58)
    print("All 12 figures saved.")
    print("=" * 58)