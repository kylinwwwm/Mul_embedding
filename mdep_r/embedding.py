"""MDEP-R (v2): Leak-free, target-anchored, relevance-gated multivariate delay embedding."""
import numpy as np
from scipy.spatial import cKDTree


def compute_mi_hist(x, y):
    """Freedman-Diaconis histogram mutual information (bins clipped to [10, 50])."""
    n = min(len(x), len(y))
    x = np.asarray(x[:n], dtype=float)
    y = np.asarray(y[:n], dtype=float)
    iqr_x = np.subtract(*np.percentile(x, [75, 25]))
    iqr_y = np.subtract(*np.percentile(y, [75, 25]))
    if iqr_x <= 1e-12 or iqr_y <= 1e-12:
        nbins = 10
    else:
        nbins_x = int(np.ceil((x.max() - x.min()) / (2.0 * iqr_x * (n ** (-1.0 / 3.0)))))
        nbins_y = int(np.ceil((y.max() - y.min()) / (2.0 * iqr_y * (n ** (-1.0 / 3.0)))))
        nbins = int(np.clip(min(nbins_x, nbins_y), 10, 50))
    h2d, _, _ = np.histogram2d(x, y, bins=nbins)
    total = h2d.sum()
    if total <= 0:
        return 0.0
    p_xy = h2d / total
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mask = p_xy > 0
    return float(np.sum(p_xy[mask] * np.log2(p_xy[mask] / (p_x * p_y)[mask])))


def find_first_local_minimum(values, threshold=np.exp(-1)):
    """3-strategy first local minimum selection on smoothed MI curve."""
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    for i in range(1, n - 1):
        if np.isfinite(vals[i - 1]) and np.isfinite(vals[i]) and np.isfinite(vals[i + 1]):
            if vals[i] < vals[i - 1] and vals[i] < vals[i + 1]:
                return float(vals[i]), i + 1, 1
    valid = vals[np.isfinite(vals)]
    if len(valid) == 0:
        return np.inf, 1, 0
    ref = float(vals[0]) if np.isfinite(vals[0]) else float(np.nanmean(vals))
    target = ref * threshold
    below = np.where(np.isfinite(vals) & (vals < target))[0]
    if len(below) > 0:
        idx0 = below[0]
        lo, hi = max(0, idx0 - 5), min(n, idx0 + 6)
        win = vals[lo:hi]
        best = int(np.nanargmin(np.abs(win - target)))
        tau = lo + best + 1
        return float(vals[tau - 1]), tau, 2
    best_idx = int(np.nanargmin(vals))
    return float(vals[best_idx]), best_idx + 1, 3


def compute_fnn_kdtree(T_m, T_m1, R_thresh=10.0, A_thresh=2.0, R_a=1.0):
    """Exact False Nearest Neighbors ratio via cKDTree."""
    n_pts = min(len(T_m), len(T_m1))
    Tm, Tm1 = T_m[:n_pts], T_m1[:n_pts]
    tree = cKDTree(Tm)
    dists, idxs = tree.query(Tm, k=2)
    dist1 = dists[:, 1]
    nn_idx = idxs[:, 1]
    dist2 = np.linalg.norm(Tm1 - Tm1[nn_idx], axis=1)
    cond1 = (dist1 > 1e-12) & (np.abs(dist2 - dist1) / np.maximum(dist1, 1e-12) > R_thresh)
    cond2 = (dist2 / max(R_a, 1e-12)) > A_thresh
    return float(np.mean(cond1 | cond2))


def uzal_l_statistic(X, T_horizon=1, k_nn=5, theiler=10, max_pts=1200):
    """Uzal et al. (2011) continuity L-statistic (lower/more negative = better unfolding)."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    if n > max_pts:
        X = X[::max(1, n // max_pts)]
        n = len(X)
    if n <= T_horizon + k_nn + 2 * theiler:
        return np.inf
    X_cur, X_fut = X[:-T_horizon], X[T_horizon:]
    m = len(X_cur)
    tree = cKDTree(X_cur)
    q_k = min(m, k_nn + 2 * theiler + 2)
    _, idxs = tree.query(X_cur, k=q_k)
    eps2_list, u2_list = [], []
    for i in range(m):
        valid_j = [j for j in idxs[i] if abs(j - i) > theiler][:k_nn]
        if len(valid_j) < k_nn:
            continue
        pts_cur = np.vstack([X_cur[i], X_cur[valid_j]])
        pts_fut = np.vstack([X_fut[i], X_fut[valid_j]])
        c_cur = pts_cur - pts_cur.mean(axis=0, keepdims=True)
        eps2 = float(np.mean(np.sum(c_cur ** 2, axis=1)))
        c_fut = pts_fut - pts_fut.mean(axis=0, keepdims=True)
        u2 = float(np.mean(np.sum(c_fut ** 2, axis=1)))
        if eps2 > 1e-12:
            eps2_list.append(eps2)
            u2_list.append(u2)
    if len(eps2_list) < 10:
        return np.inf
    eps2_arr, u2_arr = np.array(eps2_list), np.array(u2_list)
    sigma2 = np.mean(u2_arr / eps2_arr) / np.mean(1.0 / eps2_arr)
    return float(0.5 * np.log10(max(sigma2, 1e-15)))


def kaplan_glass_determinism(X, n_bins=8, min_pts_box=3, max_pts=2500):
    """Kaplan-Glass (1992) determinism statistic Lambda in [0, 1] (closer to 1 = deterministic)."""
    X = np.asarray(X, dtype=float)
    if len(X) > max_pts:
        X = X[:max_pts]
    disp = X[1:] - X[:-1]
    norms = np.linalg.norm(disp, axis=1, keepdims=True)
    valid = norms.ravel() > 1e-12
    pts = X[:-1][valid]
    unit_v = disp[valid] / norms[valid]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
    grid_idx = np.clip(np.floor((pts - lo) / span * n_bins).astype(int), 0, n_bins - 1)
    boxes = {}
    for idx_tuple, v in zip(map(tuple, grid_idx), unit_v):
        boxes.setdefault(idx_tuple, []).append(v)
    L_vals = []
    for vecs in boxes.values():
        b = len(vecs)
        if b >= min_pts_box:
            V = np.sum(vecs, axis=0)
            L_vals.append((float(np.dot(V, V)) - b) / (b * (b - 1)))
    return float(np.clip(np.mean(L_vals), 0.0, 1.0)) if L_vals else 0.0


def correlation_dimension_gp(X, theiler=10, max_pts=1200):
    """Grassberger-Procaccia correlation dimension D2."""
    X = np.asarray(X, dtype=float)
    if len(X) > max_pts:
        X = X[::max(1, len(X) // max_pts)]
    n = len(X)
    diff = X[:, None, :] - X[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    iu, ju = np.triu_indices(n, k=theiler + 1)
    d_vals = dist[iu, ju]
    d_vals = d_vals[d_vals > 1e-12]
    r_min, r_max = np.percentile(d_vals, 2), np.percentile(d_vals, 30)
    if r_max <= r_min * 1.5:
        return np.nan
    radii = np.geomspace(r_min, r_max, 15)
    C_r = np.array([np.mean(d_vals < r) for r in radii])
    mask = C_r > 0
    slope, _ = np.polyfit(np.log(radii[mask]), np.log(C_r[mask]), 1)
    return float(slope)


def rosenstein_lle(X, dt=1.0, theiler=15, max_step=60, max_pts=2000):
    """Rosenstein (1993) largest Lyapunov exponent (LLE)."""
    X = np.asarray(X, dtype=float)
    if len(X) > max_pts:
        X = X[:max_pts]
    n = len(X)
    m = n - max_step
    if m <= 2 * theiler + 10:
        return np.nan
    tree = cKDTree(X[:m])
    _, idxs = tree.query(X[:m], k=min(m, 2 * theiler + 5))
    nn = np.full(m, -1, dtype=int)
    for i in range(m):
        for j in idxs[i]:
            if abs(j - i) > theiler:
                nn[i] = j
                break
    valid = nn >= 0
    i_idx, j_idx = np.where(valid)[0], nn[valid]
    div = np.array([np.mean(np.log(np.maximum(np.linalg.norm(X[i_idx + s] - X[j_idx + s], axis=1), 1e-12))) for s in range(max_step)])
    fit_end = max(10, int(0.4 * max_step))
    slope, _ = np.polyfit(np.arange(1, fit_end) * dt, div[1:fit_end], 1)
    return float(slope)


def evaluate_attractor(X, dt=1.0, theiler=10):
    return {
        "Uzal_L": uzal_l_statistic(X, T_horizon=1, theiler=theiler),
        "KaplanGlass_Lambda": kaplan_glass_determinism(X),
        "CorrDim_D2": correlation_dimension_gp(X, theiler=theiler),
        "LLE_Rosenstein": rosenstein_lle(X, dt=dt, theiler=theiler),
    }


class MDEPR:
    """Target-Anchored, Relevance-Gated Adaptive Multivariate Delay Embedding (MDEP-R)."""

    def __init__(self, target_col=0, max_tau=None, max_m=8, max_init_vars=3,
                 R_thresh=10.0, A_thresh=2.0, fnn_threshold=0.01,
                 relevance_gate=True, gate_lags=(0, 5, 10, 20, 30),
                 n_surrogates=40, gate_quantile=0.95,
                 include_local_lags=False, max_mi_pts=2500, seed=42):
        self.target_col = target_col
        self.max_tau = max_tau
        self.max_m = max_m
        self.max_init_vars = max_init_vars
        self.R_thresh = R_thresh
        self.A_thresh = A_thresh
        self.fnn_threshold = fnn_threshold
        self.relevance_gate = relevance_gate
        self.gate_lags = gate_lags
        self.n_surrogates = n_surrogates
        self.gate_quantile = gate_quantile
        self.include_local_lags = include_local_lags
        self.max_mi_pts = max_mi_pts
        self.seed = seed

    @staticmethod
    def _build_causal(Z, var_list, delay_list):
        md = max(delay_list)
        t_idx = np.arange(md, len(Z))
        return np.column_stack([Z[t_idx - d, v] for v, d in zip(var_list, delay_list)])

    def fit(self, X_train):
        """Fit standardization, relevance gate, and (variable, lag) coordinates strictly on X_train."""
        X = np.asarray(X_train, dtype=float)
        n, k = X.shape
        self.mu_ = X.mean(axis=0)
        self.sigma_ = X.std(axis=0)
        self.sigma_[self.sigma_ < 1e-12] = 1.0
        Z = (X - self.mu_) / self.sigma_

        Z_mi = Z[-min(n, self.max_mi_pts):]
        n_mi = len(Z_mi)
        max_tau = self.max_tau if self.max_tau is not None else min(100, max(5, n_mi // 10))
        rng = np.random.default_rng(self.seed)

        # Phase 2: Circular Time-Shift Surrogate Target-Coupling Gate
        self.gate_info_ = {}
        if self.relevance_gate and k > 1:
            y_tgt = Z_mi[:, self.target_col]
            valid_lags = [lg for lg in self.gate_lags if lg < n_mi // 4]
            s_min = max(15, int(0.1 * n_mi))
            s_max = max(s_min + 1, n_mi - s_min)
            active = [self.target_col]
            self.gate_info_[self.target_col] = {"obs": np.inf, "thresh": 0.0, "kept": True}
            for v in range(k):
                if v == self.target_col:
                    continue
                zv = Z_mi[:, v]
                obs = max(compute_mi_hist(y_tgt[lg:], zv[:n_mi - lg] if lg > 0 else zv) for lg in valid_lags)
                surrs = []
                for sh in rng.integers(s_min, s_max, size=self.n_surrogates):
                    zvs = np.roll(zv, int(sh))
                    surrs.append(max(compute_mi_hist(y_tgt[lg:], zvs[:n_mi - lg] if lg > 0 else zvs) for lg in valid_lags))
                th = float(np.quantile(surrs, self.gate_quantile) + 2.0 * np.std(surrs))
                kept = obs > th
                self.gate_info_[v] = {"obs": float(obs), "thresh": th, "kept": kept}
                if kept:
                    active.append(v)
            self.active_vars_ = active
        else:
            self.active_vars_ = list(range(k))

        # Phase 3: Target-Anchored Low-Redundancy Initialization
        k_act = len(self.active_vars_)
        if k_act == 1:
            init_vars = [self.active_vars_[0]]
        else:
            corr_m = np.nan_to_num(np.corrcoef(Z_mi[:, self.active_vars_], rowvar=False), nan=0.0)
            mean_corr = np.mean(np.abs(corr_m - np.eye(k_act)), axis=1)
            order = np.argsort(mean_corr)
            num_init = min(self.max_init_vars, k_act)
            others = [self.active_vars_[idx] for idx in order if self.active_vars_[idx] != self.target_col]
            init_vars = [self.target_col] + others[:max(0, num_init - 1)]

        var_list = list(init_vars)
        delay_list = [0] * len(init_vars)
        if self.include_local_lags:
            for lg in (1, 2):
                var_list.append(self.target_col)
                delay_list.append(lg)
        used = set(zip(var_list, delay_list))

        E_mi = self._build_causal(Z_mi, var_list, delay_list)
        R_a = float(np.std(Z_mi[:, self.active_vars_]))
        self.mi_curves_all_ = []
        self.chosen_pairs_all_ = []
        self.fnn_dims_ = []
        self.fnn_vals_ = []
        self.strategy_history_ = []

        # Phase 4: Iterative Causal Backward-Lag Selection
        for _ in range(max(0, self.max_m - len(var_list))):
            cur_md = max(delay_list)
            m_cur = E_mi.shape[1]
            mi_mat = np.full((len(self.active_vars_), max_tau), np.nan)
            local_min_mi, local_min_tau, local_strat = [], [], []

            for vi, v in enumerate(self.active_vars_):
                curve = np.full(max_tau, np.nan)
                for tau in range(1, max_tau + 1):
                    if (v, tau) in used:
                        continue
                    md_new = max(cur_md, tau)
                    nr = n_mi - md_new
                    if nr < 40:
                        continue
                    E_sub = E_mi[-nr:]
                    cand = Z_mi[md_new - tau:md_new - tau + nr, v]
                    curve[tau - 1] = float(np.mean([compute_mi_hist(E_sub[:, c], cand) for c in range(m_cur)]))
                smooth = np.full(max_tau, np.nan)
                for ti in range(max_tau):
                    w = curve[max(0, ti - 2):min(max_tau, ti + 3)]
                    w = w[np.isfinite(w)]
                    if len(w) > 0:
                        smooth[ti] = np.mean(w)
                mi_mat[vi] = smooth
                mv, mt, st = find_first_local_minimum(smooth)
                local_min_mi.append(mv)
                local_min_tau.append(mt)
                local_strat.append(st)

            local_min_mi = np.array(local_min_mi)
            valid_idx = np.where(np.isfinite(local_min_mi))[0]
            if len(valid_idx) == 0:
                break
            best_vi = int(valid_idx[np.argmin(local_min_mi[valid_idx])])
            best_v = self.active_vars_[best_vi]
            best_tau = int(local_min_tau[best_vi])
            used.add((best_v, best_tau))

            self.mi_curves_all_.append(mi_mat)
            self.chosen_pairs_all_.append((best_v, best_tau, float(mi_mat[best_vi, best_tau - 1])))
            self.strategy_history_.append(int(local_strat[best_vi]))

            cand_v = var_list + [best_v]
            cand_d = delay_list + [best_tau]
            E_cand = self._build_causal(Z_mi, cand_v, cand_d)
            T_m = E_mi[-len(E_cand):]
            fnn = compute_fnn_kdtree(T_m, E_cand, R_thresh=self.R_thresh, A_thresh=self.A_thresh, R_a=R_a)
            self.fnn_dims_.append(m_cur)
            self.fnn_vals_.append(fnn)

            if fnn < self.fnn_threshold and m_cur >= 3:
                break
            var_list, delay_list, E_mi = cand_v, cand_d, E_cand
            if fnn < self.fnn_threshold or len(var_list) >= self.max_m:
                break

        self.var_list_ = var_list
        self.delay_list_ = delay_list

        # Phase 5: Post-embedding diagnostics on training attractor
        E_tr_full = self._build_causal(Z, var_list, delay_list)
        self.diagnostics_ = evaluate_attractor(E_tr_full, dt=1.0, theiler=min(15, max(2, len(E_tr_full) // 50)))
        return self

    def transform(self, X_data, horizon=1):
        """Construct causal embedding E_t and direct h-step target z_{i,t+h} using frozen train scalers."""
        Z = (np.asarray(X_data, dtype=float) - self.mu_) / self.sigma_
        md = max(self.delay_list_)
        n = len(Z)
        if n - md - horizon <= 0:
            raise ValueError(f"Series length {n} too short for max_lag={md} + horizon={horizon}.")
        t_idx = np.arange(md, n - horizon)
        E = np.column_stack([Z[t_idx - d, v] for v, d in zip(self.var_list_, self.delay_list_)])
        y = Z[t_idx + horizon, self.target_col]
        return E, y

    def get_future_query(self, X_data):
        """Return all valid causal embedding rows (including trailing h rows for future forecasting)."""
        Z = (np.asarray(X_data, dtype=float) - self.mu_) / self.sigma_
        md = max(self.delay_list_)
        t_idx = np.arange(md, len(Z))
        return np.column_stack([Z[t_idx - d, v] for v, d in zip(self.var_list_, self.delay_list_)])
