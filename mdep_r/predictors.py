"""Predictors: Composite Linear+RBF GPR, NumPy B-Spline KAN, optional PyKAN, and baselines."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.interpolate import BSpline


def build_lag_window(series_1d, seq_len=10, horizon=1):
    z = np.asarray(series_1d, dtype=float).ravel()
    n = len(z) - seq_len - horizon + 1
    X = np.column_stack([z[i:i + n] for i in range(seq_len)])
    y = z[seq_len + horizon - 1:seq_len + horizon - 1 + n]
    return X, y


def evaluate_predictions(y_true, y_pred, y_std=None):
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    std_y = float(np.std(yt))
    nrmse = rmse / std_y if std_y > 1e-12 else np.nan
    rho = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    res = {"RMSE": rmse, "NRMSE": nrmse, "NRMSE_pct": 100.0 * nrmse, "Pearson_r": rho}
    if y_std is not None:
        s = np.maximum(np.asarray(y_std, dtype=float).ravel(), 1e-9)
        z = np.abs(yt - yp) / s
        res["Cov68"] = float(np.mean(z <= 1.0))
        res["Cov95"] = float(np.mean(z <= 1.96))
        res["MPLL"] = float(np.mean(-0.5 * np.log(2.0 * np.pi * (s ** 2)) - 0.5 * (z ** 2)))
    return res


class CompositeGPR:
    """Exact Gaussian Process Regression with Linear + RBF composite kernel."""
    def __init__(self, max_exact=1000):
        self.max_exact = max_exact

    def _K(self, X1, X2, ell, sf2, sl2):
        sq = np.maximum(
            np.sum(X1 ** 2, axis=1, keepdims=True) + np.sum(X2 ** 2, axis=1) - 2.0 * (X1 @ X2.T),
            0.0,
        )
        return sf2 * np.exp(-0.5 * sq / (ell ** 2)) + sl2 * (X1 @ X2.T)

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train, dtype=float).ravel()
        if len(X) > self.max_exact:
            idx = np.linspace(0, len(X) - 1, self.max_exact, dtype=int)
            X, y = X[idx], y[idx]
        self.X_tr = X
        self.y_mean = float(y.mean())
        yc = y - self.y_mean
        n_opt = min(len(X), 350)
        oi = np.linspace(0, len(X) - 1, n_opt, dtype=int)
        Xo, yo = X[oi], yc[oi]
        sq_o = np.maximum(np.sum(Xo ** 2, 1, keepdims=True) + np.sum(Xo ** 2, 1) - 2.0 * (Xo @ Xo.T), 0.0)
        lin_o = Xo @ Xo.T

        def nll(p):
            ell, sf2, sl2, sn2 = np.exp(p)
            K = sf2 * np.exp(-0.5 * sq_o / (ell ** 2)) + sl2 * lin_o + (sn2 + 1e-7) * np.eye(n_opt)
            try:
                L = cho_factor(K, lower=True)
                a = cho_solve(L, yo)
                return 0.5 * float(yo @ a) + float(np.sum(np.log(np.diag(L[0]))))
            except Exception:
                return 1e12

        res = minimize(
            nll,
            x0=np.array([0.8, 0.0, -2.5, -5.0]),
            bounds=[(-1.5, 4.0), (-4.0, 3.0), (-8.0, 2.0), (-12.0, 0.5)],
            method="L-BFGS-B",
        )
        self.ell, self.sf2, self.sl2, self.sn2 = [float(np.exp(v)) for v in res.x]
        K = self._K(X, X, self.ell, self.sf2, self.sl2) + (self.sn2 + 1e-7) * np.eye(len(X))
        self.L = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.L, yc)
        return self

    def predict(self, X_test, return_std=False):
        Xt = np.asarray(X_test, dtype=float)
        K_s = self._K(Xt, self.X_tr, self.ell, self.sf2, self.sl2)
        mu = self.y_mean + K_s @ self.alpha
        if not return_std:
            return mu
        V = cho_solve(self.L, K_s.T)
        k_diag = self.sf2 + self.sl2 * np.sum(Xt ** 2, axis=1) + self.sn2
        var = np.maximum(k_diag - np.sum(K_s.T * V, axis=0), 1e-10)
        return mu, np.sqrt(var)


class BSplineKAN:
    """Pure NumPy/SciPy cubic B-spline KAN [d_in, hidden, 1] trained via L-BFGS-B."""
    def __init__(self, hidden=6, grid=8, k=3, reg=1e-6, maxiter=150, seed=42):
        self.hidden = hidden
        self.grid = grid
        self.k = k
        self.reg = reg
        self.maxiter = maxiter
        self.seed = seed

    def _make_knots(self, lo=-3.5, hi=3.5):
        h = (hi - lo) / self.grid
        return np.linspace(lo - self.k * h, hi + self.k * h, self.grid + 2 * self.k + 1)

    def _basis_and_deriv(self, x, knots):
        xc = np.clip(x, knots[self.k] + 1e-6, knots[-self.k - 1] - 1e-6)
        n_b = len(knots) - self.k - 1
        spl = BSpline(knots, np.eye(n_b), self.k)
        return spl(xc), spl.derivative(1)(xc)

    @staticmethod
    def _silu(x):
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))
        return x * s, s + x * s * (1.0 - s)

    def fit(self, X_train, y_train, max_pts=1200):
        X, y = np.asarray(X_train, float), np.asarray(y_train, float).ravel()
        if len(X) > max_pts:
            idx = np.linspace(0, len(X) - 1, max_pts, dtype=int)
            X, y = X[idx], y[idx]
        n, d_in = X.shape
        H = self.hidden
        self.d_in = d_in
        self.knots1 = self._make_knots(-3.5, 3.5)
        self.knots2 = self._make_knots(-4.0, 4.0)
        M = len(self.knots1) - self.k - 1
        self.M = M

        B1 = np.zeros((n, d_in, M))
        S1 = np.zeros((n, d_in))
        for j in range(d_in):
            B1[:, j, :], _ = self._basis_and_deriv(X[:, j], self.knots1)
            S1[:, j], _ = self._silu(X[:, j])
        F1 = np.concatenate([B1, S1[:, :, None]], axis=2)

        p1, p2, p3 = d_in * (M + 1) * H, H, H * (M + 1)
        rng = np.random.default_rng(self.seed)
        th0 = np.concatenate([
            rng.normal(0.0, 0.15, p1), np.zeros(p2),
            rng.normal(0.0, 0.15, p3), np.array([float(y.mean())]),
        ])

        def unpack(th):
            return th[:p1].reshape(d_in, M + 1, H), th[p1:p1 + p2], th[p1 + p2:p1 + p2 + p3].reshape(H, M + 1), th[-1]

        def loss_grad(th):
            W1, b1, W2, b2 = unpack(th)
            z1 = np.einsum("ndm,dmh->nh", F1, W1) + b1[None, :]
            B2, dB2 = np.zeros((n, H, M)), np.zeros((n, H, M))
            S2, dS2 = np.zeros((n, H)), np.zeros((n, H))
            for hi in range(H):
                B2[:, hi, :], dB2[:, hi, :] = self._basis_and_deriv(z1[:, hi], self.knots2)
                S2[:, hi], dS2[:, hi] = self._silu(z1[:, hi])
            F2 = np.concatenate([B2, S2[:, :, None]], axis=2)
            dF2 = np.concatenate([dB2, dS2[:, :, None]], axis=2)
            yhat = np.einsum("nhm,hm->n", F2, W2) + b2
            err = yhat - y
            loss = float(0.5 * np.mean(err ** 2) + 0.5 * self.reg * (np.sum(W1 ** 2) + np.sum(W2 ** 2)))
            dy = err / n
            g_b2 = np.sum(dy)
            g_W2 = np.einsum("n,nhm->hm", dy, F2) + self.reg * W2
            dz1 = dy[:, None] * np.einsum("nhm,hm->nh", dF2, W2)
            g_b1 = np.sum(dz1, axis=0)
            g_W1 = np.einsum("ndm,nh->dmh", F1, dz1) + self.reg * W1
            return loss, np.concatenate([g_W1.ravel(), g_b1.ravel(), g_W2.ravel(), np.array([g_b2])])

        res = minimize(loss_grad, th0, jac=True, method="L-BFGS-B", options={"maxiter": self.maxiter})
        self.W1, self.b1, self.W2, self.b2 = unpack(res.x)
        return self

    def predict(self, X_test):
        X = np.asarray(X_test, float)
        n = len(X)
        B1, S1 = np.zeros((n, self.d_in, self.M)), np.zeros((n, self.d_in))
        for j in range(self.d_in):
            B1[:, j, :], _ = self._basis_and_deriv(X[:, j], self.knots1)
            S1[:, j], _ = self._silu(X[:, j])
        F1 = np.concatenate([B1, S1[:, :, None]], axis=2)
        z1 = np.einsum("ndm,dmh->nh", F1, self.W1) + self.b1[None, :]
        B2, S2 = np.zeros((n, self.hidden, self.M)), np.zeros((n, self.hidden))
        for hi in range(self.hidden):
            B2[:, hi, :], _ = self._basis_and_deriv(z1[:, hi], self.knots2)
            S2[:, hi], _ = self._silu(z1[:, hi])
        F2 = np.concatenate([B2, S2[:, :, None]], axis=2)
        return np.einsum("nhm,hm->n", F2, self.W2) + self.b2


class PyKANWrapper:
    """Drop-in wrapper for local pykan+torch; falls back to BSplineKAN if unavailable."""
    def __init__(self, hidden=5, grid=5, k=3, steps=20, seed=42):
        self.hidden = hidden
        self.grid = grid
        self.k = k
        self.steps = steps
        self.seed = seed
        self._backend = None

    def fit(self, X_train, y_train):
        try:
            import torch
            from kan import KAN
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(self.seed)
            ds = {
                "train_input": torch.tensor(X_train, dtype=torch.float32, device=device),
                "train_label": torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32, device=device),
                "test_input": torch.tensor(X_train[:10], dtype=torch.float32, device=device),
                "test_label": torch.tensor(y_train[:10].reshape(-1, 1), dtype=torch.float32, device=device),
            }
            self.device = device
            self.model = KAN(width=[X_train.shape[1], self.hidden, 1], grid=self.grid, k=self.k, seed=self.seed, device=device)
            self.model.fit(ds, opt="LBFGS", steps=self.steps, lamb=1e-3)
            self._backend = "pykan"
        except ImportError:
            self.model = BSplineKAN(hidden=self.hidden, grid=max(self.grid, 6), k=self.k, seed=self.seed).fit(X_train, y_train)
            self._backend = "numpy_kan"
        return self

    def predict(self, X_test):
        if self._backend == "pykan":
            import torch
            self.model.eval()
            with torch.no_grad():
                xt = torch.tensor(X_test, dtype=torch.float32, device=self.device)
                return self.model(xt).cpu().numpy().ravel()
        return self.model.predict(X_test)


class PersistenceModel:
    def fit(self, X, y): return self
    def predict(self, X): return np.asarray(X, float)[:, -1]


class RidgeAR:
    def __init__(self, alpha=1e-2): self.alpha = alpha
    def fit(self, X, y):
        Xa = np.column_stack([X, np.ones(len(X))])
        I = np.eye(Xa.shape[1]); I[-1, -1] = 0.0
        self.w = np.linalg.solve(Xa.T @ Xa + self.alpha * I, Xa.T @ y)
        return self
    def predict(self, X): return np.column_stack([X, np.ones(len(X))]) @ self.w


class RBFKernelRidge:
    def __init__(self, ell=2.5, lam=1e-2, max_pts=800):
        self.ell, self.lam, self.max_pts = ell, lam, max_pts
    def fit(self, X, y):
        if len(X) > self.max_pts:
            idx = np.linspace(0, len(X) - 1, self.max_pts, dtype=int)
            X, y = X[idx], y[idx]
        self.X_tr = X
        sq = np.maximum(np.sum(X ** 2, 1, keepdims=True) + np.sum(X ** 2, 1) - 2.0 * (X @ X.T), 0.0)
        K = np.exp(-0.5 * sq / (self.ell ** 2)) + self.lam * np.eye(len(X))
        self.alpha = cho_solve(cho_factor(K, lower=True), y)
        return self
    def predict(self, Xt):
        sq = np.maximum(np.sum(Xt ** 2, 1, keepdims=True) + np.sum(self.X_tr ** 2, 1) - 2.0 * (Xt @ self.X_tr.T), 0.0)
        return np.exp(-0.5 * sq / (self.ell ** 2)) @ self.alpha


class EchoStateRC:
    def __init__(self, reservoir_size=80, spectral_radius=0.9, sparsity=0.1, ridge=1e-2, seed=42):
        self.N_res, self.sr, self.sparsity, self.ridge, self.seed = reservoir_size, spectral_radius, sparsity, ridge, seed
    def _states(self, X):
        S = np.zeros((len(X), self.N_res))
        for i in range(len(X)):
            s = np.zeros(self.N_res)
            for u in X[i]:
                s = np.tanh(self.W_in * u + self.W @ s)
            S[i] = s
        return S
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.W_in = rng.uniform(-0.5, 0.5, self.N_res)
        W = rng.uniform(-0.5, 0.5, (self.N_res, self.N_res))
        W[rng.random(W.shape) > self.sparsity] = 0.0
        eig = np.max(np.abs(np.linalg.eigvals(W)))
        if eig > 1e-12: W *= self.sr / eig
        self.W = W
        Sa = np.column_stack([self._states(X), np.ones(len(X))])
        I = np.eye(Sa.shape[1]); I[-1, -1] = 0.0
        self.W_out = np.linalg.solve(Sa.T @ Sa + self.ridge * I, Sa.T @ y)
        return self
    def predict(self, X):
        return np.column_stack([self._states(X), np.ones(len(X))]) @ self.W_out
