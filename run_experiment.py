"""
===========================================================================
MDEP 一键完整预测实验入口（已与正文 Table 2 的吸引子定量评估标准严格对齐）
===========================================================================
"""
import os
import json
import random
import numpy as np
import pandas as pd

from mdep_r import (
    MDEPR, CompositeGPR, BSplineKAN, PyKANWrapper,
    PersistenceModel, RidgeAR, RBFKernelRidge, EchoStateRC,
    build_lag_window, evaluate_predictions, evaluate_attractor,
    load_multivariate_data, add_gaussian_noise,
    plot_embedding_diagnostics, plot_prediction_panel, plot_multistep_comparison,
)

# >>>>>>>>>>>>>>>>>>>>>>>> 仅需修改这里的数据接口 <<<<<<<<<<<<<<<<<<<<<<<<
CONFIG = {
    "experiment_name": "demo_chua",          # 输出子文件夹名称
    "data_path": "data/chua_xz.csv",
    # "data_path": "data/Dataset 4-Exchange rates.xlsx",   # 支持 .csv / .xlsx / .xls / .txt / .npy
    "has_header": "auto",                    # "auto" | True | False
    "cols": None,                            # 可选：指定使用哪些列，如 [0, 1]；None 表示全部列
    "max_rows": None,                        # 可选：截断最大行数；None 表示全部行
    "target_col": 0,                         # 预测目标变量列索引（从 0 开始）
    "train_ratio": 0.5,                      # 训练集比例（按时间顺序严格防泄露划分）
    "horizons": [1, 4, 8, 12, 16, 20, 24],   # 预测步长列表（完全解耦，不受嵌入维度 m 限制！）
    "noise_level": 0.0,                      # 可选附加高斯噪声比例（相对信号标准差，如 0.05）

    # 吸引子定量评估参数（严格对齐 run_irrelevant_and_pecuzal.py / 正文 Table 2）
    # Chua: dt=0.02, theiler=15 | Lorenz: dt=0.015, theiler=15 | Rossler: dt=0.05, theiler=10
    "dt": 0.02,                              # 采样间隔
    "theiler": 15,                           # Theiler 窗口
    "seed": 42,                              # 全局随机种子

    # MDEP 核心算法参数（严格对齐正文标准）
    "max_tau": 100,                           # 最大滞后搜索上限
    "max_m": 8,                              # 最大嵌入维度
    "max_init_vars": 3,                      # 初始低冗余变量上限
    "fnn_threshold": 0.01,                   # FNN 停止阈值
    "R_thresh": 10.0,                        # FNN 相对距离阈值
    "A_thresh": 2.0,                         # FNN 绝对距离阈值
    "relevance_gate": True,                  # 是否开启循环移位目标耦合门控
    "include_local_lags": False,             # 高频振荡信号（如 EEG）可设为 True

    # 回归模型参数
    "use_pykan": True,                       # 若本地已安装 torch+pykan，改为 True 自动调用 pykan
    "kan_seeds": 5,                          # KAN 集成运行种子数（用于计算预测不确定度）
    "kan_hidden": 6,                         # KAN 隐藏层宽度
    "kan_grid": 8,                           # KAN B-样条网格数
    "baseline_lag_window": 10,               # AR / SVR / RC 基线的滞后窗口长度
    "output_dir": "outputs",                 # 结果输出根目录
}
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>><<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


def run_pipeline(cfg):
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)

    out_dir = os.path.join(cfg["output_dir"], cfg["experiment_name"])
    os.makedirs(out_dir, exist_ok=True)

    # 1. 加载数据并按需加噪（在划分前加噪，严格防泄露）
    data_raw, var_names = load_multivariate_data(
        cfg["data_path"], has_header=cfg["has_header"],
        cols=cfg["cols"], max_rows=cfg["max_rows"],
    )
    data = add_gaussian_noise(data_raw, noise_level=cfg["noise_level"], seed=seed)
    n_tot, k = data.shape
    n_tr = int(n_tot * cfg["train_ratio"])
    X_tr, X_te = data[:n_tr], data[n_tr:]
    tcol = cfg["target_col"]
    print(f"[{cfg['experiment_name']}] Loaded {n_tot}x{k} | Train={len(X_tr)}, Test={len(X_te)} | Target={var_names[tcol]}")

    # 2. 仅在训练集上拟合 MDEP（防泄露核心，超参数与正文严格一致）
    emb = MDEPR(
        target_col=tcol,
        max_tau=cfg["max_tau"],
        max_m=cfg["max_m"],
        max_init_vars=cfg["max_init_vars"],
        R_thresh=cfg["R_thresh"],
        A_thresh=cfg["A_thresh"],
        fnn_threshold=cfg["fnn_threshold"],
        relevance_gate=cfg["relevance_gate"],
        include_local_lags=cfg["include_local_lags"],
    ).fit(X_tr)

    # 使用与正文 Table 2 完全一致的口径评估吸引子定量指标：
    # 在整段重构轨迹上显式传入 dt 和 theiler 调用 evaluate_attractor
    E_eval, _ = emb.transform(data, horizon=1)
    dt = cfg.get("dt", 1.0)
    theiler = cfg.get("theiler", 15)
    diag = evaluate_attractor(E_eval, dt=dt, theiler=theiler)
    emb.diagnostics_ = diag

    coords = [(var_names[v], d) for v, d in zip(emb.var_list_, emb.delay_list_)]
    print(f"  Active channels: {[var_names[v] for v in emb.active_vars_]}")
    print(f"  Selected embedding (dim={len(coords)}): {coords}")
    print(f"  Attractor diagnostics (full={len(E_eval)}, dt={dt}, theiler={theiler}): "
          f"{ {k_: round(v_, 4) for k_, v_ in diag.items()} }")

    # 保存嵌入诊断图（图 2 风格）
    Z_full = (data - emb.mu_) / emb.sigma_
    E_full = emb.get_future_query(data)
    plot_embedding_diagnostics(emb, Z_full, E_full, os.path.join(out_dir, "fig_embedding_diagnostics.png"))

    # 3. 逐预测步长 h 运行 MDEP (GPR & KAN) 及全基线对比
    all_rows = []
    multi_rows = []
    z_tr_1d = (X_tr[:, tcol] - emb.mu_[tcol]) / emb.sigma_[tcol]
    z_te_1d = (X_te[:, tcol] - emb.mu_[tcol]) / emb.sigma_[tcol]
    seq_len = cfg["baseline_lag_window"]

    for h in cfg["horizons"]:
        print(f"\n--- Evaluating Horizon h = {h} ---")
        E_tr, y_tr = emb.transform(X_tr, horizon=h)
        E_te, y_te = emb.transform(X_te, horizon=h)

        # (a) MDEP GPR (Linear + RBF 复合核)
        gpr = CompositeGPR(max_exact=1000).fit(E_tr, y_tr)
        gpr_mu, gpr_sd = gpr.predict(E_te, return_std=True)
        m_gpr = evaluate_predictions(y_te, gpr_mu, gpr_sd)

        # (b) MDEP KAN (多种子集成)
        kan_preds = []
        for s in range(cfg["kan_seeds"]):
            if cfg["use_pykan"]:
                mdl = PyKANWrapper(hidden=cfg["kan_hidden"], grid=cfg["kan_grid"], seed=10 + s).fit(E_tr, y_tr)
            else:
                mdl = BSplineKAN(hidden=cfg["kan_hidden"], grid=cfg["kan_grid"], seed=10 + s).fit(E_tr, y_tr)
            kan_preds.append(mdl.predict(E_te))
        kan_preds = np.array(kan_preds)
        kan_mu, kan_sd = kan_preds.mean(axis=0), kan_preds.std(axis=0)
        m_kan = evaluate_predictions(y_te, kan_mu, np.maximum(kan_sd, 1e-4))

        # (c) 消融基线：Vanilla GPR（无延迟嵌入，仅用当前时刻原始变量）
        Z_tr_raw = (X_tr - emb.mu_) / emb.sigma_
        Z_te_raw = (X_te - emb.mu_) / emb.sigma_
        vgpr = CompositeGPR(max_exact=1000).fit(Z_tr_raw[:-h], Z_tr_raw[h:, tcol])
        m_vgpr = evaluate_predictions(Z_te_raw[h:, tcol], vgpr.predict(Z_te_raw[:-h]))

        # (d) 单变量基线：Persistence, Linear AR, SVR/KRR, RC (ESN)
        Xu_tr, yu_tr = build_lag_window(z_tr_1d, seq_len=seq_len, horizon=h)
        Xu_te, yu_te = build_lag_window(z_te_1d, seq_len=seq_len, horizon=h)
        m_pers = evaluate_predictions(yu_te, PersistenceModel().fit(Xu_tr, yu_tr).predict(Xu_te))
        m_ar = evaluate_predictions(yu_te, RidgeAR(1e-2).fit(Xu_tr, yu_tr).predict(Xu_te))
        m_krr = evaluate_predictions(yu_te, RBFKernelRidge(2.5, 1e-2, 800).fit(Xu_tr, yu_tr).predict(Xu_te))
        m_rc = evaluate_predictions(yu_te, EchoStateRC(80, 0.9, 0.1, 1e-2, seed).fit(Xu_tr, yu_tr).predict(Xu_te))

        for name, m in [
            ("MDEP GPR", m_gpr), ("MDEP KAN", m_kan), ("Vanilla GPR", m_vgpr),
            ("Persistence", m_pers), ("Linear AR", m_ar), ("SVR/KRR", m_krr), ("RC (ESN)", m_rc),
        ]:
            row = {"Horizon": h, "Method": name, **{k_: round(v_, 4) for k_, v_ in m.items()}}
            all_rows.append(row)
            print(f"  {name:14s} | NRMSE={m['NRMSE']:.4f} ({m['NRMSE_pct']:6.2f}%) | r={m['Pearson_r']:.4f}")

        multi_rows.append({
            "Horizon": h,
            "MDEP_GPR_pct": m_gpr["NRMSE_pct"],
            "MDEP_KAN_pct": m_kan["NRMSE_pct"],
            "Linear_AR_pct": m_ar["NRMSE_pct"],
            "Persistence_pct": m_pers["NRMSE_pct"],
        })

        # 绘制预测结果对比图（图 3 风格）
        plot_prediction_panel(
            y_te, gpr_mu, gpr_sd, m_gpr, kan_mu, kan_sd, m_kan, h,
            os.path.join(out_dir, f"fig_prediction_h{h}.png"),
        )

    # 4. 保存全部结果表与多步对比图
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(os.path.join(out_dir, "metrics_all_methods.csv"), index=False)
    df_multi = pd.DataFrame(multi_rows)
    df_multi.to_csv(os.path.join(out_dir, "metrics_multistep.csv"), index=False)
    if len(cfg["horizons"]) >= 2:
        plot_multistep_comparison(df_multi, os.path.join(out_dir, "fig_multistep_horizon.png"))

    meta = {
        "config": cfg,
        "selected_coords": coords,
        "active_vars": [var_names[v] for v in emb.active_vars_],
        "attractor_diagnostics": {k_: float(v_) for k_, v_ in diag.items()},
    }
    with open(os.path.join(out_dir, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nDone! All tables and figures saved to: {out_dir}")


if __name__ == "__main__":
    run_pipeline(CONFIG)