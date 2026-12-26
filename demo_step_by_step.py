"""
===========================================================================
MDEP-R 完整分步演示脚本（demo_step_by_step.py）
放到 MDEP_R_Toolbox/ 目录下直接运行：python demo_step_by_step.py
完整打印：
  1. 原始输入矩阵与防泄露划分
  2. 嵌入过程（标准化 -> 目标耦合门控 -> 初始化 -> 逐轮 MI/FNN 迭代 -> 后验校验）
  3. 输出的相空间嵌入矩阵 E
  4. 构造的映射关系（训练集输入特征 E_tr -> 输出标签 y_tr，对比 h=1 与 h=4）
  5. 测试集预测结果（测试输入特征 E_te -> 真实值 / GPR 预测值±95%区间 / KAN 预测值）
===========================================================================
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from mdep_r import MDEPR, CompositeGPR, BSplineKAN, evaluate_predictions


def generate_toy_3var_data(n_pts=400, dt=0.02, seed=42):
    """构造 3 变量演示数据：Var1=Lorenz x (目标), Var2=Lorenz y (耦合), Var3=纯高斯白噪声。"""
    def lorenz(t, s):
        x, y, z = s
        return [10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z]

    transient = 200
    total = n_pts + transient
    sol = solve_ivp(lorenz, [0, total * dt], [5.0, 5.0, 5.0],
                    t_eval=np.arange(total) * dt, rtol=1e-9, atol=1e-11)
    lor = sol.y.T[transient:]  # (n_pts, 3)
    rng = np.random.default_rng(seed)
    noise_col = rng.normal(0.0, 1.0, size=(n_pts, 1))
    X = np.column_stack([lor[:, 0], lor[:, 1], noise_col])
    var_names = ["X1(Lorenz_x)", "X2(Lorenz_y)", "X3(WhiteNoise)"]
    return X, var_names


def main():
    # =====================================================================
    # 1. 原始输入数据与严格防泄露划分
    # =====================================================================
    X, var_names = generate_toy_3var_data(n_pts=400, dt=0.02, seed=42)
    n_tr = 200
    X_tr, X_te = X[:n_tr], X[n_tr:]

    print("=" * 75)
    print("【1. 原始输入数据】")
    print(f"总矩阵 X 形状: {X.shape} | 训练集 X_tr: {X_tr.shape} | 测试集 X_te: {X_te.shape}")
    print("X_tr 前 5 行（原始未标准化数值）:")
    df_in = pd.DataFrame(X_tr[:5], columns=var_names, index=[f"t={i+1}" for i in range(5)])
    print(df_in.round(4).to_string())

    # =====================================================================
    # 2. 嵌入过程（严格仅在训练集 X_tr 上拟合）
    # =====================================================================
    print("\n" + "=" * 75)
    print("【2. MDEP-R 嵌入过程（仅在训练集拟合）】")
    emb = MDEPR(
        target_col=0,
        max_tau=20,
        max_m=6,
        max_init_vars=2,
        fnn_threshold=0.01,
        R_thresh=10.0,
        A_thresh=2.0,
        relevance_gate=True,
        gate_lags=(0, 1, 2, 5),
        n_surrogates=40,
        gate_quantile=0.95,
        seed=42,
    ).fit(X_tr)
    print(pd.DataFrame((X_tr[:5] - emb.mu_) / emb.sigma_, columns=var_names, index=[f"t={i+1}" for i in range(5)]).round(4))
    print("Step 1 - 训练集冻结标准化参数:")
    for idx, name in enumerate(var_names):
        print(f"  {name:16s}: mu_tr = {emb.mu_[idx]:8.4f}, sigma_tr = {emb.sigma_[idx]:8.4f}")

    print("\nStep 2 - 循环时间移位目标耦合门控结果 (Target = X1):")
    for v, info in emb.gate_info_.items():
        status = "保留 (KEPT)" if info["kept"] else "剔除 (REJECTED)"
        obs_str = "Target" if np.isinf(info["obs"]) else f"{info['obs']:.4f}"
        print(f"  {var_names[v]:16s}: 观测跨MI = {obs_str:>8s} | 阈值 = {info['thresh']:.4f} --> {status}")

    print("\nStep 3 & 4 - 逐轮迭代选择 (最小平均互信息 + FNN 停止):")
    for it, ((bv, bt, bmi), dim_before, fnn_val) in enumerate(
        zip(emb.chosen_pairs_all_, emb.fnn_dims_, emb.fnn_vals_), start=1
    ):
        action = "低于阈值且维度>=3 -> 舍弃并停止" if (fnn_val < emb.fnn_threshold and dim_before >= 3) else "接受该坐标"
        print(f"  第 {it} 轮 (当前 {dim_before} 维 -> 试探 {dim_before+1} 维): "
              f"选中 ({var_names[bv]}, tau={bt}), MI={bmi:.4f}, FNN={fnn_val:.4f} [{action}]")

    coord_labels = [
        f"{var_names[v].split('(')[0]}(t)" if d == 0 else f"{var_names[v].split('(')[0]}(t-{d})"
        for v, d in zip(emb.var_list_, emb.delay_list_)
    ]
    print(f"\n最终选定嵌入坐标集 C (维度 m={len(coord_labels)}): {coord_labels}")
    print(f"后验吸引子重构校验: Uzal_L = {emb.diagnostics_['Uzal_L']:.4f}, "
          f"Kaplan-Glass = {emb.diagnostics_['KaplanGlass_Lambda']:.4f}, "
          f"CorrDim_D2 = {emb.diagnostics_['CorrDim_D2']:.4f}")

    # =====================================================================
    # 3. 输出的相空间嵌入矩阵 E（完整有效行）
    # =====================================================================
    print("\n" + "=" * 75)
    print("【3. 输出的相空间嵌入矩阵 E（训练集部分）】")
    E_tr_full = emb.get_future_query(X_tr)
    md = max(emb.delay_list_)
    t_all = [f"t={t}" for t in range(md + 1, n_tr + 1)]
    df_E = pd.DataFrame(E_tr_full, columns=coord_labels, index=t_all)
    print(f"最大选定滞后 tau_max_sel = {md}，故有效时间索引 t = {md+1}..{n_tr}，矩阵 E 形状: {E_tr_full.shape}")
    print("前 5 行:")
    print(df_E.head(5).round(4).to_string())
    print("后 3 行:")
    print(df_E.tail(3).round(4).to_string())

    # =====================================================================
    # 4. 构造的映射关系（训练集输入特征 E_tr -> 输出标签 y_tr）
    # =====================================================================
    for h in [1, 4]:
        print("\n" + "=" * 75)
        print(f"【4. 构造的监督映射关系：预测步长 h = {h}（直接多步映射，不受 m={len(coord_labels)} 限制）】")
        E_tr_h, y_tr_h = emb.transform(X_tr, horizon=h)
        t_valid = list(range(md + 1, n_tr - h + 1))
        df_map = pd.DataFrame(E_tr_h, columns=coord_labels)
        df_map.insert(0, "时刻 t", [f"t={t}" for t in t_valid])
        df_map[f"--> 目标标签 X1(t+{h})"] = y_tr_h
        df_map["对应目标时刻"] = [f"t={t+h}" for t in t_valid]
        print(f"有效训练样本对数: {len(E_tr_h)} (t={md+1}..{n_tr-h})；末尾 {h} 行 (t={n_tr-h+1}..{n_tr}) 留作未知未来预测。")
        print("前 5 对训练样本（输入特征 --> 输出标签）:")
        print(df_map.head(5).round(4).to_string(index=False))

    # =====================================================================
    # 5. 模型拟合与测试集预测结果（以 h=4 四步直接预测为例）
    # =====================================================================
    h = 4
    print("\n" + "=" * 75)
    print(f"【5. 测试集预测结果（以 h = {h} 四步直接预测为例）】")
    E_tr, y_tr = emb.transform(X_tr, horizon=h)
    E_te, y_te = emb.transform(X_te, horizon=h)

    gpr = CompositeGPR(max_exact=500).fit(E_tr, y_tr)
    gpr_mu, gpr_sd = gpr.predict(E_te, return_std=True)
    m_gpr = evaluate_predictions(y_te, gpr_mu, gpr_sd)

    kan = BSplineKAN(hidden=6, grid=8, k=3, reg=1e-5, maxiter=120, seed=42).fit(E_tr, y_tr)
    kan_pred = kan.predict(E_te)
    m_kan = evaluate_predictions(y_te, kan_pred)

    t_te_valid = list(range(n_tr + md + 1, len(X) - h + 1))
    df_pred = pd.DataFrame(E_te[:8], columns=coord_labels)
    df_pred.insert(0, "测试时刻 t", [f"t={t}" for t in t_te_valid[:8]])
    df_pred[f"真实值 X1(t+{h})"] = y_te[:8]
    df_pred["GPR 预测均值"] = gpr_mu[:8]
    df_pred["GPR 95%下界"] = gpr_mu[:8] - 1.96 * gpr_sd[:8]
    df_pred["GPR 95%上界"] = gpr_mu[:8] + 1.96 * gpr_sd[:8]
    df_pred["KAN 预测值"] = kan_pred[:8]

    print(f"测试集有效样本数: {len(E_te)} | 前 8 条预测明细（输入特征 --> 真实值 vs 预测值）:")
    print(df_pred.round(4).to_string(index=False))

    print("\n测试集整体评估指标（标准化尺度）:")
    print(f"  MDEP-R GPR | NRMSE = {m_gpr['NRMSE']:.4f} ({m_gpr['NRMSE_pct']:.2f}%) | "
          f"Pearson r = {m_gpr['Pearson_r']:.4f} | Cov95 = {m_gpr['Cov95']*100:.1f}%")
    print(f"  MDEP-R KAN | NRMSE = {m_kan['NRMSE']:.4f} ({m_kan['NRMSE_pct']:.2f}%) | "
          f"Pearson r = {m_kan['Pearson_r']:.4f}")


if __name__ == "__main__":
    main()