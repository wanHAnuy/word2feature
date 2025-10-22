import numpy as np
import pandas as pd

# =============================
# 线性段识别
# =============================
def linear_region_fit(d, F, mape_thresh=None, min_pts=4):
    """
    自动识别线性段并返回斜率、截距、线性结束索引
    """
    d, F = np.array(d), np.array(F)
    if len(d) < min_pts:
        return 0.0, 0.0, 0

    if mape_thresh is None:
        mape_thresh = 0.02 if len(d) > 30 else 0.03

    best_idx = min_pts
    for i in range(min_pts, len(d)):
        x = d[:i + 1]
        y = F[:i + 1]
        A = np.vstack([x, np.ones_like(x)]).T
        m, b = np.linalg.lstsq(A, y, rcond=None)[0]
        yhat = m * x + b
        mape = np.mean(np.abs((y - yhat) / np.maximum(np.abs(y), 1e-6)))
        if mape <= mape_thresh:
            best_idx = i
        else:
            break

    A = np.vstack([d[:best_idx + 1], np.ones(best_idx + 1)]).T
    m, b = np.linalg.lstsq(A, F[:best_idx + 1], rcond=None)[0]
    return m, b, best_idx


# =============================
# 静态曲线特征提取
# =============================
def basic_features(d, F, L0=4.0, rho_r=1.0, V0=1.0, prefix="static"):
    """
    提取静态力学特征（压缩/剪切皆可）
    """
    d, F = np.array(d), np.array(F)
    K, b, lin_idx = linear_region_fit(d, F)

    # 0.4% 偏移屈服点
def basic_features(d, F, L0=4.0, rho_r=1.0, V0=1.0, prefix="static"):
    """
    提取静态力学特征（压缩/剪切皆可）
    """
    d, F = np.array(d), np.array(F)
    # 自动识别线性区末端
    _, _, lin_idx = linear_region_fit(d, F)
    lin_idx = max(lin_idx, 2)

    # 1) 强制过原点的初始刚度
    x = d[:lin_idx+1]; y = F[:lin_idx+1]
    K = (x @ y) / max(x @ x, 1e-12)
    b = 0.0

    # 2) 0.5% 偏移（蜂窝/聚合物更稳健）
    offset = 0.005 * L0

    # 3) 过零式屈服判定（略过最早的若干点）
    F_off = K * (d - offset) + b
    diff = F - F_off
    start = np.searchsorted(d, max(offset, 0.02))
    cross = np.where((diff[1:] <= 0) & (diff[:-1] > 0))[0]
    cross = cross[cross >= start-1] if cross.size else cross
    yield_idx = (cross[0] + 1) if cross.size else np.argmax(F)

    # 能量与特征
    E_total = np.trapz(F, d)
    E_lin = np.trapz(F[:lin_idx + 1], d[:lin_idx + 1])
    Fmax = float(F.max())
    d_Fmax = float(d[F.argmax()])
    strain_max = float(d[-1] / L0)
    strain_yield = float(d[yield_idx] / L0)

    # 比吸能 SEA
    SEA_total = E_total / (rho_r * V0)
    SEA_lin = E_lin / (rho_r * V0)

    return {
        f"{prefix}_K_initial": K,
        f"{prefix}_linear_end_disp": d[lin_idx],
        f"{prefix}_yield_disp": d[yield_idx],
        f"{prefix}_yield_force": F[yield_idx],
        f"{prefix}_Fmax": Fmax,
        f"{prefix}_disp_at_Fmax": d_Fmax,
        f"{prefix}_total_energy": E_total,
        f"{prefix}_linear_energy": E_lin,
        f"{prefix}_SEA_total": SEA_total,
        f"{prefix}_SEA_linear": SEA_lin,
        f"{prefix}_max_strain": strain_max,
        f"{prefix}_yield_strain": strain_yield
    }



# =============================
# 动态曲线特征提取
# =============================
def dynamic_features(d, F, L0=4.0, rho_r=1.0, V0=1.0, prefix="dyn_comp"):
    """
    提取动态力学特征（压缩/剪切）
    """
    d, F = np.array(d), np.array(F)
    idx_peak = np.argmax(F)
    K, _, _ = linear_region_fit(d[:idx_peak], F[:idx_peak])

    # 分段能量积分
    E_abs = np.trapz(np.clip(F[:idx_peak], 0, None), d[:idx_peak])       # 加载能量
    E_rel = np.trapz(np.clip(F[idx_peak:], 0, None), d[idx_peak:])       # 卸载能量
    R = min(abs(E_rel / E_abs), 1.0) if E_abs > 1e-9 else 0
    res_disp = d[-1] - d[idx_peak]

    Fmax = float(F[idx_peak])
    d_Fmax = float(d[idx_peak])
    strain_max = float(d[-1] / L0)

    # 比吸能 SEA
    SEA_abs = E_abs / (rho_r * V0)
    SEA_rel = E_rel / (rho_r * V0)
    SEA_total = (E_abs + E_rel) / (rho_r * V0)

    return {
        f"{prefix}_K_dynamic": K,
        f"{prefix}_Fmax": Fmax,
        f"{prefix}_disp_at_Fmax": d_Fmax,
        f"{prefix}_Eabs": E_abs,
        f"{prefix}_Erel": E_rel,
        f"{prefix}_SEA_abs": SEA_abs,
        f"{prefix}_SEA_rel": SEA_rel,
        f"{prefix}_SEA_total": SEA_total,
        f"{prefix}_R": R,
        f"{prefix}_residual_disp": res_disp,
        f"{prefix}_max_strain": strain_max
    }


# =============================
# 主函数：汇总全部曲线
# =============================
def extract_all_features(data, L0=4.0, rho_r=1.0, V0=1.0):
    results = {}

    # 静态压载
    results.update(basic_features(data["static_curve"]["displacement"],
                                  data["static_curve"]["force"],
                                  L0=L0, rho_r=rho_r, V0=V0,
                                  prefix="static_comp"))

    return pd.DataFrame(list(results.items()), columns=["Feature", "Value"])


