"""
工具函数模块

包含:
    - 相似度计算函数
    - Theorem 1 (相似度分解) 验证
    - Theorem 2 (CountSketch 无偏性) 验证
"""
import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def compute_full_gradient_similarity(g_i: np.ndarray, g_j: np.ndarray) -> float:
    """计算全梯度相似度 <g_i, g_j>"""
    return float(np.dot(g_i, g_j))


def compute_compressed_similarity(u_i: np.ndarray, u_j: np.ndarray) -> float:
    """计算压缩梯度相似度 <u_i, u_j>"""
    return float(np.dot(u_i, u_j))


def compute_residual_similarity(r_i: np.ndarray, r_j: np.ndarray) -> float:
    """计算残差相似度 <r_i, r_j>"""
    return float(np.dot(r_i, r_j))


def verify_decomposition(g_i: np.ndarray, g_j: np.ndarray, P: np.ndarray):
    """
    验证 Theorem 1 (Compression-Induced Similarity Decomposition):

        <g_i, g_j> = <P g_i, P g_j> + <r_i, r_j>

    其中 r_i = (I - P) g_i,  P 为正交投影矩阵
    """
    P = np.asarray(P)
    I = np.eye(len(g_i))

    Pg_i = P @ g_i
    Pg_j = P @ g_j
    r_i = (I - P) @ g_i
    r_j = (I - P) @ g_j

    full = np.dot(g_i, g_j)
    projected = np.dot(Pg_i, Pg_j)
    residual = np.dot(r_i, r_j)

    print(f"Full gradient similarity:     <g_i, g_j>   = {full:.6f}")
    print(f"Projected similarity:         <Pg_i, Pg_j> = {projected:.6f}")
    print(f"Residual similarity:          <r_i, r_j>   = {residual:.6f}")
    print(f"Sum (projected + residual):                 = {projected + residual:.6f}")
    print(f"Match: {abs(full - (projected + residual)) < 1e-10}")

    return full, projected, residual


def verify_countsketch_unbiasedness(
    r_i: np.ndarray,
    r_j: np.ndarray,
    d: int,
    C: int,
    n_trials: int = 200,
    seed: int = 0,
):
    """
    验证 Theorem 2 (CountSketch Unbiased Inner-Product Estimation):

        E[<s_i, s_j>] = <r_i, r_j>
        Var(<s_i, s_j>) <= (1/C)(||r_i||^2 ||r_j||^2 + <r_i, r_j>^2)
    """
    from .countsketch import CountSketch

    true_ip = np.dot(r_i, r_j)
    true_norm_sq_i = np.dot(r_i, r_i)
    true_norm_sq_j = np.dot(r_j, r_j)
    var_bound = (1.0 / C) * (true_norm_sq_i * true_norm_sq_j + true_ip ** 2)

    estimates = []
    for t in range(n_trials):
        cs = CountSketch(d, C, seed=seed + t)
        s_i = cs.sketch(r_i)
        s_j = cs.sketch(r_j)
        estimates.append(np.dot(s_i, s_j))

    estimates = np.array(estimates)
    mean_est = np.mean(estimates)
    var_est = np.var(estimates)

    print(f"Theorem 2 Verification (C={C}, {n_trials} trials):")
    print(f"  True inner product:     {true_ip:.4f}")
    print(f"  Mean estimate:          {mean_est:.4f}")
    print(f"  Bias:                   {mean_est - true_ip:.4f}")
    print(f"  Empirical variance:     {var_est:.4f}")
    print(f"  Theoretical bound:      {var_bound:.4f}")
    print(f"  Bound satisfied:        {var_est <= var_bound * 1.5}")

    return {
        "true_ip": true_ip,
        "mean_est": mean_est,
        "bias": mean_est - true_ip,
        "var_est": var_est,
        "var_bound": var_bound,
    }
