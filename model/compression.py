"""
压缩算子 C 模块

提供两种压缩器:
    - MagnitudeAwareSparsification: 基于幅度的无偏随机稀疏化
    - IdentityCompression:          恒等映射 (消融实验用)
"""
import numpy as np


class MagnitudeAwareSparsification:
    """
    基于幅度的无偏随机稀疏化压缩算子

    以与 |v_i| 成正比的概率选取 k 个坐标, 对选中坐标做
    Horvitz-Thompson 缩放以保证无偏性: E[C(v)] = v
    """

    def __init__(self, ratio: float = 0.1):
        """
        Args:
            ratio: 保留比例 q (0 < ratio <= 1)
        """
        self.ratio = ratio

    def compress(self, v: np.ndarray) -> np.ndarray:
        """压缩向量 v, 返回无偏稀疏估计"""
        d = len(v)
        k = max(1, int(self.ratio * d))

        # 概率与幅度成正比
        abs_v = np.abs(v)
        total = np.sum(abs_v)
        if total < 1e-12:
            return np.zeros_like(v)

        probs = abs_v / total
        # 将零概率替换为极小值, 防止除零
        probs = np.where(probs <= 0, 1e-12, probs)
        probs = probs / np.sum(probs)

        indices = np.random.choice(d, size=k, replace=False, p=probs)

        v_hat = np.zeros_like(v)
        for idx in indices:
            v_hat[idx] = v[idx] / (k * probs[idx])

        return v_hat

    def compress_deterministic(self, v: np.ndarray) -> np.ndarray:
        """确定性 Top-K 压缩 (对比实验用)"""
        d = len(v)
        k = max(1, int(self.ratio * d))
        indices = np.argsort(np.abs(v))[-k:]
        v_hat = np.zeros_like(v)
        v_hat[indices] = v[indices] * (d / k)
        return v_hat


class IdentityCompression:
    """恒等压缩 (无压缩), 用于消融实验"""

    def compress(self, v: np.ndarray) -> np.ndarray:
        return v.copy()
