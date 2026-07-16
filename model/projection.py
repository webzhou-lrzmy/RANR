"""
共享子空间投影模块

将全梯度 g 分解为:
    - 通信分量: u = Q^T g  (r维, 被压缩后上传)
    - 残差分量: r = (I - P) g  (d维, 不传输, 仅做 CountSketch)
"""
import numpy as np


class SharedProjection:
    """共享正交投影矩阵 P_t = Q_t Q_t^T"""

    def __init__(self, d: int, r: int, seed: int = 42):
        """
        Args:
            d:   原始梯度维度
            r:   投影子空间维度 (r << d)
            seed: 随机种子
        """
        self.d = d
        self.r = r
        # 使用独立 RandomState, 不污染全局随机状态
        rng = np.random.RandomState(seed)
        A = rng.randn(d, r)
        # QR 分解得到列正交矩阵 Q: Q^T Q = I_r
        self.Q, _ = np.linalg.qr(A)
        # 投影矩阵 P = Q Q^T  (d×d)
        self.P = self.Q @ self.Q.T

    def project(self, g: np.ndarray) -> np.ndarray:
        """计算低维坐标 u = Q^T g  ∈ R^r"""
        return self.Q.T @ g

    def compute_residual(self, g: np.ndarray) -> np.ndarray:
        """计算残差 r = (I - P) g  ∈ R^d"""
        return g - self.P @ g

    def recover(self, u: np.ndarray) -> np.ndarray:
        """从低维坐标恢复高维向量 Q u  ∈ R^d"""
        return self.Q @ u
