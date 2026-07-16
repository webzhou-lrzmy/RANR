"""
CountSketch 模块

将 d 维残差压缩为 C 维签名 (C << d),
支持无偏内积估计: E[<s_i, s_j>] = <r_i, r_j>
方差界: Var <= (1/C)(||r_i||^2 ||r_j||^2 + <r_i, r_j>^2)
"""
import numpy as np


class CountSketch:
    """CountSketch 紧凑哈希签名"""

    def __init__(self, d: int, C: int, seed: int = 42):
        """
        Args:
            d:   原始向量维度
            C:   Sketch 桶数量 (C << d)
            seed: 随机种子 (所有客户端共享相同哈希函数)
        """
        self.d = d
        self.C = C
        rng = np.random.RandomState(seed)
        # 桶哈希 h: [d] -> [C]
        self.h = rng.randint(0, C, size=d)
        # 符号哈希 sigma: [d] -> {+1, -1}
        self.sigma = rng.choice([-1, 1], size=d)

    def sketch(self, r: np.ndarray) -> np.ndarray:
        """
        计算向量 r 的 CountSketch 签名 s ∈ R^C

            s[k] = sum_{j: h(j)=k} sigma(j) * r[j]

        使用 np.add.at 向量化实现, 避免 Python 循环
        """
        s = np.zeros(self.C)
        np.add.at(s, self.h, self.sigma * r)
        return s

    def estimate_inner_product(self, s_i: np.ndarray, s_j: np.ndarray) -> float:
        """估计残差内积 <r_i, r_j> ~= <s_i, s_j>"""
        return float(np.dot(s_i, s_j))

    def estimate_similarity(self, s_i: np.ndarray, s_j: np.ndarray,
                            eps: float = 1e-8) -> float:
        """
        估计归一化残差相似度 rho_ij

            rho_ij = <s_i, s_j> / (||s_i|| * ||s_j|| + eps)
        """
        inner = np.dot(s_i, s_j)
        norm_i = np.linalg.norm(s_i)
        norm_j = np.linalg.norm(s_j)
        return float(inner / (norm_i * norm_j + eps))
