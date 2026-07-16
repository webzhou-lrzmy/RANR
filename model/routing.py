"""
熵正则化路由模块

将个性化聚合建模为概率单纯形上的熵正则化优化问题,
闭式解为 softmax 路由规则:

    alpha_ij = exp(rho_ij / tau) / sum_k exp(rho_ik / tau)
"""
import numpy as np


class EntropyRegularizedRouting:
    """熵正则化 softmax 路由"""

    def __init__(self, tau: float = 0.5):
        """
        Args:
            tau: 温度参数
                 tau -> 0:  硬路由 (one-hot)
                 tau -> ∞:  均匀聚合 (退化为 FedAvg)
        """
        self.tau = tau

    def compute_routing_weights(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """
        计算所有客户端的路由权重矩阵

        Args:
            similarity_matrix: n×n 相似度矩阵, 元素为 rho_ij

        Returns:
            routing_weights: n×n 路由权重矩阵, 每行和为1
        """
        n = similarity_matrix.shape
        weights = np.zeros_like(similarity_matrix)

        for i in range(n):
            rho_i = similarity_matrix[i]
            # 数值稳定性: 减去最大值防止 exp 溢出
            exp_rho = np.exp((rho_i - np.max(rho_i)) / self.tau)
            weights[i] = exp_rho / (np.sum(exp_rho) + 1e-10)

        return weights

    def personalize_aggregate(self, compressed_updates: np.ndarray,
                              routing_weights: np.ndarray) -> np.ndarray:
        """
        个性化聚合: u_bar_i = sum_j alpha_ij * u_hat_j

        Args:
            compressed_updates: n×r 矩阵, 每行是客户端 j 的压缩更新
            routing_weights:    n×n 矩阵, 每行是客户端 i 的路由权重

        Returns:
            personalized_updates: n×r 矩阵, 每行是客户端 i 的聚合更新
        """
        return routing_weights @ compressed_updates
