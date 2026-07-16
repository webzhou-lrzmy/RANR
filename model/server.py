"""
RANR 服务器模块

每轮流程:
    1. 收集所有客户端的 {u_hat_i, s_i}
    2. 根据 CountSketch 签名估计残差相似度矩阵 rho
    3. 通过熵正则化路由计算权重矩阵 alpha
    4. 个性化聚合: u_bar_i = sum_j alpha_ij * u_hat_j
    5. 将 {u_bar_i} 分发回各客户端
"""
import numpy as np
from typing import List


class RANRServer:
    """RANR 服务器"""

    def __init__(self, n_clients: int, routing):
        self.n_clients = n_clients
        self.routing = routing

    def estimate_residual_similarity(self, sketches: List[np.ndarray],
                                     countsketch) -> np.ndarray:
        """
        估计所有客户端之间的残差相似度矩阵

            rho_ij = <s_i, s_j> / (||s_i|| * ||s_j|| + eps)

        Returns: n×n 相似度矩阵
        """
        n = len(sketches)
        similarity = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity[i, j] = 1.0
                elif j > i:
                    # 利用对称性, 只计算上三角
                    sim = countsketch.estimate_similarity(sketches[i], sketches[j])
                    similarity[i, j] = sim
                    similarity[j, i] = sim

        return similarity

    def aggregate(self, compressed_updates: List[np.ndarray],
                  sketches: List[np.ndarray], countsketch):
        """
        完整的服务器端聚合流程

        Args:
            compressed_updates: 所有客户端的压缩更新 [u_hat_1, ..., u_hat_n]
            sketches:           所有客户端的残差签名 [s_1, ..., s_n]
            countsketch:        CountSketch 实例

        Returns:
            personalized_updates: 个性化聚合更新 [u_bar_1, ..., u_bar_n]
            routing_weights:      路由权重矩阵
            similarity:           相似度矩阵
        """
        # 1. 将压缩更新堆叠为 n×r 矩阵
        U_hat = np.stack(compressed_updates)

        # 2. 估计残差相似度
        similarity = self.estimate_residual_similarity(sketches, countsketch)

        # 3. 计算路由权重
        routing_weights = self.routing.compute_routing_weights(similarity)

        # 4. 个性化聚合
        personalized = self.routing.personalize_aggregate(U_hat, routing_weights)

        return personalized, routing_weights, similarity
