"""
RANR 主算法模块

Residual-Aware Network Routing (RANR)
通信高效的个性化联邦学习框架

完整训练流程 (Algorithm 1):
    for t = 0, 1, ..., T-1:
        [Client-side]
        for each client i in parallel:
            g_i <- nabla L_i(w_i)
            u_i <- Q^T g_i          # 投影到 r 维
            r_i <- g_i - Q u_i       # 残差
            u_hat_i <- C(u_i)        # 压缩
            s_i <- CS(r_i)           # CountSketch
            upload {u_hat_i, s_i}
        [Server-side]
        rho_ij <- <s_i,s_j> / (||s_i|| ||s_j|| + eps)
        alpha_ij <- softmax(rho_ij / tau)
        u_bar_i <- sum_j alpha_ij * u_hat_j
        [Client-side]
        w_i <- w_i - eta * Q * u_bar_i
"""
import numpy as np
from typing import List

from .projection import SharedProjection
from .compression import MagnitudeAwareSparsification
from .countsketch import CountSketch
from .routing import EntropyRegularizedRouting
from .client import RANRClient
from .server import RANRServer


class RANR:
    """Residual-Aware Network Routing 主算法"""

    def __init__(
        self,
        n_clients: int,
        d: int,                    # 模型参数维度
        r: int = 4,                # 投影子空间维度
        sketch_dim: int = 256,     # CountSketch 桶数量 C
        compression_ratio: float = 0.1,  # 压缩比例 q
        tau: float = 0.5,          # 路由温度
        learning_rate: float = 0.01,
        seed: int = 42,
    ):
        self.n_clients = n_clients
        self.d = d
        self.r = r

        # 共享组件 (所有客户端共用)
        self.projection = SharedProjection(d, r, seed=seed)
        self.compressor = MagnitudeAwareSparsification(compression_ratio)
        self.countsketch = CountSketch(d, sketch_dim, seed=seed)
        self.routing = EntropyRegularizedRouting(tau)

        # 服务器
        self.server = RANRServer(n_clients, self.routing)

        # 客户端
        self.clients: List[RANRClient] = []
        rng = np.random.RandomState(seed)
        for i in range(n_clients):
            w_init = rng.randn(d) * 0.01
            client = RANRClient(
                client_id=i,
                model_params=w_init,
                projection=self.projection,
                compressor=self.compressor,
                countsketch=self.countsketch,
                learning_rate=learning_rate,
            )
            self.clients.append(client)

    def train_round(self, datasets: List) -> dict:
        """执行一轮通信"""
        # ---- 1. 客户端并行计算与上传 ----
        compressed_updates = []
        sketches = []

        for client, dataset in zip(self.clients, datasets):
            u_hat, s = client.local_step(dataset)
            compressed_updates.append(u_hat)
            sketches.append(s)

        # ---- 2. 服务器聚合 ----
        personalized_updates, routing_weights, similarity = self.server.aggregate(
            compressed_updates, sketches, self.countsketch
        )

        # ---- 3. 客户端接收个性化更新并更新模型 ----
        for client, u_bar in zip(self.clients, personalized_updates):
            client.update_model(u_bar)

        return {
            "similarity_matrix": similarity,
            "routing_weights": routing_weights,
            "avg_similarity": float(np.mean(similarity)),
            "max_routing_entropy": float(
                np.mean([-np.sum(w * np.log(w + 1e-10)) for w in routing_weights])
            ),
        }

    def train(self, datasets: List, num_rounds: int = 500,
              verbose: bool = True) -> List[dict]:
        """完整训练流程"""
        history = []
        for t in range(num_rounds):
            info = self.train_round(datasets)
            history.append(info)

            if verbose and (t % 50 == 0 or t == num_rounds - 1):
                print(
                    f"Round {t:4d}/{num_rounds}  "
                    f"Avg sim = {info['avg_similarity']:.4f}  "
                    f"Entropy = {info['max_routing_entropy']:.4f}"
                )

        return history

    def get_client_params(self) -> List[np.ndarray]:
        """获取所有客户端的当前模型参数"""
        return [client.w.copy() for client in self.clients]
