"""
RANR 客户端模块

每轮流程:
    1. 计算本地梯度 g
    2. 投影分解: u = Q^T g,  r = (I-P) g
    3. 压缩:    u_hat = C(u)
    4. 残差签名: s = CS(r)
    5. 上传 {u_hat, s}
    6. 接收聚合更新 u_bar, 执行 w <- w - eta * Q * u_bar
"""
import numpy as np


class RANRClient:
    """RANR 客户端"""

    def __init__(self, client_id: int, model_params: np.ndarray,
                 projection, compressor, countsketch,
                 learning_rate: float = 0.01):
        self.client_id = client_id
        self.w = model_params.copy()
        self.projection = projection
        self.compressor = compressor
        self.countsketch = countsketch
        self.lr = learning_rate
        # 每个客户端拥有独立随机状态, 保证可复现
        self.rng = np.random.RandomState(client_id * 1000 + 42)

    def compute_local_gradient(self, dataset) -> np.ndarray:
        """
        计算本地梯度 g_i^{(t)}
        实际应用中用 PyTorch/TensorFlow 计算
        这里用随机向量模拟
        """
        d = len(self.w)
        return self.rng.randn(d) * 0.1

    def local_step(self, dataset) -> tuple:
        """
        执行一步本地计算与上传

        Returns:
            u_hat: 压缩后的低维坐标 (R^r)
            s:     残差的 CountSketch 签名 (R^C)
        """
        # 1. 计算本地梯度
        g = self.compute_local_gradient(dataset)

        # 2. 投影分解
        u = self.projection.project(g)           # u = Q^T g
        r = self.projection.compute_residual(g)  # r = (I-P) g

        # 3. 压缩低维坐标
        u_hat = self.compressor.compress(u)      # u_hat = C(u)

        # 4. 残差的 CountSketch
        s = self.countsketch.sketch(r)            # s = CS(r)

        return u_hat, s

    def update_model(self, u_bar: np.ndarray):
        """
        使用服务器返回的个性化聚合更新模型

            w_i^{(t+1)} = w_i^{(t)} - eta * Q * u_bar_i
        """
        delta = self.projection.recover(u_bar)   # delta = Q * u_bar
        self.w = self.w - self.lr * delta
