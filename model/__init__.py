AMD64)] on win32
Enter "help" below or click "Help" above for more information.
"""
RANR: Residual-Aware Network Routing for Communication-Efficient
      Personalized Federated Learning

模块结构:
    projection   - 共享正交投影 P_t = Q_t Q_t^T
    compression  - 无偏压缩算子 C
    countsketch  - CountSketch 残差签名
    routing      - 熵正则化 softmax 路由
    client       - RANR 客户端
    server       - RANR 服务器
    ranr         - 主算法入口
    utils        - 工具函数与定理验证
"""

from .projection import SharedProjection
from .compression import MagnitudeAwareSparsification, IdentityCompression
from .countsketch import CountSketch
from .routing import EntropyRegularizedRouting
from .client import RANRClient
from .server import RANRServer
from .ranr import RANR

__all__ = [
    "SharedProjection",
    "MagnitudeAwareSparsification",
    "IdentityCompression",
    "CountSketch",
    "EntropyRegularizedRouting",
    "RANRClient",
    "RANRServer",
    "RANR",
]
