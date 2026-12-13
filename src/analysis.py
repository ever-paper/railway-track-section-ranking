"""有向网络、区段失效后果与预测评价。"""

import config as c
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

FEATURES = [
    "进路类型数",
    "涉及作业层数",
    "层分布熵",
    "位置角色数",
    "前驱区段数",
    "后继区段数",
    "分岔熵",
    "汇合熵",
    "DC",
    "BC",
    "HC",
    "PR",
    "KC",
]


def graph(ids, rs):
    """进路相邻对构图；不拼接出新增进路，不从失效进路中保留零碎边。"""
    g = nx.DiGraph()
    g.add_nodes_from(ids)
    for r in rs:
        for a, b in zip(r.nodes, r.nodes[1:]):
            g.add_edge(a, b, weight=g.get_edge_data(a, b, {}).get("weight", 0) + 1)
    return g


def efficiency(g):
    """固定原始N个节点为分母；失效和不可达节点对贡献为0。"""
    n = len(g)
    return sum(
        1 / d
        for a, ds in nx.all_pairs_shortest_path_length(g)
        for b, d in ds.items()
        if d > 0
    ) / (n * (n - 1))


def labels(ids, rs):
    """逐一撤除含失效区段的整条进路，计算进路、作业层及效率三类损失。

    保留原始节点全集，不把残余进路的边拼接成新的联锁进路。
    每个区段独立从正常状态开始扰动，不实施累积攻击或故障传播。
    """
    e0 = efficiency(graph(ids, rs))
    layers = {r.layer for r in rs}
    rows = []
    assert e0 > 0
    for v in ids:
        remain = [r for r in rs if v not in r.nodes]
        a = 1 - len(remain) / len(rs)
        b = 1 - len({r.layer for r in remain}) / len(layers)
        e = 1 - efficiency(graph(ids, remain)) / e0
        assert -1e-12 <= e <= 1 + 1e-12
        rows.append([a, b, max(0.0, e)])
    return np.asarray(rows)


def metrics(y, p):
    """平均秩相关；NDCG对预测并列求均值。"""
    n = len(y)
    k = max(1, int(np.ceil(c.TOP_FRACTION * n)))
    # 统一12位小数的排序精度，避免对称节点仅因浮点求和顺序被拆成不同秩。
    yr = np.round(y, c.RANK_DECIMALS)
    pr = np.round(p, c.RANK_DECIMALS)
    rho = (
        float(spearmanr(yr, pr).statistic)
        if np.ptp(yr) > 0 and np.ptp(pr) > 0
        else np.nan
    )
    return {
        "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
        "rho": rho,
        "NDCG15": float(ndcg_score(yr[None, :], pr[None, :], k=k))
        if yr.sum() > 0
        else np.nan,
    }
