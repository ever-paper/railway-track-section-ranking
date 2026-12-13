"""论文第2.3节的13项正常状态特征；不计算任何融合得分。"""

import math
from collections import Counter

import networkx as nx
import pandas as pd

EPS = 1e-12


def minmax(s):
    """安全归一化；全同值保留为零，避免虚构差异。"""
    s = s.astype(float)
    span = s.max() - s.min()
    return pd.Series(0.0, index=s.index) if span < EPS else (s - s.min()) / span


def _shannon_entropy(counter):
    """计算计数分布的香农熵；空分布和单一取值均返回零。"""
    total = sum(counter.values())
    return (
        -sum((value / total) * math.log(value / total) for value in counter.values())
        if total
        else 0.0
    )


def score_station(node_df, records):
    """在本站完整图计算特征，五项中心性站内归一化；回归缩放另在源站拟合。"""
    ids = list(node_df.nodeID)
    route_sets = {i: set() for i in ids}
    layers = {i: Counter() for i in ids}
    roles = {i: Counter() for i in ids}
    graph = nx.DiGraph()
    graph.add_nodes_from(ids)
    for r in records:
        for i in set(r.nodes):
            route_sets[i].add((r.layer, r.nodes))
            layers[i][r.layer] += 1
        roles[r.nodes[0]]["起点"] += 1
        roles[r.nodes[-1]]["终点"] += 1
        for i in r.nodes[1:-1]:
            roles[i]["内部区段"] += 1
        for a, b in zip(r.nodes[:-1], r.nodes[1:]):
            graph.add_edge(
                a, b, weight=graph.get_edge_data(a, b, {}).get("weight", 0) + 1
            )
    route_n = pd.Series({i: len(route_sets[i]) for i in ids})
    layer_n = pd.Series({i: len(layers[i]) for i in ids})
    layer_entropy = pd.Series({i: _shannon_entropy(layers[i]) for i in ids})
    role_n = pd.Series({i: len(roles[i]) for i in ids})
    degree = pd.Series(dict(graph.degree(weight="weight"))).reindex(ids, fill_value=0.0)
    between = pd.Series(
        nx.betweenness_centrality(graph, weight=None, normalized=True)
    ).reindex(ids, fill_value=0.0)
    # 固定遍历顺序并采用精确求和，避免集合哈希顺序影响RF对近零特征的分裂。
    rev = graph.reverse(copy=False)
    harmonic = pd.Series(
        {
            v: math.fsum(
                1 / d
                for u, d in sorted(
                    nx.single_source_shortest_path_length(rev, v).items()
                )
                if d > 0
            )
            for v in ids
        }
    )
    pagerank = pd.Series(nx.pagerank(graph, weight="weight")).reindex(
        ids, fill_value=0.0
    )
    undirected = graph.to_undirected()
    undirected.remove_edges_from(nx.selfloop_edges(undirected))
    core = pd.Series(nx.core_number(undirected)).reindex(ids, fill_value=0.0)
    predecessor_n = pd.Series({i: graph.in_degree(i) for i in ids})
    successor_n = pd.Series({i: graph.out_degree(i) for i in ids})
    branch_entropy = pd.Series(
        {
            i: _shannon_entropy(
                Counter(
                    {v: data["weight"] for _, v, data in graph.out_edges(i, data=True)}
                )
            )
            for i in ids
        }
    )
    merge_entropy = pd.Series(
        {
            i: _shannon_entropy(
                Counter(
                    {u: data["weight"] for u, _, data in graph.in_edges(i, data=True)}
                )
            )
            for i in ids
        }
    )
    out = pd.DataFrame(
        {
            "进路类型数": route_n,
            "涉及作业层数": layer_n,
            "层分布熵": layer_entropy,
            "位置角色数": role_n,
            "前驱区段数": predecessor_n,
            "后继区段数": successor_n,
            "分岔熵": branch_entropy,
            "汇合熵": merge_entropy,
            "DC": minmax(degree),
            "BC": minmax(between),
            "HC": minmax(harmonic),
            "PR": minmax(pagerank),
            "KC": minmax(core),
        }
    )
    out.index.name = "nodeID"
    return out.reset_index()
