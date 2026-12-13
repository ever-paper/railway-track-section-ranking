"""论文图表的逐区段、逐子样本和逐权重计算数据。"""

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import config as c
from src.analysis import metrics
from src.experiments import estimator, matrices, order

FEATURE_NAMES = [
    "route_types", "layers", "layer_entropy", "roles", "predecessors",
    "successors", "branch_entropy", "merge_entropy", "NS", "BC", "HC", "PR", "KC"
]
COMPONENTS = ("route", "layer", "efficiency")


def inventory_tables(stations, rows):
    for yard, data in stations.items():
        rows["Table2_sizes"].append({
            "station": yard,
            "nodes": len(data["ids"]),
            "layers": data["layers"],
            "records": data["records"],
            "types": data["types"],
            "edges": data["graph"].number_of_edges(),
        })
        for index, section in enumerate(data["ids"]):
            key = {"station": yard, "nodeID": section}
            values = dict(zip(FEATURE_NAMES, data["x"][index]))
            rows["Table1_section_features"].append({**key, **values})
            losses = data["y"][index]
            rows["Fig2_losses"].append({
                **key, "loss_route": losses[0], "loss_layer": losses[1],
                "loss_efficiency": losses[2], "label_equal": losses.mean(),
            })


def smoothing_matrix(data):
    adjacency = nx.to_numpy_array(data["graph"], nodelist=data["ids"], weight="weight")
    adjacency = (adjacency + adjacency.T) / 2 + np.eye(len(adjacency))
    scale = 1 / np.sqrt(adjacency.sum(axis=1))
    return scale[:, None] * adjacency * scale[None, :]


def graph_ridge(stations, source, target, train, labels, test):
    # 先用源站拟合标准化参数，再在各站独立传播一次。
    scaler = StandardScaler().fit(train)
    blocks = []
    for yard in source:
        standardized = scaler.transform(stations[yard]["x"])
        blocks.append(smoothing_matrix(stations[yard]) @ standardized)
    target_features = smoothing_matrix(stations[target]) @ scaler.transform(test)
    model = Ridge(alpha=c.ALPHA)
    model.fit(np.vstack(blocks), labels)
    return model.predict(target_features)


def errors(truth, predicted):
    result = metrics(truth, predicted)
    result["MAE"] = np.mean(np.abs(truth - predicted))
    return result


def label_subsets(stations, source, target, train, labels, test, rows, direction):
    rng = np.random.default_rng(c.SEED + ord(target))
    sizes = [len(stations[yard]["ids"]) for yard in source]
    offsets = np.cumsum([0] + sizes)
    truth = stations[target]["y"].mean(axis=1)
    for fraction in c.FRACTIONS:
        repeats = 1 if fraction == 1 else c.REPEATS
        for repeat in range(repeats):
            blocks = []
            for start, stop in zip(offsets, offsets[1:]):
                count = max(2, int(np.ceil((stop - start) * fraction)))
                sample = rng.choice(np.arange(start, stop), count, replace=False)
                blocks.append(sample)
            indices = np.sort(np.concatenate(blocks))
            for model in ("RR", "RF"):
                pipeline = estimator(model, c.ALPHA)
                pipeline.fit(train[indices], labels[indices])
                predictions = pipeline.predict(test)
                scores = errors(truth, predictions.mean(axis=1))
                rows["Fig4_label_subsets"].append({
                    "direction": direction, "model": model, "fraction": fraction,
                    "repeat": repeat, "n_labels": len(indices), **scores,
                })


def weight_grid():
    denominator = c.GRID_DENOM
    for i in range(denominator + 1):
        for j in range(denominator + 1 - i):
            yield i / denominator, j / denominator, (denominator - i - j) / denominator
    yield 1 / 3, 1 / 3, 1 / 3


def calculate_results(stations, predictions):
    rows = defaultdict(list)
    inventory_tables(stations, rows)
    for source, target in c.PRIMARY_CASES:
        direction = "+".join(source) + "->" + target
        train, labels, test = matrices(stations, source, target, "RR")
        data = stations[target]
        truth = data["y"]
        composite = truth.mean(axis=1)
        full = predictions[direction, "RR"]
        forest = predictions[direction, "RF"]
        single = predictions[direction, "RR-f"]
        smoothed = graph_ridge(stations, source, target, train, labels, test)
        rankings = {"RR": full.mean(1), "RF": forest.mean(1), "SGC-RR": smoothed.mean(1)}
        for index in range(8, 13):
            rankings[FEATURE_NAMES[index]] = test[:, index]
        rankings["RP"] = data["fraction"].ravel()
        for model, values in rankings.items():
            result = metrics(composite, values)
            rows["Fig3_rankings"].append({
                "direction": direction, "model": model, "rho": result["rho"],
                "NDCG15": result["NDCG15"], "K": int(np.ceil(len(values) * c.TOP_FRACTION)),
            })
        for index, component in enumerate(COMPONENTS):
            scores = errors(truth[:, index], full[:, index])
            rows["Table3_RR_components"].append({
                "direction": direction, "component": component,
                "MAE": scores["MAE"], "RMSE": scores["RMSE"], "rho": scores["rho"],
            })
        for name, columns in [
            ("All features", slice(None)), ("P only", slice(0, 4)),
            ("T only", slice(4, None)), ("No route count", slice(1, None)),
        ]:
            if name == "All features":
                predicted = full
            else:
                pipeline = estimator("RR", c.ALPHA)
                pipeline.fit(train[:, columns], labels)
                predicted = pipeline.predict(test[:, columns])
            scores = errors(composite, predicted.mean(1))
            rows["Table5_ablation"].append({"direction": direction, "features": name, **scores})
        for model, values in [("RR", full), ("RR-f", single)]:
            scores = metrics(truth[:, 2], values[:, 2])
            rows["Table6_efficiency"].append({"direction": direction, "model": model, **scores})
        label_subsets(stations, source, target, train, labels, test, rows, direction)
        for model, values in [("RR", full), ("RF", forest)]:
            for weights in weight_grid():
                scores = metrics(truth @ weights, values @ weights)
                rows["Fig5_weights"].append({
                    "direction": direction, "model": model, "lambda_F": weights[0],
                    "lambda_C": weights[1], "lambda_E": weights[2], **scores,
                })
        # 保留全部区段，图6按每个方向的前六行取实际损失贡献。
        for rank, index in enumerate(order(full.mean(1)), 1):
            row = {"direction": direction, "rank": rank, "nodeID": data["ids"][index],
                   "pred": full[index].mean(), "true": composite[index]}
            for j, name in enumerate(COMPONENTS):
                row["pred_" + name] = full[index, j]
                row["true_" + name] = truth[index, j]
                row["contribution_" + name] = truth[index, j] / 3
            rows["Fig6_section_ranking"].append(row)
    return {name: pd.DataFrame(records) for name, records in rows.items()}
