"""跨站预测和源站交叉验证。统一按区段字符串编号稳定排序，每个口径单独生成标签与特征。"""

import logging
from collections import Counter, defaultdict
from itertools import combinations

import config as c
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis import FEATURES, graph, labels, metrics
from src.features import score_station
from src.input_io import read_station


def prepare(node, records):
    """同步计算标签、解析成员计数与原始特征；以两条计算路径交叉核验。"""
    node = node.sort_values("nodeID")
    ids = node.nodeID.tolist()
    x = (
        score_station(node, records)
        .set_index("nodeID")
        .loc[ids, FEATURES]
        .to_numpy(float)
    )
    y = labels(ids, records)
    layers = Counter(r.layer for r in records)
    members = defaultdict(Counter)
    for r in records:
        for v in set(r.nodes):
            members[v][r.layer] += 1
    fraction = np.array([sum(members[v].values()) / len(records) for v in ids])
    coverage = [
        sum(members[v][l] == n for l, n in layers.items()) / len(layers) for v in ids
    ]
    np.testing.assert_allclose(
        y[:, :2], np.column_stack((fraction, coverage)), atol=1e-12
    )
    types = len({(r.layer, r.nodes) for r in records})
    norm = x.copy()
    norm[:, [0, 1, 4, 5]] /= np.array([types, len(layers), len(ids) - 1, len(ids) - 1])
    return dict(
        ids=ids,
        x=x,
        norm=norm,
        fraction=fraction[:, None],
        y=y,
        types=types,
        records=len(records),
        layers=len(layers),
        graph=graph(ids, records),
    )


def matrices(stations, source, target, model):
    """仅从完整清单构造模型输入；单特征使用独立成员索引的计数。"""
    key = {"RR-f": "fraction", "RR-normalized": "norm"}.get(model, "x")
    return (
        np.vstack([stations[s][key] for s in source]),
        np.vstack([stations[s]["y"] for s in source]),
        stations[target][key],
    )


def estimator(model, alpha=1, seed=None):
    learner = (
        RandomForestRegressor(
            n_estimators=c.TREES,
            min_samples_leaf=c.LEAF,
            max_features="sqrt",
            random_state=seed if seed is not None else c.SEED,
            n_jobs=c.RF_JOBS,
        )
        if model == "RF"
        else Ridge(alpha=alpha)
    )
    return make_pipeline(StandardScaler(), learner)


def order(values):
    return np.argsort(-np.round(values, c.RANK_DECIMALS), kind="stable")



def load_stations(directory):
    stations = {}
    for station, filename in c.STATION_FILES.items():
        path = directory / filename
        nodes, _, records, _ = read_station(path, station, c, logging.getLogger())
        stations[station] = prepare(nodes, records)
    return stations


def evaluate_transfers(stations, cases):
    results = []
    forests = []
    predictions_by_case = {}
    weights = np.full(3, 1 / 3)
    for source, target in cases:
        direction = "+".join(source) + "->" + target
        target_labels = stations[target]["y"]
        for model in ("RR", "RR-f", "RR-normalized"):
            features, labels_train, test = matrices(stations, source, target, model)
            pipeline = estimator(model, c.ALPHA)
            pipeline.fit(features, labels_train)
            predictions = pipeline.predict(test)
            if (source, target) in c.PRIMARY_CASES:
                predictions_by_case[direction, model] = predictions
            scores = metrics(target_labels @ weights, predictions @ weights)
            results.append({"direction": direction, "model": model, **scores})

        if (source, target) in c.PRIMARY_CASES:
            features, labels_train, test = matrices(stations, source, target, "RR")
            for seed in c.FOREST_SEEDS:
                pipeline = estimator("RF", seed=seed)
                pipeline.fit(features, labels_train)
                predictions = pipeline.predict(test)
                if seed == c.SEED:
                    predictions_by_case[direction, "RF"] = predictions
                scores = metrics(target_labels.mean(1), predictions.mean(1))
                forests.append({"assignment": direction, "seed": seed, **scores})
    return pd.DataFrame(results), pd.DataFrame(forests), predictions_by_case


def evaluate_sources(main, cases):
    results = []
    # 将折外预测拼成每个源站设定的一组结果，避免以单一折的小样本相关系数作均值。
    for source in sorted({s for s, _ in cases}):
        other = next(s for s in "ABC" if s not in source)
        features, labels_array, _ = matrices(main, source, other, "RR")
        folds = list(
            KFold(n_splits=c.CV_FOLDS, shuffle=True, random_state=c.SEED).split(
                features
            )
        )
        for model, parameter in [("RR", a) for a in c.RIDGE_GRID] + [
            ("RF", s) for s in c.FOREST_SEEDS
        ]:
            out_of_fold = np.empty_like(labels_array)
            for train, test in folds:
                pipeline = estimator(
                    model,
                    alpha=parameter if model == "RR" else c.ALPHA,
                    seed=parameter if model == "RF" else c.SEED,
                )
                pipeline.fit(features[train], labels_array[train])
                out_of_fold[test] = pipeline.predict(features[test])
            for score, t, p in [
                ("equal", labels_array.mean(1), out_of_fold.mean(1)),
                ("E", labels_array[:, 2], out_of_fold[:, 2]),
            ]:
                results.append(
                    dict(
                        source="+".join(source),
                        model=model,
                        parameter=parameter,
                        score=score,
                        **metrics(t, p),
                    )
                )
        logging.info("源站参数敏感性完成 %s", source)


    return pd.DataFrame(results)


def run(directory):
    stations = load_stations(directory)
    cases = []
    for target in "ABC":
        available = [station for station in "ABC" if station != target]
        for size in (1, 2):
            for source in combinations(available, size):
                cases.append((source, target))
    transfers, forests, predictions = evaluate_transfers(stations, cases)
    validation = evaluate_sources(stations, cases)
    return transfers, validation, forests, stations, predictions
