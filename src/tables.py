"""根据同一批次的结果生成表4、表S1和表S2。"""

from pathlib import Path

import config as settings
import pandas as pd


def export_tables(directory: Path, selected, cv, target) -> None:
    """生成九配置模型比较、源站岭惩罚明细和随机森林种子统计。"""
    models = ["RR", "RR-f", "RR-normalized"]
    directions = [
        "A->B",
        "B->A",
        "A+B->C",
        "A->C",
        "B->C",
        "C->A",
        "C->B",
        "A+C->B",
        "B+C->A",
    ]
    indexed = selected.set_index(["direction", "model"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([directions, models])
    if not expected.difference(indexed.index).empty:
        raise ValueError("表4缺少源站—目标站配置或模型结果")

    comparison = pd.DataFrame(index=pd.Index(directions, name="direction"))
    for model in models:
        scores = indexed.xs(model, level="model")
        for metric in ["RMSE", "rho"]:
            comparison[f"{model}_{metric}"] = scores[metric]
        if model == "RR":
            comparison["RR_NDCG_at_K"] = scores["NDCG15"]

    ridge = cv.loc[
        cv["model"].eq("RR"), ["source", "score", "parameter", "RMSE", "rho"]
    ]
    ridge = ridge.rename(columns={"parameter": "alpha"}).sort_values(
        ["source", "score", "alpha"]
    )
    ridge["prespecified"] = ridge["alpha"].eq(settings.ALPHA)

    # 源站统计量来自折外预测；目标站统计量来自独立的目标站预测。
    source = cv.loc[cv["model"].eq("RF")].rename(
        columns={"source": "assignment", "parameter": "seed"}
    )
    forest = pd.concat(
        [source.assign(scope="source_cv"), target.assign(scope="target", score="equal")]
    )
    summary = (
        forest.groupby(["scope", "assignment", "score"], sort=True)
        .agg(
            seed_count=("seed", "size"),
            defined_rho=("rho", "count"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_sd=("RMSE", "std"),
            rho_mean=("rho", "mean"),
            rho_sd=("rho", "std"),
            rho_min=("rho", "min"),
            rho_max=("rho", "max"),
        )
        .reset_index()
    )

    for name, table in [
        ("Table4_model_comparison", comparison.reset_index()),
        ("TableS1_ridge_by_alpha", ridge),
        ("TableS2_forest_seed_summary", summary),
    ]:
        table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")
