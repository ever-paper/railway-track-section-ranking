# -*- coding: utf-8 -*-
"""工作簿读取与输入一致性检查。"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class InputDataError(ValueError):
    """基础工作簿不符合约定接口时抛出，防止用猜测数据继续计算。"""


@dataclass(frozen=True)
class RouteRecord:
    """一条原始进路记录；重复序列保留不同record_id。"""

    station: str
    layer: str
    record_id: str
    nodes: tuple[str, ...]


def _text(value: object) -> str:
    """统一Excel中数值和文本型节点编号，避免1与1.0形成不同节点。"""
    if pd.isna(value):
        return ""
    s = str(value).strip()
    return s[:-2] if s.endswith(".0") and s[:-2].isdigit() else s


def _read_route_sheet(
    path: Path, station: str, layer: str, known: set[str], cfg, logger
):
    """读取无标题进路表；只剔除配置明确规定的无效行。"""
    raw = pd.read_excel(path, sheet_name=layer, header=None, dtype=object)
    records = []
    stats = {"空或过短行": 0, "含重复区段行": 0, "未知区段行": 0, "有效记录": 0}
    for row_no, row in enumerate(raw.itertuples(index=False, name=None), start=1):
        nodes = tuple(x for x in (_text(v) for v in row) if x)
        unknown = sorted(set(nodes) - known)
        if unknown:
            raise InputDataError(
                f"{path.name} 工作表{layer}第{row_no}行含未知区段：{unknown}"
            )
        if not nodes or len(nodes) < cfg.SKIP_ROUTE_SHORTER_THAN:
            stats["空或过短行"] += 1
            continue
        if cfg.SKIP_ROUTE_WITH_REPEATED_NODE and len(set(nodes)) != len(nodes):
            stats["含重复区段行"] += 1
            continue
        records.append(
            RouteRecord(station, layer, f"{station}:{layer}:{row_no}", nodes)
        )
        stats["有效记录"] += 1
    logger.info(
        "%s/%s：有效记录%s，过短%s，重复区段%s。",
        station,
        layer,
        stats["有效记录"],
        stats["空或过短行"],
        stats["含重复区段行"],
    )
    return records, stats


def read_station(path: Path, station: str, cfg, logger):
    """读取一个站场并严格检查Node、Layer及各层表。"""
    if not path.is_file():
        raise InputDataError(f"未找到输入工作簿：{path}")
    # 立即关闭用于查询工作表名的句柄，避免Windows文件占用。
    with pd.ExcelFile(path) as xls:
        sheet_names = list(xls.sheet_names)
    for required in (cfg.NODE_SHEET, cfg.LAYER_SHEET):
        if required not in sheet_names:
            raise InputDataError(f"{path.name}缺少工作表{required}")
    node = pd.read_excel(path, sheet_name=cfg.NODE_SHEET, dtype=object)
    missing = set(cfg.NODE_COLUMNS) - set(node.columns)
    if missing:
        raise InputDataError(f"{path.name} Node表缺列：{sorted(missing)}")
    node = node.copy()
    node["nodeID"] = node["nodeID"].map(_text)
    if not node["nodeID"].is_unique or not all(node["nodeID"]):
        raise InputDataError(f"{path.name} Node表nodeID为空或重复")
    if set(node["node_type"].map(_text)) != {"track_section"}:
        raise InputDataError(f"{path.name} Node表node_type必须全部为track_section")
    bad = set(node["area"].map(_text)) - cfg.ALLOWED_AREAS
    if bad:
        raise InputDataError(f"{path.name} Node表area存在未定义取值：{sorted(bad)}")
    layer = pd.read_excel(path, sheet_name=cfg.LAYER_SHEET, dtype=object)
    missing = set(cfg.LAYER_COLUMNS) - set(layer.columns)
    if missing:
        raise InputDataError(f"{path.name} Layer表缺列：{sorted(missing)}")
    layer = layer.copy()
    layer["layerLabel"] = layer["layerLabel"].map(_text)
    if not layer["layerLabel"].is_unique or not all(layer["layerLabel"]):
        raise InputDataError(f"{path.name} Layer表layerLabel为空或重复")
    absent = set(layer["layerLabel"]) - set(sheet_names)
    if absent:
        raise InputDataError(f"{path.name}缺少进路序列表：{sorted(absent)}")
    recs = []
    quality = []
    for label in layer["layerLabel"]:
        rs, st = _read_route_sheet(
            path, station, label, set(node["nodeID"]), cfg, logger
        )
        recs.extend(rs)
        quality.append({"station": station, "layer": label, **st})
    if not recs:
        raise InputDataError(f"{path.name}没有有效进路记录")
    logger.info(
        "%s读取完成：区段%s，作业层%s，原始有效进路%s。",
        station,
        len(node),
        len(layer),
        len(recs),
    )
    return node, layer, recs, quality
