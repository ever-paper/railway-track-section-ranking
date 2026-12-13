"""合成案例输入、输出与实验设置。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Input"
OUTPUT_DIR = ROOT / "Output"
# 三站文件映射；键A/B/C用于论文匿名案例，值是实际文件名。
STATION_FILES = {"A": "A.xlsx", "B": "B.xlsx", "C": "C.xlsx"}
# 节点总表工作表名，第一行为列名。
NODE_SHEET = "Node"
# 作业层总表工作表名，第一行为列名。
LAYER_SHEET = "Layer"
NODE_COLUMNS = ["nodeID", "nodeLabel", "nodeName", "x", "y", "node_type", "area"]
LAYER_COLUMNS = ["layerID", "layerLabel", "layerInfo"]
ALLOWED_AREAS = {
    "down_throat",
    "up_throat",
    "left_throat",
    "right_throat",
    "arrival_departure_track",
    "safety_siding",
    "shunting_area",
    "unknown",
}
# 按既定数据协议跳过不足两个区段的行，并计入质量日志。
SKIP_ROUTE_SHORTER_THAN = 2
# 保持当前论文口径：跳过同一进路重复区段的行。
SKIP_ROUTE_WITH_REPEATED_NODE = True
# 所有模型与重复抽样的基础随机种子。
SEED = 20260914
# 岭回归L2正则化系数，不使用目标标签调参。
ALPHA = 1.0
# 随机森林树数。
TREES = 300
# 随机森林叶节点最小样本数。
LEAF = 2
# 前列集合比例，区段数量向上取整。
TOP_FRACTION = 0.15
# 排序判并列的小数精度，与最终图表显示精度不同。
RANK_DECIMALS = 12
# 随机森林并行数；1保持单进程，-1使用全部可用CPU核心。
RF_JOBS = 1

RIDGE_GRID = [0.01, 0.1, 1, 10, 100]
FOREST_SEEDS = list(range(SEED, SEED + 10))
CV_FOLDS = 5
PRIMARY_CASES = [(("A",), "B"), (("B",), "A"), (("A", "B"), "C")]

# 图4按源站分别抽样，图5采用步长为 1/20 的权重网格。
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
REPEATS = 20
GRID_DENOM = 20
