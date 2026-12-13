"""从三个工作簿生成论文图表的计算数据。"""

import argparse
import logging
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import config
from src.experiments import run
from src.tables import export_tables
from src.paper_results import calculate_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="自定义工作簿目录")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    directory = args.data or config.DATA_DIR
    transfers, validation, forests, stations, predictions = run(directory)
    results = calculate_results(stations, predictions)

    # 计算结果全部写完后才发布这一批次。
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    batch = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = config.OUTPUT_DIR / batch
    with TemporaryDirectory(dir=config.OUTPUT_DIR) as tmp:
        stage = Path(tmp) / "tables"
        stage.mkdir()
        export_tables(stage, transfers, validation, forests)
        for name, frame in results.items():
            frame.to_csv(stage / f"{name}.csv", index=False, encoding="utf-8-sig")
        stage.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
