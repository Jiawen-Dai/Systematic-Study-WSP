from __future__ import annotations

import json
import math
from pathlib import Path

from train import _format_best, _format_elapsed_time
from utils import RunLogger


def test_wonn_style_best_message_matches_reference() -> None:
    assert _format_elapsed_time(58_415.9) == "16:13:35"
    assert (
        _format_best(
            "train",
            math.log(26.470),
            5_151_991_680,
            max_tokens=25_000_000_000,
            elapsed_seconds=58_415.9,
        )
        == "Best train PPL=26.470 @ 5,151,991,680 tokens | "
        "progress=20.61% | elapsed=16:13:35"
    )


def test_run_logger_only_prints_console_selected_records(
    tmp_path: Path, capsys
) -> None:
    logger = RunLogger(tmp_path, enabled=True)
    logger.log("hidden train metric", event="train", loss=4.0)
    logger.log(
        "Best train PPL=26.470",
        console=True,
        event="train",
        loss=math.log(26.470),
    )
    logger.close()

    assert capsys.readouterr().out == "Best train PPL=26.470\n"
    records = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert [record["message"] for record in records] == [
        "hidden train metric",
        "Best train PPL=26.470",
    ]

