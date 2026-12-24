"""觸發式排程檢查離線測試（不連網）。"""
import json
from datetime import date, timedelta

from screener.check_trigger import decide

TODAY = date(2026, 12, 24)


def write_result(tmp_path, generated_at, universe=1800, items=None):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({
        "generated_at": generated_at,
        "universe": universe,
        "items": [{"code": "2330"}] if items is None else items,
    }), encoding="utf-8")
    return str(p)


def test_recent_full_result_skips(tmp_path):
    path = write_result(tmp_path, "2026-12-20 10:00")
    should_run, reason, age = decide(path, today=TODAY)
    assert should_run is False
    assert age == 4
    assert "跳過" in reason


def test_44_days_skips_45_days_runs(tmp_path):
    d44 = (TODAY - timedelta(days=44)).strftime("%Y-%m-%d %H:%M")
    should_run, _, age = decide(write_result(tmp_path, d44), today=TODAY)
    assert (should_run, age) == (False, 44)

    d45 = (TODAY - timedelta(days=45)).strftime("%Y-%m-%d %H:%M")
    should_run, _, age = decide(write_result(tmp_path, d45), today=TODAY)
    assert (should_run, age) == (True, 45)


def test_empty_items_runs(tmp_path):
    path = write_result(tmp_path, "2026-12-24 10:00", items=[])
    should_run, reason, _ = decide(path, today=TODAY)
    assert should_run is True
    assert "為空" in reason


def test_corrupt_file_runs(tmp_path):
    p = tmp_path / "results.json"
    p.write_text("{這不是 JSON", encoding="utf-8")
    should_run, reason, _ = decide(str(p), today=TODAY)
    assert should_run is True
    assert "解析失敗" in reason


def test_missing_file_runs(tmp_path):
    should_run, _, _ = decide(str(tmp_path / "nope.json"), today=TODAY)
    assert should_run is True


def test_non_full_universe_runs(tmp_path):
    # P0 前手動 limit 測試留下的正式結果（股票池 200）不算全量更新。
    path = write_result(tmp_path, "2026-12-24 00:13", universe=200)
    should_run, reason, _ = decide(path, today=TODAY)
    assert should_run is True
    assert "非全量" in reason


def test_unparseable_generated_at_runs(tmp_path):
    path = write_result(tmp_path, "昨天")
    should_run, _, _ = decide(path, today=TODAY)
    assert should_run is True
