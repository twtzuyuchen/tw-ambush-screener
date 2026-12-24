"""觸發式排程檢查：距上次成功全量更新 ≥45 天才跑全量掃描。

GitHub 公開 repo 60 天沒活動會停用排程；45 天門檻留 15 天緩衝給
失敗重跑。只看正式結果 docs/results.json（limit>0 測試模式輸出在
docs-test/，不列入判定）。檔案不存在、解析失敗、結果為空、或股票池
低於全市場護欄下限（非全量結果）一律判定要跑。純標準庫，不連網、
不耗 FinMind 額度。

手動 workflow_dispatch 永遠跑（由 GITHUB_EVENT_NAME 判定）。
輸出 should_run=true/false 到 GITHUB_OUTPUT，並印出理由與天數。
"""
import argparse
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

DEFAULT_PATH = "docs/results.json"
THRESHOLD_DAYS = 45
# 與 screener.main 產出護欄 min_universe 對齊：低於此視為非全量結果。
MIN_UNIVERSE = 1000


def _parse_generated_at(value):
    if not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    return None


def decide(path=DEFAULT_PATH, today=None, threshold_days=THRESHOLD_DAYS,
           min_universe=MIN_UNIVERSE):
    """回傳 (should_run, reason, age_days_or_None)。"""
    today = today or datetime.now(ZoneInfo("Asia/Taipei")).date()
    p = Path(path)
    if not p.is_file():
        return True, f"正式結果檔 {path} 不存在，需要全量更新", None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return True, f"正式結果檔解析失敗（{e}），需要全量更新", None
    if not isinstance(data, dict) or not data.get("items"):
        return True, "正式結果為空（無上榜 items），需要全量更新", None
    universe = data.get("universe")
    if not isinstance(universe, (int, float)) or universe < min_universe:
        return True, (f"正式結果股票池僅 {universe} 檔（低於全市場下限 "
                      f"{min_universe}），非全量更新結果，需要全量更新"), None
    generated = _parse_generated_at(data.get("generated_at"))
    if generated is None:
        return True, (f"正式結果 generated_at 無法解析"
                      f"（{data.get('generated_at')!r}），需要全量更新"), None
    age = (today - generated).days
    if age < 0:
        return True, f"正式結果日期 {generated} 在未來，視為異常，需要全量更新", age
    if age >= threshold_days:
        return True, (f"距上次全量更新 {generated} 已 {age} 天"
                      f"（≥{threshold_days} 天門檻），執行全量掃描"), age
    return False, (f"距上次全量更新 {generated} 僅 {age} 天"
                   f"（未滿 {threshold_days} 天），本次跳過，不耗 FinMind 額度"), age


def main(argv=None):
    ap = argparse.ArgumentParser(description="觸發式排程檢查")
    ap.add_argument("--path", default=DEFAULT_PATH)
    ap.add_argument("--threshold-days", type=int, default=THRESHOLD_DAYS)
    args = ap.parse_args(argv)

    if os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch":
        should_run, reason = True, "手動觸發（workflow_dispatch），永遠執行"
    else:
        should_run, reason, _age = decide(args.path,
                                          threshold_days=args.threshold_days)
    print(f"should_run={str(should_run).lower()}：{reason}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"should_run={str(should_run).lower()}\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"觸發檢查：{'執行全量掃描' if should_run else '跳過'}——{reason}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
