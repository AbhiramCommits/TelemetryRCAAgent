import json

from telemetry_rca.eval.rcaeval import load_case
from telemetry_rca.eval.scoring import score
from telemetry_rca.store.base import Window
from telemetry_rca.store.sqlite_store import SQLiteStore


def test_score_counts_unanswered_cases_as_wrong():
    rows = [
        {"root": "a", "type": "cpu", "fault": True, "ranking": ["a", "b"]},
        {"root": "a", "type": "cpu", "fault": True, "ranking": ["b", "a"]},
        {"root": "a", "type": "mem", "fault": None, "ranking": []},
        {"root": None, "type": None, "fault": False, "ranking": []},
    ]
    result = score(rows)
    assert result["top1"]["rate"] == 1 / 3 and result["top3"]["rate"] == 2 / 3
    assert result["top1_by_type"] == {"cpu": "1/2", "mem": "0/1"}
    assert result["unanswered"] == 1 and result["false_alarms_recognised"] == 1


def test_store_range_excludes_the_end_and_overwrites_by_key():
    store = SQLiteStore()
    store.write_windows([Window("a", t, {"x": 1.0}) for t in (0, 60, 120)])
    store.write_windows([Window("a", 60, {"x": 2.0})])
    assert [(w.ts, w.features["x"]) for w in store.read_windows("a", 0, 120)] == [(0, 1), (60, 2)]


def test_recorded_case_is_cut_into_windows_around_the_injection(tmp_path):
    lines = ["time,orders_cpu,orders-db_latency-90,unknown_cpu"]
    lines += [f"{t},{1 if t < 1007 else 9},5,3" for t in range(977, 1037)]
    (tmp_path / "simple_metrics.csv").write_text("\n".join(lines))
    (tmp_path / "logts.csv").write_text("time,orders_4\n990,0\n1020,3\n")
    (tmp_path / "inject_time.txt").write_text("1007")
    template = {"4": {"template": "orders Failed <:NUM:>", "container": ["orders"]}}
    (tmp_path / "cluster_info.json").write_text(json.dumps(template))
    store, _, inject = load_case(tmp_path)
    cpu = {w.ts: w.features["cpu"] for w in store.read_windows("orders", 0, 2000)}
    assert inject == 1007 and cpu[992] == 1 and cpu[1007] == 9
    assert store.read_windows("orders-db", 0, 2000)[0].features == {"latency-90": 5}
    assert store.read_windows("unknown", 0, 2000) == []
    assert [(e.message, e.count) for e in store.read_logs("orders", 0, 2000)] == [
        ("Failed <:NUM:>", 3)
    ]
