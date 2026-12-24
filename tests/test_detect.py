import numpy as np
import pytest

from telemetry_rca.detect.baseline import SeasonalBaseline
from telemetry_rca.detect.detector import Detector, Incident, find_incidents, score_incidents
from telemetry_rca.detect.model import Forecaster, residuals

NAMES = ["a", "b"]


def test_single_windows_are_not_incidents_and_close_alerts_are_joined():
    ts = np.arange(40) * 60
    over = np.zeros((40, 2), bool)
    over[3, 0] = True  # one window alone
    over[10:13, 0] = True
    over[15:17, 1] = True  # within ten minutes: the same incident
    over[35:37, 1] = True
    found = find_incidents(over, ts, NAMES)
    assert [(i.start, i.detected, i.entities) for i in found] == [
        (600, 720, ["a", "b"]),
        (2100, 2220, ["b"]),
    ]


def test_scores_count_missed_faults_and_false_incidents():
    faults = [
        {"id": "x", "type": "cpu", "start": 100, "end": 900},
        {"id": "y", "type": "mem", "start": 5000, "end": 6000},
    ]
    incidents = [Incident(120, 240, 300, ["a"]), Incident(3000, 3120, 3200, ["a"])]
    result = score_incidents(incidents, faults)
    assert (result["precision"], result["recall"]) == (0.5, 0.5)
    assert result["median_delay_s"] == 140
    assert result["matches"] == {"x": 0} and result["unmatched"] == [1]


def test_a_second_alert_for_a_fault_is_not_a_false_incident():
    fault = {"id": "x", "type": "cpu", "start": 100, "end": 2000}
    incidents = [Incident(120, 240, 300, ["a"]), Incident(1200, 1320, 1400, ["a"])]
    result = score_incidents(incidents, [fault])
    assert result["matches"] == {"x": 0} and result["unmatched"] == []


def test_baseline_knows_the_time_of_day():
    ts = np.arange(4 * 1440) * 60
    values = (np.sin(ts / 86_400 * 2 * np.pi) * 10 + 50)[:, None, None]
    values = values + np.random.default_rng(0).normal(0, 0.5, values.shape)
    baseline = SeasonalBaseline().fit(ts, values)
    assert np.abs(baseline.z(ts, values)).max() < 8
    assert baseline.z(ts[:1], np.full((1, 1, 1), 70.0))[0, 0, 0] > 10


def test_forecast_uses_only_the_past():
    z = np.random.default_rng(0).normal(size=(100, 2, 5))
    changed = z.copy()
    changed[60:] += 3
    model = Forecaster(5).eval()
    before, after = residuals(model, z), residuals(model, changed)
    assert np.allclose(before[:60], after[:60], atol=1e-5)


def test_detector_is_quiet_on_clean_days_and_sees_a_jump():
    rng = np.random.default_rng(0)
    ts = np.arange(4 * 1440) * 60
    values = 50 + rng.normal(0, 1, (len(ts), 2, 5))
    values[-60:-30, 1, 0] += 20
    clean = 3 * 1440
    detector = Detector().fit(ts[:clean], values[:clean], 2 * 1440)
    for mode in ("baseline", "forecast", "combined"):
        found = find_incidents(detector.over(ts, values, mode), ts, NAMES)
        assert any(i.entities == ["b"] and i.start == ts[-60] for i in found), mode
    assert detector.thresholds["baseline"] == pytest.approx(4, abs=2)
