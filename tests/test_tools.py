import csv
import json
from pathlib import Path

import numpy as np
import pytest

from jitterservo import audit, demo_delays, joint, read_delays, summarize
from jitterservo.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_cli_demo(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--header", "--strict"]) == 0
    assert "0.8224" in capsys.readouterr().out
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["train"]["count"] == 280 and data["holdout"]["count"] == 120
    assert data["policies"]["stochastic"]["holdout"]["status"] == "stable"
    assert data["policies"]["baseline"]["holdout"]["status"] == "unstable"
    assert "__AUDIT_DATA__" not in (tmp_path / "report.html").read_text()
    assert "jitterservo_step" in (tmp_path / "jitterservo_gain.h").read_text()
    np.testing.assert_allclose(read_delays(tmp_path / "delays.csv"), demo_delays())
    with (tmp_path / "replay.csv").open(newline="") as f:
        replay = list(csv.DictReader(f))
    assert len(replay) == 242
    assert replay[0]["held0"] == "0.0" and replay[0]["next0"] == replay[1]["held0"]


def test_changing_holdout_cannot_change_fitted_gain():
    training = demo_delays()[:280]
    a = audit(joint(), training, [0.02, 0.03, 0.09])
    b = audit(joint(), training, [0.15, 0.2, 0.15])
    assert a.result["K"] == b.result["K"]
    assert a.result["policies"]["stochastic"]["holdout"]["status"] == "stable"
    assert b.result["policies"]["stochastic"]["holdout"]["status"] == "unstable"


def test_nonzero_held_starts_both_replay_and_forecast(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("delay_ms\n50\n50\n50\n")
    args = ["analyze", str(source), "--out", str(tmp_path), "--x0", "1", "0", "--held", "2"]
    assert main(args) == 0
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["held0"] == [2.0]
    expected = (1 + 0.05**2) ** 2 + 0.001 * 0.1**2
    for entry in data["policies"].values():
        assert entry["stress"][0]["relative_energy"][1] == pytest.approx(expected)
    with (tmp_path / "replay.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(row["held0"]) for row in rows[::2]] == [2, 2]
    assert [float(row["x0"]) for row in rows[1::2]] == pytest.approx([1.0025, 1.0025])
    assert main(args + ["3"]) == 2


def test_cli_rejects_shifted_validation_law_in_strict_mode(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("delay_ms\n10\n10\n10\n")
    test.write_text("delay_ms\n200\n200\n")
    assert (
        main(["analyze", str(train), "--holdout", str(test), "--strict", "--out", str(tmp_path)])
        == 3
    )
    assert (tmp_path / "report.html").exists()


@pytest.mark.parametrize("existing", [False, True])
def test_strict_failure_skips_header_export(tmp_path, capsys, existing):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("delay_ms\n10\n10\n10\n")
    test.write_text("delay_ms\n200\n200\n")
    header = tmp_path / "jitterservo_gain.h"
    if existing:
        header.write_text("old result")
    args = ["analyze", str(train), "--holdout", str(test), "--out", str(tmp_path)]
    assert main([*args, "--strict", "--header"]) == 3
    assert (tmp_path / "audit.json").is_file()
    warning = capsys.readouterr().err
    assert "No header exported" in warning
    if existing:
        assert "stale" in warning
        assert header.read_text() == "old result"
    else:
        assert not header.exists()


def test_component_delays_and_custom_plant(tmp_path):
    path = tmp_path / "source.csv"
    path.write_text("net,compute,extra\n2,1,skip\n3,2,skip\n0,9,skip\n0,1,skip\n")
    np.testing.assert_allclose(read_delays(path, ["net", "compute"]), [0.003, 0.005, 0.009, 0.001])
    plant = tmp_path / "plant.json"
    plant.write_text(json.dumps({"A": [[-1]], "B": [[2]], "Q": [[1]], "R": [[1]]}))
    baseline = tmp_path / "baseline.json"
    baseline.write_text('{"K":[[0.5,0.2]]}')
    args = [
        "analyze",
        str(path),
        "--plant",
        str(plant),
        "--column",
        "net",
        "--column",
        "compute",
        "--baseline",
        str(baseline),
        "--period-ms",
        "10",
        "--out",
        str(tmp_path),
    ]
    assert main(args) == 0
    data = json.loads((tmp_path / "audit.json").read_text())
    assert data["period_ms"] == 10 and data["policies"]["baseline"]["K"] == [[0.5, 0.2]]
    assert data["train"]["count"] == 2 and data["holdout"]["mean_ms"] == pytest.approx(5)
    assert main(args + ["--period-ms", "3"]) == 2


def test_cli_urdf_metadata(tmp_path):
    args = ["demo", "--out", str(tmp_path), "--urdf", str(EXAMPLES / "openarm_v2.urdf")]
    assert main(args) == 2
    args += ["--joint", "openarm_left_joint4", "--lock", "openarm_left_joint6=0.4"]
    assert main(args) == 0
    assert json.loads((tmp_path / "audit.json").read_text())["joint"]["inertia"][0][
        0
    ] == pytest.approx(0.09858137)
    assert main(args + ["--lock", "openarm_left_joint6=0"]) == 2


@pytest.mark.parametrize(
    "csv_text",
    [
        "",
        "x\n3\n",
        "delay_ms\n",
        "delay_ms\n\n",
        "delay_ms\nNaN\n",
        "delay_ms\ninf\n",
        "delay_ms\n-3\n",
        "delay_ms\n3,4\n",
        "delay_ms,delay_ms\n3,4\n",
    ],
)
def test_invalid_csv(tmp_path, csv_text):
    path = tmp_path / "bad.csv"
    path.write_text(csv_text)
    with pytest.raises(ValueError):
        read_delays(path)


def test_bad_arguments_and_trace_overlap(tmp_path):
    path = tmp_path / "delays.csv"
    path.write_text("delay_ms\n2\n22\n9\n")
    assert main(["analyze", str(path), "--out", str(tmp_path)]) == 2
    assert path.read_text() == "delay_ms\n2\n22\n9\n"
    assert main(["analyze", str(path), "--train-fraction", "1"]) == 2
    assert main(["demo", "--joint", "j"]) == 2
    assert main(["demo", "--x0", "0", "0"]) == 2
    with pytest.raises(ValueError):
        read_delays(path, ["delay_ms", "delay_ms"])


def test_trace_summary_constant_and_correlated():
    assert summarize([0.013] * 10)["lag1"] is None
    assert summarize([0.1, 0.2] * 10)["lag1"] == pytest.approx(-1)
    with pytest.raises(ValueError):
        summarize([-0.1])


def test_model_label_cannot_escape_embedded_json(tmp_path):
    from dataclasses import replace

    from jitterservo import load_urdf

    name = "</script><script>window.injection=true</script>"
    p = load_urdf(EXAMPLES / "openarm_v2.urdf", "openarm_left_joint4")
    a = audit(p.plant(), [0.01, 0.02], [0.01, 0.03], profile=replace(p, names=(name,)))
    a.write(tmp_path)
    assert name not in (tmp_path / "report.html").read_text()
    assert json.loads((tmp_path / "audit.json").read_text())["joint"]["names"] == [name]
