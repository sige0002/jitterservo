"""User-specified replay bounds, independent of the timing model tests."""

import json

import numpy as np
import pytest

from jitterservo import Plant, audit
from jitterservo.cli import main


def test_matching_histograms_can_have_different_peaks(tmp_path, capsys):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("delay_ms\n" + "10\n10\n10\n100\n" * 70)
    args = [
        "analyze",
        str(train),
        "--holdout",
        str(test),
        "--persistence",
        "0.8",
        "--header",
        "--out",
        str(tmp_path),
    ]
    limits = ["--state-limits", "0.1", "1", "--input-limits", "5"]
    header = tmp_path / "jitterservo_gain.h"

    def run(groups, options, expected):
        test.write_text("delay_ms\n" + "".join("100\n" * n + "10\n" * 20 for n in groups))
        assert main(args + options) == expected
        return json.loads((tmp_path / "audit.json").read_text())

    even = run([7] * 40 + [6] * 20, limits, 0)
    assert header.exists()
    assert any(c["exceeded"] for c in even["policies"]["baseline"]["replay"]["peak_checks"])
    header.unlink()
    clustered = [341] + [1] * 59
    failed = run(clustered, limits, 3)
    assert not header.exists()
    assert failed["K"] == even["K"]
    assert max(failed["tuning"]["holdout_radii"]) < 1
    trace = failed["policies"]["stochastic"]["replay"]
    assert trace["complete"]
    assert all(check["exceeded"] for check in trace["peak_checks"])
    assert trace["peak_abs_state"][0] == pytest.approx(2004.8455)
    assert trace["peak_abs_input"][0] == pytest.approx(223461.315)
    err = capsys.readouterr().err
    assert "|state[0]|" in err and "|input[0]|" in err and "No header exported" in err

    unchecked = run(clustered, ["--strict"], 0)
    assert header.exists()
    assert unchecked["policies"]["stochastic"]["replay"]["peak_checks"] == []
    assert "no user limits checked" in capsys.readouterr().out


@pytest.mark.parametrize(
    "option",
    [
        ["--state-limits", "1"],
        ["--state-limits", "1", "nan"],
        ["--input-limits", "1", "2"],
        ["--input-limits", "-1"],
        ["--input-limits", "inf"],
    ],
)
def test_invalid_limits_do_not_export(tmp_path, option):
    assert main(["demo", "--header", "--out", str(tmp_path), *option]) == 2
    assert not (tmp_path / "jitterservo_gain.h").exists()


@pytest.mark.parametrize("option", [["--state-limits", "0", "1"], ["--input-limits", "0"]])
def test_one_bound_implies_strict_and_preserves_old_header(tmp_path, option, capsys):
    header = tmp_path / "jitterservo_gain.h"
    header.write_text("old")
    assert main(["demo", "--header", "--out", str(tmp_path), *option]) == 3
    assert header.read_text() == "old"
    assert "stale" in capsys.readouterr().err


def test_initial_and_final_samples_inclusive_per_component():
    plant = Plant(-np.eye(2), np.eye(2), np.eye(2), np.eye(2))
    result = audit(
        plant,
        [0.01],
        [0.01],
        period_s=0.02,
        x0=[-1, 0],
        held=[0, -3],
        state_limits=[1, 0],
        input_limits=[0, 3],
    )
    checks = result.result["policies"]["stochastic"]["replay"]["peak_checks"]
    assert [(c["step"], c["exceeded"]) for c in checks] == [
        (0, False),
        (1, True),
        (1, True),
        (0, False),
    ]
    assert checks[1]["time_s"] == checks[2]["time_s"] == 0.02
    assert checks[3]["peak"] == 3


def test_truncation_still_blocks_permissive_limits(tmp_path, capsys):
    source = tmp_path / "trace.csv"
    source.write_text("delay_ms\n10\n10\n10\n")
    assert (
        main(
            [
                "analyze",
                str(source),
                "--x0",
                "1e121",
                "0",
                "--state-limits",
                "1e140",
                "1e140",
                "--out",
                str(tmp_path),
                "--header",
            ]
        )
        == 3
    )
    assert "truncated" in capsys.readouterr().err
    assert not (tmp_path / "jitterservo_gain.h").exists()


def test_bounds_also_enable_moment_check(tmp_path, capsys):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("delay_ms\n10\n10\n10\n")
    test.write_text("delay_ms\n200\n200\n")
    args = ["analyze", str(train), "--holdout", str(test), "--out", str(tmp_path)]
    assert main([*args, "--input-limits", "1e6", "--header"]) == 3
    err = capsys.readouterr().err
    assert "moment test failed" in err and "exceeds" not in err
    assert not (tmp_path / "jitterservo_gain.h").exists()
