"""Command-line interface for offline delay audits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from numpy.linalg import LinAlgError
from scipy.sparse.linalg import ArpackError

from .audit import audit, demo_delays
from .control import DesignError
from .export import c_header
from .system import Plant, joint
from .trace import read_delays
from .urdf import load_urdf


def _parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="jitterservo", description=__doc__)
    commands = main.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run a reproducible two-delay experiment")
    check = commands.add_parser("analyze", help="design and test feedback from a timing trace")
    for p in (demo, check):
        p.add_argument(
            "--out", type=Path, default=Path("jitterservo-report"), help="report directory"
        )
        groups = p.add_mutually_exclusive_group()
        groups.add_argument(
            "--plant", type=Path, help="JSON with continuous A, B, Q, R and optional S, W"
        )
        groups.add_argument(
            "--urdf", type=Path, help="trusted expanded URDF for local joint dynamics"
        )
        p.add_argument(
            "--persistence", type=float, help="tune for repeated delays up to this probability"
        )
        p.add_argument("--header", action="store_true", help="also write jitterservo_gain.h")
        p.add_argument(
            "--joint", action="append", help="selected revolute joint, repeat in state order"
        )
        p.add_argument(
            "--lock",
            action="append",
            default=[],
            metavar="NAME=VALUE",
            help="pose angle (rad) or displacement (m), repeatable",
        )
        p.add_argument("--x0", type=float, nargs="+", help="initial physical state in plant order")
        p.add_argument(
            "--held", type=float, nargs="+", help="applied input at sample zero (default zero)"
        )
        for kind, quantity in (("state", "physical state"), ("input", "held input")):
            p.add_argument(
                f"--{kind}-limits",
                type=float,
                nargs="+",
                action="extend",
                metavar="MAX",
                help=f"absolute sampled {quantity} limits in plant order (implies --strict)",
            )
        p.add_argument(
            "--baseline", type=Path, help="JSON with K to compare instead of mean-delay LQR"
        )
        p.add_argument(
            "--strict",
            action="store_true",
            help="return 3 and skip header on failed stability, stress or incomplete replay",
        )
    check.add_argument("trace", type=Path, help="CSV of end-to-end delays in milliseconds")
    check.add_argument(
        "--column", action="append", help="delay column in ms, repeat to sum components"
    )
    split = check.add_mutually_exclusive_group()
    split.add_argument("--holdout", type=Path, help="separate held-out trace, same column names")
    split.add_argument(
        "--train-fraction", type=float, default=0.7, help="chronological split (default 0.7)"
    )
    check.add_argument(
        "--period-ms", type=float, help="use periodic sampling, all delays <= period"
    )
    check.add_argument(
        "--full-stress",
        action="store_true",
        help="also solve large Markov eigenproblems for each stress setting",
    )
    return main


def _json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _inputs(args: argparse.Namespace) -> dict:
    profile = None
    if args.urdf:
        if not args.joint:
            raise ValueError("specify --joint when using --urdf")
        locks = {}
        for lock in args.lock:
            name, value = lock.split("=", 1)
            if name in locks:
                raise ValueError(f"duplicate lock {name}")
            locks[name] = float(value)
        profile = load_urdf(args.urdf, args.joint, positions=locks)
        plant = profile.plant()
    elif args.joint or args.lock:
        raise ValueError("--joint and --lock require --urdf")
    elif args.plant:
        plant = Plant(**_json(args.plant))
    else:
        plant = joint()
    demo = args.command == "demo"
    samples = demo_delays() if demo else read_delays(args.trace, args.column or ["delay_ms"])
    if not demo and args.holdout:
        train, test = samples, read_delays(args.holdout, args.column or ["delay_ms"])
    else:
        frac = 0.7 if demo else args.train_fraction
        if not 0 < frac < 1:
            raise ValueError("--train-fraction must be strictly between 0 and 1")
        cut = int(len(samples) * frac)
        train, test = samples[:cut], samples[cut:]
    period = getattr(args, "period_ms", None)
    return {
        "plant": plant,
        "persistence": args.persistence,
        "train_s": train,
        "holdout_s": test,
        "x0": args.x0,
        "held": args.held,
        "state_limits": args.state_limits,
        "input_limits": args.input_limits,
        "baseline_gain": _json(args.baseline)["K"] if args.baseline else None,
        "profile": profile,
        "synthetic": demo,
        "full_stress": getattr(args, "full_stress", False),
        "period_s": period / 1000 if period is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    strict = args.strict or args.state_limits is not None or args.input_limits is not None
    header = args.out / "jitterservo_gain.h"
    try:
        sources = [
            getattr(args, key, None) for key in ("trace", "holdout", "plant", "urdf", "baseline")
        ]
        outputs = {"report.html", "audit.json", "replay.csv", "delays.csv"}
        if args.header:
            outputs.add("jitterservo_gain.h")
        if any(
            source and source.resolve() in {(args.out / x).resolve() for x in outputs}
            for source in sources
        ):
            raise ValueError("output would overwrite an input file, choose a different --out")
        report = audit(**_inputs(args))
        report.write(args.out)
        data = report.result
        candidate = data["policies"]["stochastic"]
        tuning = data.get("tuning")
        replay = candidate["replay"]
        failures = []
        if candidate["holdout"]["status"] != "stable":
            failures.append("candidate held-out moment test failed")
        if tuning is not None and max(tuning["holdout_radii"]) >= 1 - 1e-8:
            failures.append("candidate held-out stress grid failed")
        if not replay["complete"]:
            failures.append("candidate replay truncated, full peaks unavailable")
        for check in replay["peak_checks"]:
            if check["exceeded"]:
                failures.append(
                    f"candidate |{check['kind']}[{check['index']}]| peak {check['peak']} "
                    f"exceeds {check['limit']} at step {check['step']} ({check['time_s']:.6g} s)"
                )
        if strict and failures:
            for reason in failures:
                print(f"Strict check failed. {reason.capitalize()}", file=sys.stderr)
            if args.header:
                note = " Any pre-existing header is stale." if header.exists() else ""
                print(f"No header exported.{note}", file=sys.stderr)
        elif args.header:
            header.write_text(c_header(data["K"]), encoding="utf-8")
    except (
        OSError,
        ValueError,
        ArithmeticError,
        KeyError,
        TypeError,
        DesignError,
        csv.Error,
        LinAlgError,
        ArpackError,
    ) as exc:
        print(f"jitterservo: {exc}", file=sys.stderr)
        if args.header:
            print("Header export unsuccessful. Discard any stale header.", file=sys.stderr)
        return 2

    print("Synthetic demo" if data["synthetic"] else "CSV trace")
    print(
        f"{data['train']['count']} training / {data['holdout']['count']} held-out cycles  "
        f"mean {data['holdout']['mean_ms']:.2f} ms  p99 {data['holdout']['p99_ms']:.2f} ms"
    )
    print("Held-out i.i.d. model       mean rho   second rho   H2       status")
    for info in data["policies"].values():
        test = info["holdout"]
        h2 = f"{test['h2']:.4f}" if test["h2"] is not None else "n/a"
        print(
            f"{info['label']:<26}  {test['rho_mean']:<11.4f}{test['rho_second']:<13.4f}"
            f"{h2:<9}{test['status']}"
        )
    if tuning:
        print(
            f"Tail mass mixed in: {tuning['tail_mass']:.0%}. "
            f"Peak held-out radius on stress grid: {max(tuning['holdout_radii']):.4f}"
        )
    for kind, limits in (("state", args.state_limits), ("input", args.input_limits)):
        scope = f"limits {limits}" if limits is not None else "no user limits checked"
        peaks = replay[f"peak_abs_{kind}"]
        print(f"Candidate sampled |{kind}| peaks {peaks} ({scope})")
    print("A stable model can fail under correlated stalls. Inspect the burst stress test.")
    print(args.out / "report.html")
    return 3 if strict and failures else 0
