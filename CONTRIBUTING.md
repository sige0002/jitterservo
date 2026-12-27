# Contributing

Useful contributions include reproducible timing counterexamples, independent solver checks, new transport models and examples with clearly stated measurement points. For a new timing model, specify when the state is sampled, when each command takes effect, and what the controller knows at that instant.

## Local setup

Use a source checkout and Python 3.10 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m pytest -q
python benchmarks/reproduce.py
python examples/kameoka.py
python examples/openarm.py
```

The C99 and C++17 tests compile a generated header if `cc` and `c++` are available. CI also installs the package into a clean environment and exercises the installed CLI. For optional independent URDF validation, see [the Pinocchio check](docs/validation.md#openarm-v2-model).

## Rebuild the report and README preview

The library itself uses no browser automation. To record the preview, install FFmpeg and run these additional development commands.

```sh
python -m pip install playwright
python -m playwright install chromium
python benchmarks/render_preview.py
```

The script runs a synthetic demo, tests the interactive HTML at desktop and phone widths, then writes `docs/demo.html` and `docs/preview.gif`. Pass `--chromium /path/to/chromium` to select an existing browser.

## Reporting a problem

Include the smallest synthetic trace that reproduces the issue, the sampling convention, Python and dependency versions, and the observed result. Reports may contain plant matrices, joint names, gains and timing information. Inspect attachments and remove sensitive details before sharing. Submit robot assets only if redistribution is permitted and include their provenance.

For numerical changes, include an independent comparison or a limiting case. Keep the implementation offline and document any assumptions affecting stability claims. Contributions are distributed under the repository's [Apache 2.0 license](LICENSE).
