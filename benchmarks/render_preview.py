"""Regenerate docs/demo.html and the animated README from the real CLI output.

Optional development tools are Playwright, Chromium and ffmpeg.
"""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from jitterservo.cli import main

DOCS = Path(__file__).resolve().parents[1] / "docs"


def preview(executable: str | None) -> None:
    with TemporaryDirectory() as directory:
        work = Path(directory)
        assert main(["demo", "--strict", "--out", directory]) == 0
        report = work / "report.html"
        (DOCS / "demo.html").write_bytes(report.read_bytes())
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=executable)
            page = browser.new_page(viewport={"width": 1220, "height": 850}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(report.as_uri())
            assert page.locator("#rhoCandidate").text_content() == "0.822"
            frames = {}
            for value in range(9):
                page.locator("#repeat").evaluate(
                    "(el, value) => {el.value=value;el.dispatchEvent(new Event('input'))}", value
                )
                page.wait_for_timeout(40)
                frames[value] = page.screenshot()
            assert page.locator("#rhoCandidate").text_content() == "1.073"
            page.locator("#iid").click()
            assert page.locator("#rhoCandidate").text_content() == "0.822"
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth") <= 390
            assert not errors, errors
            browser.close()
        sequence = [0] * 12 + list(range(1, 8)) + [8] * 12 + list(range(7, 0, -1))
        for i, index in enumerate(sequence):
            (work / f"shot{i:03d}.png").write_bytes(frames[index])
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "5",
                "-i",
                str(work / "shot%03d.png"),
                "-filter_complex",
                "[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none",
                "-loop",
                "0",
                str(DOCS / "preview.gif"),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", default=os.getenv("CHROMIUM_PATH"))
    preview(parser.parse_args().chromium)
