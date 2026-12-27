"""Compile the actual artifact, including held-input feedback, aliasing and rejection paths."""

import shutil
import subprocess

import numpy as np
import pytest

from jitterservo import Loop, Plant, c_header, design


@pytest.mark.parametrize("compiler,standard,ext", [("cc", "c99", "c"), ("c++", "c++17", "cpp")])
def test_standalone_kernel(tmp_path, compiler, standard, ext):
    if not shutil.which(compiler):
        pytest.skip(f"{compiler} is not installed")
    p = Plant([[-1, 1], [0, -2]], np.eye(2), np.eye(2), np.eye(2))
    c = design(Loop(p, [0.01, 0.02, 0.03]))
    (tmp_path / "jitterservo_gain.h").write_text(c_header(c.K))
    path = tmp_path / f"test.{ext}"
    path.write_text("""
        #include "jitterservo_gain.h"
        #include <stdio.h>
        int main(void) {
            double x[] = {0.2,-0.7};
            double u[] = {0.8,-0.5};
            double next[] = {10,11};
            if (!jitterservo_step(x,2,u,2,u,2)) return 1;
            printf("%.17g %.17g",u[0],u[1]);
            if (jitterservo_step(NULL,2,u,2,next,2)) return 2;
            if (jitterservo_step(x,1,u,2,next,2)) return 3;
            if (jitterservo_step(x,2,u,2,next,1)) return 4;
            if (jitterservo_step(x,2,u,1,next,2)) return 5;
            u[1] = NAN;
            if (jitterservo_step(x,2,u,2,next,2)) return 6;
            if (next[0]!=10 || next[1]!=11) return 7;
            return 0;
        }
    """)
    binary = tmp_path / "test"
    subprocess.run(
        [
            compiler,
            f"-std={standard}",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(path),
            "-o",
            str(binary),
        ],
        check=True,
    )
    output = subprocess.check_output([str(binary)], text=True)
    actual = np.fromstring(output, sep=" ")
    expected = c.command([0.2, -0.7], [0.8, -0.5])
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert np.linalg.norm(actual - c.command([0.2, -0.7], [0, 0])) > 1e-4


def test_invalid_gain_does_not_generate_header():
    with pytest.raises(ValueError):
        c_header([[1]])
    with pytest.raises(ValueError):
        c_header([[0, np.nan]])
