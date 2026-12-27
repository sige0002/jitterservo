"""Emit a standalone, allocation-free C99/C++ feedback kernel."""

from __future__ import annotations

from numpy.typing import ArrayLike

from .system import _array


def c_header(gain: ArrayLike) -> str:
    """Return C source for one fixed feedback matrix with input/output validation."""
    k = _array(gain, "gain")
    m, d = k.shape
    n = d - m
    if n < 1:
        raise ValueError("gain must have at least one column beyond the held inputs")
    literals = ",\n        ".join(
        "{" + ", ".join(format(v, ".17e") for v in row) + "}" for row in k
    )
    return f"""/* JitterServo. Offline-designed linear feedback. No limits or actuator I/O.
 * Contract: u_next = -K [state, held]. Keep the plant and gain together.
 * Requires finite IEEE doubles, with fast-math disabled.
 */
#ifndef JITTERSERVO_GAIN_H
#define JITTERSERVO_GAIN_H
#include <math.h>
#include <stddef.h>
#define JITTERSERVO_N {n}
#define JITTERSERVO_M {m}

/* Return 1 on success. A rejected call returns 0 without writing next. */
static inline int jitterservo_step(
    const double *state, size_t state_count,
    const double *held, size_t held_count,
    double *next, size_t next_count)
{{
    static const double K[{m}][{d}] = {{
        {literals}
    }};
    double candidate[{m}];
    size_t i, j;
    if (!state || !held || !next || state_count != {n} ||
        held_count != {m} || next_count != {m}) return 0;
    for (j = 0; j < {n}; ++j) if (!isfinite(state[j])) return 0;
    for (j = 0; j < {m}; ++j) if (!isfinite(held[j])) return 0;
    for (i = 0; i < {m}; ++i) {{
        double value = 0.0;
        for (j = 0; j < {n}; ++j) value -= K[i][j] * state[j];
        for (j = 0; j < {m}; ++j) value -= K[i][{n}+j] * held[j];
        if (!isfinite(value)) return 0;
        candidate[i] = value;
    }}
    for (i = 0; i < {m}; ++i) next[i] = candidate[i];
    return 1;
}}
#endif
"""
