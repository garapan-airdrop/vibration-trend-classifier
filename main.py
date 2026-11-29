#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Python 3.13 standard library only; deterministic.
"""

import json
import math
import os
import sys
from bisect import bisect_left, bisect_right

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs):
    if not xs:
        return 0.0
    c = median(xs)
    return median([abs(x - c) for x in xs])


def log10_safe(v):
    if v is None or not isinstance(v, (int, float)):
        return None
    if isinstance(v, bool) or not math.isfinite(v) or v <= 0:
        return None
    return math.log10(v)


def floor_split(logvals, times):
    """Split inactive floor readings from active ones.

    Finds the largest gap between consecutive sorted log-values in the
    lower 60% of the data.  A gap of >= 0.18 dex (about 1.5x) with at
    least two readings below it marks a low floor cluster, but only when
    the low group is really a floor: either its readings are interleaved
    in time with the high ones (inactive periods scattered through the
    series) or the low group is diffuse (a floor plus warm-up values),
    so a plain step up from a stable baseline is not mistaken for one.
    Returns the log threshold; values above it are active.  None = no floor.
    """
    n = len(logvals)
    if n < 4:
        return None
    s = sorted(logvals)
    hi = int(0.6 * n)
    if hi < 3:
        return None
    best_gap = 0.0
    best_i = -1
    for i in range(2, hi + 1):
        gap = s[i] - s[i - 1]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 0.18:
        return None
    thr = 0.5 * (s[best_i - 1] + s[best_i])
    low = sorted(v for v in logvals if v <= thr)
    high_t = [times[j] for j in range(n) if logvals[j] > thr]
    low_t = [times[j] for j in range(n) if logvals[j] <= thr]
    if not low or not high_t or not low_t:
        return None
    p5 = low[max(0, (5 * len(low)) // 100)]
    p95 = low[min(len(low) - 1, (95 * len(low)) // 100)]
    diffuse = (p95 - p5) > 0.35
    med_high = median(high_t)
    interleaved = min(low_t) < med_high < max(low_t)
    if not (diffuse or interleaved):
        return None
    return thr


def remove_glitches(xs):
    """Flag isolated single-reading outliers in log space.

    A reading is a glitch when it deviates > 0.5 dex from the median of
    its (up to 4) neighbours while both adjacent readings are normal, so
    a genuine step or ramp (consecutive deviant readings) is kept.
    Returns a boolean list: True means keep.
    """
    n = len(xs)
    keep = [True] * n
    if n < 3:
        return keep
    dev = [0.0] * n
    for i in range(n):
        neigh = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                neigh.append(xs[j])
        dev[i] = abs(xs[i] - median(neigh)) if neigh else 0.0
    for i in range(n):
        if dev[i] <= 0.5:
            continue
        left_ok = (i == 0) or (dev[i - 1] <= 0.5)
        right_ok = (i == n - 1) or (dev[i + 1] <= 0.5)
        if left_ok and right_ok:
            keep[i] = False
    return keep


def classify(timestamps, values):
    """Return (label, onset_time)."""
    n = len(timestamps)
    if n != len(values) or n < 4:
        return "insufficient_data", None
    ts = []
    xs = []
    for t, v in zip(timestamps, values):
        if not isinstance(t, (int, float)) or isinstance(t, bool):
            return "insufficient_data", None
        if not math.isfinite(t):
            return "insufficient_data", None
        lv = log10_safe(v)
        if lv is None:
            return "insufficient_data", None
        ts.append(float(t))
        xs.append(lv)
    # times are promised strictly increasing; sort defensively (stable)
    order = sorted(range(n), key=lambda i: ts[i])
    ts = [ts[i] for i in order]
    xs = [xs[i] for i in order]

    # ---- active vs inactive floor -------------------------------------
    thr = floor_split(xs, ts)
    if thr is None:
        active = list(range(n))
    else:
        active = [i for i in range(n) if xs[i] > thr]
    ta = [ts[i] for i in active]
    xa = [xs[i] for i in active]

    # ---- rules A and B (active readings, glitches included) -----------
    if len(ta) < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    # ---- glitch removal for shape analysis ----------------------------
    keep = remove_glitches(xa)
    clean_idx = [j for j in range(len(ta)) if keep[j]]
    tc = [ta[j] for j in clean_idx]
    xc = [xa[j] for j in clean_idx]
    m = len(tc)
    if m < 5:
        return "insufficient_data", None

    # ---- baseline level and noise scale -------------------------------
    # Trimmed baseline: drop the top quarter of the first readings (a
    # brief early transient or a cycle peak cannot inflate the level)
    # and the bottom tenth (stray floor readings cannot drag it down).
    kbase = min(20, max(5, m // 5))
    head = sorted(xc[:kbase])
    lo_cut = len(head) // 10
    hi_cut = len(head) - (len(head) // 4)
    keep_head = head[lo_cut:hi_cut] if hi_cut > lo_cut else head
    base = median(keep_head)
    mad_head = mad(keep_head)
    diffs = [xc[i + 1] - xc[i] for i in range(m - 1)]
    scale = mad(diffs)
    thresh = min(0.25, max(0.06, 3.0 * scale, 3.0 * mad_head))
    small = max(0.03, 1.5 * scale)

    # rolling median (window 5) to suppress cycles and noise
    s = []
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        s.append(median(xc[lo:hi]))

    def first_elevated(i):
        """First index near smoothed index i that starts a real run.

        Looks both ways around i (within 14 days either way) for the
        first reading whose smoothed value is above baseline + 0.9 *
        threshold.  The walk-back bar sits a little below the firing
        threshold: a slow rise only becomes detectable days after it
        starts, so the run's start is where the smoother first
        approaches the threshold, not where it firmly crosses it.  It
        stays above the cycle amplitude (about 0.7 * threshold here),
        so a cycle peak is not mistaken for the run's start.  A
        candidate is accepted only if the smoothed series stays above
        baseline + small from the candidate up to i: a cycle peak
        fails this (the smoother falls back to baseline before the
        real run), while a slow rise passes (its smoother dips but
        stays elevated).  The 5-reading median already guards against
        a lone high reading, so the raw value needs no extra test.
        The window is time-based, not index-based, so a dense
        sampling burst cannot hide the true start of the run.
        """
        walk_bar = base + 0.9 * thresh
        lo = max(0, bisect_left(tc, tc[i] - 14.0))
        hi = min(m - 1, bisect_right(tc, tc[i] + 14.0) - 1)
        for kk in range(lo, hi + 1):
            if s[kk] > walk_bar:
                # candidate: does the elevation hold until i?
                holds = True
                for jj in range(kk, i + 1):
                    if s[jj] <= base + small:
                        holds = False
                        break
                if holds:
                    return kk
        return i

    def episode_end(k):
        e = k
        dips = 0
        while e + 1 < m:
            if xc[e + 1] > base + small:
                e += 1
                dips = 0
            elif dips == 0:
                # one isolated raw dip (noise on a slow rise) does not
                # end the episode; a second one in a row does
                dips = 1
                e += 1
            else:
                break
        if dips == 1 and xc[e] <= base + small:
            e -= 1
        return e

    def confirm_with(onset):
        pre = [t for t in ta if t < onset]
        post = [t for t in ta if t >= onset]
        if len(pre) >= 6 and len(post) >= 7:
            if (pre[-1] - pre[0]) >= 10.0 and (post[-1] - post[0]) >= 14.0:
                return True
        return False

    def confirm_and_emit(k, label):
        """Check confirmation rules; return (label, onset) or insufficient."""
        # onset: midpoint between the last active reading before the
        # departure and the first active reading of it.
        apos = clean_idx[k]
        if apos > 0:
            onset = 0.5 * (ta[apos - 1] + ta[apos])
        else:
            onset = ta[apos]
        if confirm_with(onset):
            return label, round(onset, 4)
        return "insufficient_data", None

    def classify_shape(k):
        """Label a genuine departure starting at clean index k."""
        post_s = s[k:]
        p = len(post_s)
        third = max(1, p // 3)
        t1 = median(post_s[:third])
        t2 = median(post_s[third:2 * third])
        t3 = median(post_s[2 * third:])
        peak = max(post_s)
        recovered = t3 <= base + max(thresh, 0.5 * (peak - base))
        if recovered:
            return "spike_recovery"
        rising = (t3 - t2) > max(0.5 * thresh, 0.04)
        if rising:
            return "sustained_rise"
        return "step_stable"

    # ---- forward scan for the first departure -------------------------
    pos = 0
    while True:
        dep = -1
        for i in range(pos, m):
            above = s[i] > base + thresh
            nxt = (i + 1 < m and s[i + 1] > base + thresh)
            last = (i == m - 1 and s[i] > base + 2.0 * thresh)
            if (above and nxt) or last:
                dep = i
                break
        if dep < 0:
            break
        k = first_elevated(dep)
        e = episode_end(k)
        if e < m - 1:
            dur = tc[e] - tc[k]
            cnt = e - k + 1
            # A restart transient is really brief: a couple of readings
            # inside a day.  Anything longer counts as a genuine
            # elevation, even right after a gap.
            if dur < 1.0 and cnt <= 3:
                pos = max(e + 1, dep + 1)
                continue
        label = classify_shape(k)
        res = confirm_and_emit(k, label)
        if res[0] != "insufficient_data":
            return res
        # Unconfirmed departure: a false early elevation (or a transient
        # the episode test missed) must not end the analysis while a real
        # change may still lie ahead.  Skip it only when enough series
        # remains after the episode to hold a confirmed change.
        after = [tc[j] for j in range(e + 1, m)]
        if e < m - 1 and len(after) >= 7 and (after[-1] - after[0]) >= 14.0:
            pos = max(e + 1, dep + 1)
            continue
        return "insufficient_data", None

    # ---- no smoothed departure: check a short elevated tail -----------
    j = m - 1
    while j >= 0 and xc[j] > base + small:
        j -= 1
    tail_start = j + 1
    tail_len = m - tail_start
    if tail_len >= 2 and median(xc[tail_start:]) > base + thresh:
        if tail_len <= 5:
            return "insufficient_data", None
        label = classify_shape(tail_start)
        return confirm_and_emit(tail_start, label)

    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return 0
    stem = names[0][:-3]
    try:
        with open(os.path.join(in_dir, names[0]),
                  "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
    except (OSError, ValueError):
        label, onset = "insufficient_data", None
    else:
        if isinstance(data, dict):
            label, onset = classify(data.get("timestamps", []),
                                    data.get("values", []))
        else:
            label, onset = "insufficient_data", None
    if label not in LABELS:
        label, onset = "insufficient_data", None
    if label in ("no_change", "insufficient_data"):
        onset = None
    os.makedirs(out_dir, exist_ok=True)
    out = {"label": label, "onset_time": onset}
    with open(os.path.join(out_dir, stem + ".out"),
              "w", encoding="utf-8") as f:
        f.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
