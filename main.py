#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads a JSON line {"timestamps": [...], "values": [...]} from each .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change, insufficient_data.
Standard library only. Deterministic. Never exits non-zero on bad input.
"""

import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


# ---------------------------------------------------------------- utilities

def _median(xs):
    return median(xs) if xs else 0.0


def _mad(xs, center):
    if not xs:
        return 0.0
    return median([abs(x - center) for x in xs])


def rolling_median(v, w=7):
    n = len(v)
    h = w // 2
    out = []
    for i in range(n):
        out.append(median(v[max(0, i - h):min(n, i + h + 1)]))
    return out


def floor_cutoff(values):
    """Return a value threshold separating low inactive (floor) readings.

    The floor is a tight cluster of very low values separated from the active
    readings by a clear gap in log space.  We take the highest gap boundary
    whose lower value is below 0.3 (absolute) and whose log gap exceeds 0.5.
    Returns None when there is no such boundary (no floor readings).
    """
    s = sorted(x for x in values if x > 0)
    if len(s) < 4:
        return None
    best = None
    for i in range(len(s) - 1):
        g = math.log(s[i + 1]) - math.log(s[i])
        if g > 0.35 and s[i] < 0.3:
            if best is None or s[i] > best[0]:
                best = (s[i], s[i + 1])
    if best is None:
        return None
    return math.sqrt(best[0] * best[1])


def detect_glitches(v):
    """Flag isolated single readings that deviate from both neighbours.

    A glitch is one reading far from the medians of the three readings on
    either side, while those two sides agree with each other (so a step
    edge is never flagged).
    """
    n = len(v)
    gl = [False] * n
    for i in range(n):
        left = v[max(0, i - 3):i]
        right = v[i + 1:i + 4]
        if len(left) < 2 or len(right) < 2:
            continue
        lm = median(left)
        rm = median(right)
        level = median(left + right)
        if level <= 0:
            continue
        if abs(lm - rm) > 0.35 * level:
            continue
        mad = median([abs(x - level) for x in left + right])
        thr = max(8.0 * 1.4826 * mad, 0.45 * level)
        if abs(v[i] - level) > thr:
            gl[i] = True
    return gl


def best_split(sm):
    """Best single split of the smoothed series by two-sample t-statistic.

    Returns (score, k, mean_before, mean_after) with score = d / sqrt(1/k +
    1/(n-k)); the noise scale cancels in the comparison.  None if too short.
    """
    n = len(sm)
    if n < 8:
        return None
    pref = [0.0]
    for x in sm:
        pref.append(pref[-1] + x)
    best = None
    for k in range(4, n - 3):
        m1 = pref[k] / k
        m2 = (pref[n] - pref[k]) / (n - k)
        d = abs(m2 - m1)
        sc = d / math.sqrt(1.0 / k + 1.0 / (n - k))
        if best is None or sc > best[0]:
            best = (sc, k, m1, m2)
    return best


def walk_back_onset(ct, sm, k, level, noise):
    """Onset time by walking back from split k while smoothed values stay
    above `level`.  Returns the midpoint between the last below-threshold
    reading and the first above-threshold one (or the first time)."""
    j = k
    while j > 0 and sm[j - 1] > level:
        j -= 1
    if j <= 0:
        return ct[0]
    if j >= len(ct):
        return ct[-1]
    return (ct[j - 1] + ct[j]) / 2.0


def theil_sen(ct, cv, cap=300):
    """Robust slope of value vs time on a subsample; returns (slope, total)."""
    n = len(ct)
    if n < 4:
        return 0.0, 0.0
    step = max(1, n // cap)
    idx = list(range(0, n, step))
    if len(idx) > cap:
        idx = idx[:cap]
    slopes = []
    m = len(idx)
    for a in range(m):
        for b in range(a + 1, m):
            dt = ct[idx[b]] - ct[idx[a]]
            if dt > 0:
                slopes.append((cv[idx[b]] - cv[idx[a]]) / dt)
    if not slopes:
        return 0.0, 0.0
    slope = median(slopes)
    return slope, slope * (ct[-1] - ct[0])


def hinge_onset(ct, sm):
    """Onset of a gradual rise by a hinge fit: constant before the hinge,
    a line after it, on the smoothed series.  Returns the hinge time (the
    midpoint between the last pre-hinge reading and the first post-hinge
    one), or None.  O(n) via prefix sums."""
    n = len(sm)
    if n < 12:
        return None
    # prefix sums of t, t^2, v, t*v, v^2
    pt = [0.0]
    pt2 = [0.0]
    pv = [0.0]
    ptv = [0.0]
    pv2 = [0.0]
    for i in range(n):
        ti = ct[i]
        vi = sm[i]
        pt.append(pt[-1] + ti)
        pt2.append(pt2[-1] + ti * ti)
        pv.append(pv[-1] + vi)
        ptv.append(ptv[-1] + ti * vi)
        pv2.append(pv2[-1] + vi * vi)

    def seg_sse(a, b, line):
        """SSE of sm[a:b] under a constant (line=False) or LS line."""
        m = b - a
        if m <= 0:
            return 0.0
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        sv = pv[b] - pv[a]
        stv = ptv[b] - ptv[a]
        sv2 = pv2[b] - pv2[a]
        if not line or m < 3:
            return sv2 - sv * sv / m
        den = m * st2 - st * st
        if abs(den) < 1e-12:
            return sv2 - sv * sv / m
        slope = (m * stv - st * sv) / den
        inter = (sv - slope * st) / m
        return (sv2 - 2.0 * inter * sv - 2.0 * slope * stv
                + m * inter * inter + 2.0 * inter * slope * st
                + slope * slope * st2)

    best = None
    for h in range(5, n - 4):
        sse = seg_sse(0, h, False) + seg_sse(h, n, True)
        if best is None or sse < best[0]:
            best = (sse, h)
    if best is None:
        return None
    h = best[1]
    if h <= 0:
        return ct[0]
    return (ct[h - 1] + ct[h]) / 2.0


def bump_scan(ct, cv, sm, noise):
    """Find a bounded elevation (spike) in the raw clean values.

    The baseline is a low percentile of the values (the pre-change level
    for a spike, step or rise alike).  A bump is a run of readings clearly
    above it that returns to the old level afterwards, so a step (whose
    run extends to the end) or a rise (same) never counts.
    Returns (onset_time, peak, baseline) or None.
    """
    n = len(cv)
    if n < 12:
        return None
    svals = sorted(cv)
    base = svals[max(0, n // 4)]
    if base <= 0:
        return None
    thr_hi = base + max(4.0 * noise, 0.30 * base)
    thr_lo = base + max(3.0 * noise, 0.20 * base)
    best = None
    i = 0
    while i < n:
        # A spike needs a baseline period before it: a high regime at the
        # very start of the series is a "return to an earlier high regime"
        # pattern, not a spike.
        if i >= 3 and cv[i] > thr_hi:
            j = i
            while j < n and cv[j] > thr_lo:
                j += 1
            cnt = j - i
            if cnt >= 4:
                span = ct[j - 1] - ct[i]
                pre = median(cv[max(0, i - 10):i]) if i > 0 else base
                post = median(cv[j:j + 10]) if j < n else None
                peak = max(cv[i:j])
                if (span >= 1.5 and post is not None
                        and abs(post - pre) < 0.5 * max(peak - pre, 1e-9)
                        and peak - pre > max(5.0 * noise, 0.30 * max(pre, 1e-9))):
                    if best is None or (peak - pre) > best[1]:
                        best = (i, j, peak - pre, pre)
            i = max(j, i + 1)
        else:
            i += 1
    if best is None:
        return None
    i, j, _amp, _pre = best
    # Restart transient: a brief decaying bump right after a long gap is
    # a restart effect, not a spike.
    if i > 0 and ct[i] - ct[i - 1] >= 5.0 and (j - i) <= 5:
        first_half = median(cv[i:(i + j) // 2])
        second_half = median(cv[(i + j) // 2:j])
        if second_half < first_half:
            return None
    if i == 0:
        return ct[0], None, None
    return (ct[i - 1] + ct[i]) / 2.0, None, None


# ---------------------------------------------------------------- classifier

def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    cut = floor_cutoff(v)
    aidx = [i for i in range(n) if cut is None or v[i] >= cut]
    at = [t[i] for i in aidx]
    av = [v[i] for i in aidx]
    # Rules A / B use active readings (floor excluded, glitches kept).
    if len(aidx) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    gl = detect_glitches(av)
    ct = [at[i] for i in range(len(at)) if not gl[i]]
    cv = [av[i] for i in range(len(av)) if not gl[i]]
    if len(ct) < 10:
        ct, cv = at, av
    sm = rolling_median(cv, 7)
    level_all = median(cv)
    resid = [abs(cv[i] - sm[i]) for i in range(len(cv))]
    noise = 1.4826 * median(resid) if resid else 0.0
    noise = max(noise, 1e-9)
    if level_all <= 0:
        return "no_change", None

    # A bounded elevation that returns to the old baseline is a spike.
    # (Checked first: a short spike is diluted by the rolling median and
    # the changepoint test below can miss it entirely.)
    bump = bump_scan(ct, cv, sm, noise)
    if bump is not None:
        on = bump[0]
        j = 0
        while j < len(ct) and ct[j] < on:
            j += 1
        if len(ct) - j >= 7 and ct[-1] - ct[j] >= 14.0:
            return "spike_recovery", on
        # A bump at the very end with too little follow-up is not a
        # confirmed spike: fall through (rule C / transient handling).

    bs = best_split(sm)
    if bs is not None:
        sc, k, m1, m2 = bs
        d = abs(m2 - m1)
        if d > 0.15 * level_all and sc / noise > 6.0:
            r = _classify_departure(ct, cv, sm, k, m1, m2, noise, at)
            if r is not None:
                return r
    # No sharp departure: test for a gradual linear rise.
    slope, total = theil_sen(ct, cv)
    if total > 0.15 * level_all and total > 4.0 * noise and slope > 0:
        on = hinge_onset(ct, sm)
        if on is None:
            pre = median(cv[:max(1, len(cv) // 5)])
            end = median(cv[-max(1, len(cv) // 5):])
            lvl = pre + max(2.5 * noise, 0.02 * (end - pre))
            _, on = _earliest_onset(ct, sm, lvl)
        return "sustained_rise", on
    return "no_change", None


def _walkback_onset(ct, sm, k, lvl):
    """Onset by walking back from split k while smoothed values stay above
    lvl; the midpoint between the last below-threshold reading and the
    first above-threshold one (or the first time)."""
    if k >= len(ct):
        k = len(ct) - 1
    j = k
    while j > 0 and sm[j - 1] > lvl:
        j -= 1
    if j <= 0:
        return ct[0]
    return (ct[j - 1] + ct[j]) / 2.0


def _earliest_onset(ct, sm, lvl):
    """Earliest sustained crossing of `lvl` in the smoothed series.

    A crossing at index j counts when at least 8 of the next 10 smoothed
    values are above lvl and their median is above lvl (so a brief bump or
    a cycle peak does not count).  Returns (j, onset_time) with onset_time
    the midpoint between the previous reading and the crossing one, or
    (None, None) when there is no sustained crossing.
    """
    n = len(ct)
    for j in range(n):
        if sm[j] <= lvl:
            continue
        win = sm[j:min(n, j + 10)]
        if len(win) < 3:
            continue
        above = sum(1 for x in win if x > lvl)
        if above >= 0.8 * len(win) and median(win) > lvl:
            if j == 0:
                return j, ct[0]
            return j, (ct[j - 1] + ct[j]) / 2.0
    return None, None


def _rise_onset(ct, cv, sm, k, pre_med, post_late, noise):
    """Onset of a sustained rise.

    Two estimates: (a) the sustained threshold crossing on the smoothed
    series -- accurate when the rise is fast at the start (convex or
    two-stage); (b) the linear extrapolation of the post-change trend
    back to the pre-change level -- accurate for a slow steady (linear)
    rise, where the threshold crossing is late because the signal is
    buried in the noise for days.  The post-change shape decides: if the
    residuals of the post line bend (convex/concave) use (a), if the
    post is straight use (b).
    """
    lvl = pre_med + max(2.5 * noise, 0.02 * (post_late - pre_med))
    _, t_thr = _earliest_onset(ct, sm, lvl)
    # Extrapolation: fit a robust line to the "risers" -- the smoothed
    # values already a quarter of the way from the pre level to the peak --
    # and find where it crosses the pre level.  The riser segment is
    # longer than the changepoint's post segment, so the slope (and the
    # crossing) is more stable.  Only use it when the post is straight
    # (a bent post means convex/concave, where the threshold is right)
    # and when it is not absurdly far before the threshold crossing
    # (a badly underestimated slope pushes the crossing far too early).
    post_peak = max(sm[k:]) if k < len(sm) else post_late
    # A wider smoothing window for the fit: it averages out the daily
    # cycle that otherwise biases the slope.
    sm15 = rolling_median(cv, 15)
    thr = pre_med + 0.25 * (post_peak - pre_med)
    r0 = next((j for j in range(len(ct)) if sm15[j] > thr), None)
    t_ext = None
    if r0 is not None and len(ct) - r0 >= 8:
        slope, _tot = theil_sen(ct[r0:], sm15[r0:])
        if slope > 0:
            inter = median([sm15[j] - slope * ct[j]
                            for j in range(r0, len(ct))])
            tc = (pre_med - inter) / slope
            if ct[0] <= tc <= ct[-1]:
                res = [sm15[j] - (inter + slope * ct[j])
                       for j in range(r0, len(ct))]
                h = len(res) // 2
                rf = median(res[:max(1, h)])
                rs = median(res[max(1, h):])
                if not (rf > 0.5 * noise and rs < -0.5 * noise) and \
                   not (rf < -0.5 * noise and rs > 0.5 * noise):
                    t_ext = tc
    if t_thr is None:
        return t_ext
    if t_ext is None or t_ext < t_thr - 30.0:
        return t_thr
    return min(t_thr, t_ext)


def _classify_departure(ct, cv, sm, k, m1, m2, noise, at):
    """Classify a significant departure found at split k.  Returns
    (label, onset) or None to fall through to the gradual-rise test."""
    pre_med = median(cv[:k])
    post = cv[k:]
    post_sm = sm[k:]
    npost = len(post)
    if npost < 2:
        return None
    third = max(1, npost // 3)
    post_early = median(post[:third])
    post_mid = median(post[third:2 * third]) if npost >= 3 else post_early
    post_late = median(post[-third:])
    post_peak = max(post_sm)
    post_med = median(post)
    if post_med < pre_med:
        return ("no_change", None)  # downward departure: no upward change
    # Preliminary onset (low threshold) for the confirmation / rule-C math.
    l0 = pre_med + max(2.0 * noise, 0.10 * (post_peak - pre_med))
    j0, onset0 = _earliest_onset(ct, sm, l0)
    if j0 is None:
        return ("no_change", None)
    # Clean readings at/after the preliminary onset, and their span.
    n_after = len(ct) - j0
    span_after = ct[-1] - ct[j0]
    if n_after < 7 or span_after < 14.0:
        # Not a confirmed change: rule C or an ambiguous / transient tail.
        tail = _rule_c_tail(ct, cv, sm, j0, onset0, pre_med, noise,
                            post_peak, at)
        return tail
    # Confirmed change: classify the shape.
    # Recovered "fully or mostly": the late level is back more than half
    # the way from the peak toward the pre-change baseline.
    recovered = (post_late - pre_med) < 0.50 * (post_peak - pre_med)
    if recovered:
        # Spike or brief transient?  Count the elevated readings.
        eth = pre_med + 0.5 * (post_peak - pre_med)
        elev = [i for i in range(k, len(ct)) if sm[i] > eth]
        if elev:
            cnt = len(elev)
            span = ct[elev[-1]] - ct[elev[0]]
        else:
            cnt, span = 0, 0.0
        if cnt >= 4 and span >= 1.5:
            _, on = _earliest_onset(ct, sm, l0)
            return ("spike_recovery", on if on is not None else onset0)
        return ("no_change", None)  # brief bump / restart transient
    # Still rising after the change?  A step flattens, a rise keeps
    # climbing.  Two views: the middle-vs-late thirds (robust for a
    # convex/two-stage rise) and the post-change trend slope (robust for
    # a steady linear rise, where the thirds are flat because the
    # changepoint lands late).  Either one is enough.
    rising = ((post_late - post_mid) > 0.35 * (post_mid - pre_med)
              and (post_late - post_mid) > 1.0 * noise)
    if not rising:
        pslope, ptotal = theil_sen(ct[k:], sm[k:])
        rising = (pslope > 0
                  and ptotal > max(0.20 * (post_med - pre_med),
                                   2.0 * noise))
    if rising:
        on = _rise_onset(ct, cv, sm, k, pre_med, post_late, noise)
        return ("sustained_rise", on if on is not None else onset0)
    # Plateau after the transition: step.  Onset is the midpoint-level
    # crossing, walked back from the split so an early bump in the
    # pre-period can never be mistaken for the transition.
    lvl = (pre_med + post_med) / 2.0
    on = _walkback_onset(ct, sm, k, lvl)
    return ("step_stable", on if on is not None else onset0)


def _rule_c_tail(ct, cv, sm, j0, onset0, pre_med, noise, post_peak, at):
    """Handle a departure that is not confirmed (few post-onset readings or
    a short post-onset span).  Rule C -> insufficient_data, else no_change."""
    n_after = len(ct) - j0
    # Tail time: last active time minus the midpoint between the last
    # pre-departure active reading and the first elevated tail reading.
    # Active timestamps (with glitches) bracket the onset.
    ia = 0
    while ia < len(at) and at[ia] < onset0:
        ia += 1
    if ia == 0 or ia >= len(at):
        tail_time = 0.0
    else:
        tail_time = at[-1] - (at[ia - 1] + at[ia]) / 2.0
    if 2 <= n_after <= 5 and tail_time < 7.0:
        # Rule C candidate: check the exceptions.
        # (a) restart transient: tail starts after a long gap and decays.
        gap_before = 0.0
        if ia > 0 and ia < len(at):
            gap_before = at[ia] - at[ia - 1]
        tail_vals = cv[j0:]
        decays = (len(tail_vals) >= 2 and
                  median(tail_vals[len(tail_vals) // 2:]) <
                  median(tail_vals[:len(tail_vals) // 2]))
        if gap_before >= 5.0 and decays:
            return ("no_change", None)
        # (b) return to an earlier high regime.
        early = median(cv[:max(1, len(cv) // 5)])
        tail_med = median(tail_vals) if tail_vals else pre_med
        mid = median(cv[max(1, len(cv) // 5):j0]) if j0 > len(cv) // 5 else None
        if (mid is not None and abs(tail_med - early) < 0.25 * max(early, 1e-9)
                and mid < 0.8 * early):
            return ("no_change", None)
        return ("insufficient_data", None)
    return ("no_change", None)


# ---------------------------------------------------------------- entry point

def _find_inputs(indir):
    found = []
    for root, _dirs, files in os.walk(indir):
        for f in files:
            if f.endswith(".in"):
                found.append(os.path.join(root, f))
    found.sort()
    return found


def _solve_file(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = data["timestamps"]
        v = data["values"]
        if not isinstance(t, list) or not isinstance(v, list):
            raise ValueError("bad arrays")
        if len(t) != len(v) or len(t) == 0:
            raise ValueError("length mismatch")
        pairs = []
        for a, b in zip(t, v):
            try:
                fa = float(a)
                fb = float(b)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fa) and math.isfinite(fb):
                pairs.append((fa, fb))
        pairs.sort()
        if len(pairs) < 4:
            return {"label": "insufficient_data", "onset_time": None}
        ts = [p[0] for p in pairs]
        vs = [p[1] for p in pairs]
        label, onset = classify(ts, vs)
        if label in ("sustained_rise", "step_stable", "spike_recovery"):
            if onset is None or not math.isfinite(onset):
                onset = ts[len(ts) // 2]
            onset = min(max(onset, ts[0]), ts[-1])
            return {"label": label, "onset_time": onset}
        return {"label": label, "onset_time": None}
    except Exception:
        return {"label": "no_change", "onset_time": None}


def main(argv):
    # dirs: env vars first, then argv, then /input /output defaults
    indir = os.environ.get("MAKEFUN_INPUT_DIR")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if not indir and len(argv) > 1:
        indir = argv[1]
    if not outdir and len(argv) > 2:
        outdir = argv[2]
    indir = indir or "/input"
    outdir = outdir or "/output"
    try:
        os.makedirs(outdir, exist_ok=True)
    except Exception:
        pass
    for path in _find_inputs(indir):
        stem = os.path.splitext(os.path.basename(path))[0]
        ans = _solve_file(path)
        try:
            with open(os.path.join(outdir, stem + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(ans) + "\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
