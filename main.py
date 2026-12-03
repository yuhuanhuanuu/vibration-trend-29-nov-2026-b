import bisect
import json
import math
import os
from pathlib import Path
from statistics import median


def bins(points, width):
    groups = {}
    start = points[0][0]
    for t, v in points:
        groups.setdefault(int((t - start) / width), []).append((t, v))
    return [(median([p[0] for p in group]), median([p[1] for p in group]))
            for group in groups.values()]


def classify(data):
    times = data['timestamps']
    values = [math.log10(v) for v in data['values']]
    ordered = sorted(values)
    gaps = [(ordered[i + 1] - ordered[i], i) for i in range(int(len(values) * .6))]
    gap, index = max(gaps)
    cutoff = -math.inf
    if gap >= .15:
        candidate = (ordered[index] + ordered[index + 1]) / 2
        low = [i for i, v in enumerate(values) if v < candidate]
        leading = low == list(range(len(low)))
        long_high_low = (median([values[i] for i in low]) > math.log10(.2)
                         and (leading or times[low[-1]] - times[low[0]] > .3 * (times[-1] - times[0])))
        if not long_high_low:
            cutoff = candidate
    active = [(t, v) for t, v in zip(times, values) if v >= cutoff]
    if len(active) < 15 or active[-1][0] - active[0][0] < 14:
        return 'insufficient_data', None
    clean = [p for i, p in enumerate(active) if i == 0 or i == len(active) - 1 or
             abs(p[1] - (active[i - 1][1] + active[i + 1][1]) / 2) <= .35]
    span = active[-1][0] - active[0][0]
    width = max(5, span / 30)
    coarse = bins(clean, width)
    baseline_bins = [v for t, v in coarse if t <= active[0][0] + .25 * span]
    base = median(baseline_bins or [coarse[0][1]])
    ts = [p[0] for p in active]

    def confirmed(t):
        i = bisect.bisect_left(ts, t)
        return i >= 6 and len(ts) - i >= 7 and ts[i - 1] - ts[0] >= 10 and ts[-1] - ts[i] >= 14

    fine = bins(clean, 3)
    peak_i = max(range(len(fine)), key=lambda i: fine[i][1])
    peak = fine[peak_i][1]
    tail = [v for t, v in fine if t > fine[peak_i][0]]
    if peak >= base + .18 and tail and peak - median(tail[-max(1, len(tail)//2):]) >= .5 * (peak - base):
        threshold = base + .5 * (peak - base)
        elevated = [(t, v) for t, v in clean if v > threshold and t <= fine[peak_i][0] + 3]
        if len(elevated) >= 4 and elevated[-1][0] - elevated[0][0] >= 1.5:
            onset = elevated[0][0]
            if confirmed(onset):
                return 'spike_recovery', onset

    n = len(coarse)
    ys = [v for _, v in coarse]
    mean = sum(ys) / n
    total = sum((v - mean) ** 2 for v in ys)
    best = None
    for i in range(2, n - 1):
        left, right = ys[:i], ys[i:]
        a, b = median(left), median(right)
        loss = sum((v - a) ** 2 for v in left) + sum((v - b) ** 2 for v in right)
        if b - a >= .07 and (best is None or loss < best[0]):
            best = (loss, i, a, b)
    step = best is not None and total > 0 and best[0] <= .8 * total
    xmean = sum(t for t, _ in coarse) / n
    denom = sum((t - xmean) ** 2 for t, _ in coarse)
    slope = sum((t - xmean) * (v - mean) for t, v in coarse) / denom if denom else 0
    linear_loss = sum((v - mean - slope * (t - xmean)) ** 2 for t, v in coarse)
    rise = slope > .001 and slope * span >= .10 and total > 0 and linear_loss <= .8 * total
    late_start = best[1] if step else 2 * n // 3
    late = median(ys[late_start:])
    if late - base < .05:
        step = rise = False
    if step or rise:
        if rise and (not step or linear_loss < best[0] * .85):
            # Fit a flat baseline followed by a continuous linear climb.
            fits = []
            for t, _ in coarse[2:-2]:
                distances = [max(0, x - t) for x, _ in coarse]
                scale = sum(x * x for x in distances)
                rate = max(0, sum(x * (v - base) for x, v in zip(distances, ys)) / scale) if scale else 0
                loss = sum((v - base - rate * x) ** 2 for x, v in zip(distances, ys))
                fits.append((loss, t))
            boundary = min(fits)[1] if fits else xmean
            # Refine the boundary with the best two-median split in its local window.
            lo, hi = boundary - 1.5 * width, boundary + 1.5 * width
            left_level = median([v for t, v in clean if t < lo] or [base])
            right_level = median([v for t, v in clean if t > hi] or [late])
            loss = sum((v - right_level) ** 2 for _, v in clean)
            options = []
            for t, v in clean:
                loss += (v - left_level) ** 2 - (v - right_level) ** 2
                if lo <= t <= hi:
                    options.append((loss, t))
            onset = min(options)[1] if options else boundary
            label = 'sustained_rise'
        else:
            boundary = (coarse[best[1]-1][0] + coarse[best[1]][0]) / 2
            candidates = [(t, v) for t, v in clean if abs(t - boundary) <= 1.5 * width]
            threshold = (best[2] + best[3]) / 2
            above = [t for t, v in candidates if v >= threshold]
            onset = above[0] if above else boundary
            label = 'step_stable'
        if confirmed(onset):
            return label, onset

    threshold = base + .10
    tail_points = []
    for p in reversed(clean):
        if p[1] < threshold:
            break
        tail_points.append(p)
    if 2 <= len(tail_points) <= 5:
        first = tail_points[-1][0]
        i = bisect.bisect_left(ts, first)
        if i and ts[-1] - (ts[i-1] + ts[i]) / 2 < 7:
            return 'insufficient_data', None
    return 'no_change', None


def main():
    input_dir = Path(os.environ.get('MAKEFUN_INPUT_DIR', '/input'))
    output_dir = Path(os.environ.get('MAKEFUN_OUTPUT_DIR', '/output'))
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(input_dir.glob('*.in')):
        with path.open(encoding='utf-8') as source:
            label, onset = classify(json.load(source))
        with (output_dir / (path.stem + '.out')).open('w', encoding='utf-8', newline='\n') as target:
            target.write(json.dumps({'label': label, 'onset_time': onset}, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
