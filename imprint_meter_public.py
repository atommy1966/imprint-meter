#!/usr/bin/env python3
"""Imprint meter (public version): read a track's decoder-imprint readings.

Measures, from a WAV file:
  coarse_grid   strength of the 60 ms / 120 ms periodic structure in the
                long-term spectrum (normalized ratio; the "grid" left by
                Suno's decoder)
  fine_ladder   periodic peaks below 50 ms (the fine "comb teeth"):
                estimated base interval and completeness
  band_energy   share of total energy (20 Hz-20 kHz) inside 4-17 kHz
  imprint_space the track's position in an 11-feature imprint space,
                expressed as the distance to the Suno v6 signature, the
                percentile within a reference population of 26 real v6
                full songs, and whether it falls inside that population's
                observed range (reference_v6.json, shipped alongside)

This is a proxy measurement built from public information about how the
detection side works. It is NOT any distributor's actual detector, and a
position inside the reference distribution is not a pass guarantee.

Requirements: Python 3, numpy, scipy. No other dependencies for measuring;
matplotlib is needed only for the optional --plot figures.

Usage:
  python3 imprint_meter_public.py <audio.wav> [--json] [--plot OUTDIR]
"""
import argparse, json, os, sys
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks, resample_poly

SR = 48000
NFFT = 2 ** 17
BAND = (4000, 17000)
TOTAL_BAND = (20, 20000)
COARSE_TARGETS = (60, 120)      # ms
FINE_RANGE = (2.0, 50.0)        # ms
PEAK_HEIGHT = 4.0               # normalized-ratio units
PEAK_PROMINENCE = 2.0
PEAK_MIN_DIST_MS = 0.25
RATIO_MAX_Q_MS = 200.0          # ratio curve is read only up to here

FEAT_NAMES = [
    "comb60 5.5-8.5k", "comb60 8.5-12.5k", "comb60 12.5-15.5k",
    "comb120 5.5-8.5k", "comb120 8.5-12.5k", "comb120 12.5-15.5k",
    "fullband 60ms", "fullband 120ms", "ratio 120/60",
    "ladder present", "ladder completeness",
]

# sliding-window comb profile (band-profile features)
COMB_WIN_HZ = 3000.0
COMB_CENTERS = np.arange(5500.0, 15500.0 + 1e-9, 250.0)
_CC_KHZ = COMB_CENTERS / 1000.0
PROFILE_BANDS = [(_CC_KHZ >= 5.5) & (_CC_KHZ < 8.5),
                 (_CC_KHZ >= 8.5) & (_CC_KHZ < 12.5),
                 (_CC_KHZ >= 12.5) & (_CC_KHZ <= 15.5)]


# ---------------------------------------------------------------- loading
def load_audio(path, sr=SR):
    """WAV -> float32 mono at `sr`, via scipy only."""
    fs, data = wavfile.read(path)
    if data.dtype == np.int16:
        y = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        y = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        y = (data.astype(np.float32) - 128.0) / 128.0
    else:
        y = data.astype(np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if fs != sr:
        g = gcd(int(fs), int(sr))
        y = resample_poly(y, sr // g, fs // g).astype(np.float32)
    return y


# ------------------------------------------------------- spectrum/cepstrum
def avg_spectrum(path):
    """Average power spectrum over non-overlapping 2^17 Hann windows."""
    y = load_audio(path)
    win = np.hanning(NFFT)
    acc, cnt = None, 0
    for i in range(0, len(y) - NFFT + 1, NFFT):
        P = np.abs(np.fft.rfft(y[i:i + NFFT] * win)) ** 2
        acc = P if acc is None else acc + P
        cnt += 1
    if cnt == 0:
        raise ValueError("file shorter than one analysis window")
    freqs = np.fft.rfftfreq(NFFT, 1 / SR)
    return freqs, acc / cnt, cnt


def cepstrum(freqs, P):
    """Band log-power (4-17 kHz), cubic detrend, real cepstrum (irfft x4)."""
    m = (freqs >= BAND[0]) & (freqs <= BAND[1])
    logp = np.log10(P[m] + 1e-20)
    x = np.arange(len(logp))
    logp = logp - np.polyval(np.polyfit(x, logp, 3), x)
    cep = np.fft.irfft(logp, n=len(logp) * 4)
    df = freqs[1] - freqs[0]
    q_ms = np.arange(len(cep)) / (len(logp) * 4 * df) * 1000.0
    return q_ms, cep


def ratio_curve(q_ms, cep):
    """At each point, cep divided by the median |cep| within +-8 ms,
    excluding +-0.5 ms around the point."""
    dq = q_ms[1] - q_ms[0]
    half = int(8.0 / dq)
    excl = int(0.5 / dq)
    a = np.abs(cep)
    n = int(np.searchsorted(q_ms, RATIO_MAX_Q_MS))
    ratio = np.full(len(cep), np.nan)
    med_all = np.median(a)
    for i in range(n):
        lo, hi = max(0, i - half), min(len(cep), i + half)
        seg = np.concatenate([a[lo:max(lo, i - excl)], a[min(hi, i + excl):hi]])
        bg = np.median(seg) if len(seg) else med_all
        ratio[i] = cep[i] / (bg + 1e-12)
    return ratio


def prominence_probe_style(q_ms, cep, t_ms):
    """Legacy prominence definition, kept for cross-checks: cep at the
    target divided by the median |cep| over [0.6t, 1.5t], excluding
    +-3 samples around the target."""
    idx = np.argmin(np.abs(q_ms - t_ms))
    lo = np.argmin(np.abs(q_ms - t_ms * 0.6))
    hi = np.argmin(np.abs(q_ms - t_ms * 1.5))
    if idx - 3 > lo:
        neigh = np.concatenate([cep[lo:idx - 3], cep[idx + 4:hi]])
    else:
        neigh = cep[idx + 4:hi]
    return float(cep[idx] / (np.median(np.abs(neigh)) + 1e-12))


# ------------------------------------------------------------ fine ladder
def _match_tol(p_ms):
    return np.maximum(0.5, 0.04 * np.asarray(p_ms, dtype=float))


def _rungs(base_ms):
    out, m = [], 1
    while base_ms * m <= FINE_RANGE[1] + 1e-9:
        r = base_ms * m
        if r >= FINE_RANGE[0] - 1e-9:
            out.append(float(r))
        m += 1
    return out


KERNEL_SIGMA_MS = 0.2     # exactness kernel for base-interval estimation
RUNG_TOL_MS = 0.6         # a rung counts as present if a peak is this close


def estimate_base_interval(peaks):
    """Estimate the ladder's base interval from the detected peaks.

    Candidates are scored with a tight Gaussian exactness kernel
    (sigma = 0.2 ms), height-weighted, combined by F1 with rung precision
    (fraction of the candidate's multiples in [2, 50] ms that have a peak
    within 0.6 ms). Grid search over d in [2, 26] ms at 0.005 ms steps.
    Returns None when fewer than 3 peaks exist or the best F1 < 0.6."""
    if len(peaks) < 3:
        return None
    pos = np.array([p["q_ms"] for p in peaks])
    hgt = np.array([p["height_ratio"] for p in peaks])
    total_h = hgt.sum()

    def score(d):
        k = np.round(pos / d)
        k = np.where(k < 1, 1, k)
        dist = np.abs(pos - k * d)
        recall = float((hgt * np.exp(-dist ** 2 / (2 * KERNEL_SIGMA_MS ** 2))).sum() / total_h)
        rungs = _rungs(d)
        if not rungs:
            return 0.0
        hits = sum(any(abs(p - r) <= RUNG_TOL_MS for p in pos) for r in rungs)
        precision = hits / len(rungs)
        return 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)

    grid = np.arange(2.0, 26.0 + 1e-9, 0.005)
    scores = np.array([score(d) for d in grid])
    best = float(scores.max())
    if best < 0.6:
        return None
    tied = grid[scores >= best - 0.002]
    return float(tied.max())


def ladder_completeness(peaks_ms, base_ms):
    """Expected rungs = multiples of base within [2, 50] ms; a rung is
    detected when a peak lies within tolerance of it."""
    rungs = _rungs(base_ms)
    detected = [round(r, 3) for r in rungs
                if any(abs(p - r) <= float(_match_tol(r)) for p in peaks_ms)]
    rungs = [round(r, 3) for r in rungs]
    comp = (len(detected) / len(rungs)) if rungs else None
    return rungs, detected, comp


# ------------------------------------------------------------- comb profile
def _comb_at(q_ms, cep, t_ms):
    """The ratio-curve definition (median |cep| within +-8 ms excluding
    +-0.5 ms) evaluated at a single quefrency point."""
    idx = int(np.argmin(np.abs(q_ms - t_ms)))
    dq = q_ms[1] - q_ms[0]
    half = int(round(8.0 / dq))
    excl = int(round(0.5 / dq))
    a = np.abs(cep)
    lo = max(0, idx - half)
    hi = min(len(cep), idx + half)
    seg = np.concatenate([a[lo:max(lo, idx - excl)], a[min(hi, idx + excl):hi]])
    bg = np.median(seg) if len(seg) else np.median(a)
    return float(cep[idx] / (bg + 1e-12))


def comb_curve(freqs, P):
    """Sliding 3 kHz-window cepstrum ratio at 60/120 ms, window centres
    5.5-15.5 kHz in 250 Hz steps. Returns (comb60, comb120) lists."""
    m = (freqs >= BAND[0]) & (freqs <= BAND[1])
    f, p = freqs[m], P[m]
    logp_full = np.log10(p + 1e-20)
    df = f[1] - f[0]
    res = {60: [], 120: []}
    for c in COMB_CENTERS:
        sel = (f >= c - COMB_WIN_HZ / 2) & (f <= c + COMB_WIN_HZ / 2)
        seg = logp_full[sel]
        x = np.arange(len(seg))
        seg = seg - np.polyval(np.polyfit(x, seg, 3), x)
        cep = np.fft.irfft(seg, n=len(seg) * 4)
        q_ms = np.arange(len(cep)) / (len(seg) * 4 * df) * 1000.0
        for t in COARSE_TARGETS:
            res[int(t)].append(_comb_at(q_ms, cep, t))
    return res[60], res[120]


def _band_profile(c60, c120):
    c60 = np.array(c60, dtype=float)
    c120 = np.array(c120, dtype=float)
    return ([float(c60[m].mean()) for m in PROFILE_BANDS]
            + [float(c120[m].mean()) for m in PROFILE_BANDS])


# ------------------------------------------------------------------ meter
def measure(path, reference):
    freqs, P, nwin = avg_spectrum(path)
    q_ms, cep = cepstrum(freqs, P)
    ratio = ratio_curve(q_ms, cep)

    coarse = {}
    for t in COARSE_TARGETS:
        idx = np.argmin(np.abs(q_ms - t))
        coarse[f"{t}ms"] = {
            "ratio_normalized": float(ratio[idx]),
            "prominence_probe_style": prominence_probe_style(q_ms, cep, t),
        }

    sel = (q_ms >= FINE_RANGE[0]) & (q_ms <= FINE_RANGE[1])
    qs, rs = q_ms[sel], ratio[sel]
    dq = qs[1] - qs[0]
    pk, _ = find_peaks(rs, height=PEAK_HEIGHT, prominence=PEAK_PROMINENCE,
                       distance=max(1, int(PEAK_MIN_DIST_MS / dq)))
    peaks = [{"q_ms": float(qs[p]),
              "spacing_hz": float(1000.0 / qs[p]),
              "height_ratio": float(rs[p])} for p in pk]
    peaks_ms = [p["q_ms"] for p in peaks]
    base = estimate_base_interval(peaks)
    if base is not None:
        rungs, detected, comp = ladder_completeness(peaks_ms, base)
    else:
        rungs, detected, comp = [], [], None
    fine_ladder = {
        "peaks": peaks,
        "base_interval_ms": base,
        "expected_rungs_ms": rungs,
        "detected_rungs_ms": detected,
        "completeness": comp,
    }

    in_band = (freqs >= BAND[0]) & (freqs <= BAND[1])
    in_total = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    share = float(P[in_band].sum() / P[in_total].sum())
    band_energy = {
        "band_hz": list(BAND),
        "total_hz": list(TOTAL_BAND),
        "share": share,
        "share_percent": share * 100.0,
    }

    # imprint-space position (11 features, z-scored by the reference)
    c60, c120 = comb_curve(freqs, P)
    r60 = coarse["60ms"]["ratio_normalized"]
    r120 = coarse["120ms"]["ratio_normalized"]
    present = 1.0 if base is not None else 0.0
    compl = float(comp) if comp is not None else 0.0
    feats = np.array(_band_profile(c60, c120)
                     + [r60, r120, r120 / r60, present, compl])
    mu = np.array(reference["feature_mean"], dtype=float)
    sd = np.array(reference["feature_std"], dtype=float)
    sig_z = np.array(reference["signature_z"], dtype=float)
    ref_dist = np.array(reference["reference_distances"], dtype=float)
    z = (feats - mu) / sd
    dist = float(np.linalg.norm(z - sig_z))
    imprint_space = {
        "features_raw": dict(zip(FEAT_NAMES, [float(x) for x in feats])),
        "distance_to_imprint_signature": dist,
        "percentile_in_real_v6": float(100.0 * np.sum(ref_dist < dist) / len(ref_dist)),
        "inside_real_v6_distribution": bool(dist <= float(ref_dist.max())),
    }

    return {
        "file": path,
        "windows": nwin,
        "coarse_grid": coarse,
        "fine_ladder": fine_ladder,
        "band_energy": band_energy,
        "imprint_space": imprint_space,
    }


def load_reference():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "reference_v6.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ plots
def _setup_japanese_font(plt):
    """Register Noto Sans CJK (when present) so Japanese labels render."""
    import matplotlib.font_manager as fm
    for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
        if os.path.exists(cand):
            try:
                fm.fontManager.addfont(cand)
            except Exception:
                pass
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False


def _distance_plot(plt, ref_dist, dist, pct, stem, outdir):
    """Write <name>_distance.png: the reference tracks' distances as a
    dot strip along the x axis, with dashed lines at the reference
    median and p90 and at the reference maximum (the observed edge of
    the distribution); the measured track is a large star above the
    strip, labeled with its distance and percentile. Modeled on the
    research figure ladder-imprint-distance.png. When the measured
    distance lies far beyond the edge, the x axis is broken so the
    reference strip stays readable, and the omitted interval is noted
    in the title."""
    ref_median = float(np.median(ref_dist))
    ref_p90 = float(np.percentile(ref_dist, 90))
    ref_max = float(ref_dist.max())
    own_color = "#7b3294"
    edge_color = "#cc2222"
    stat_color = "0.35"
    star_y = 1.15
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.30, 0.30, size=len(ref_dist))
    own_label = f"この曲：距離 {dist:.2f}（パーセンタイル {pct:.0f}）"
    fname = os.path.join(outdir, f"{stem}_distance.png")

    def _strip(ax):
        ax.scatter(ref_dist, jitter, s=42, color="#8fb0cc",
                   edgecolor="#3366aa", lw=0.5, zorder=2)
        ax.axvline(ref_median, color=stat_color, lw=1.2, ls="--", zorder=3)
        ax.axvline(ref_p90, color=stat_color, lw=1.2, ls=":", zorder=3)
        ax.axvline(ref_max, color=edge_color, lw=1.6, ls="--", zorder=3)
        for x, y, label, color in (
                (ref_median, 0.58, f"基準26曲の中央値 {ref_median:.2f}",
                 stat_color),
                (ref_p90, 0.88, f"基準26曲の p90 {ref_p90:.2f}",
                 stat_color),
                (ref_max, 0.58, f"分布の端（最大 {ref_max:.2f}）",
                 edge_color)):
            ax.annotate(label, (x, y), textcoords="offset points",
                        xytext=(-6, 0), ha="right", va="center",
                        fontsize=11.5, color=color, zorder=4,
                        bbox=dict(fc="white", ec="none", alpha=0.75,
                                  pad=1.0))
        ax.set_ylim(-0.55, 1.60)
        ax.set_yticks([])

    def _star(ax, above=False):
        ax.plot([dist], [star_y], marker="*", markersize=30,
                markerfacecolor=own_color, markeredgecolor="black",
                markeredgewidth=0.9, linestyle="none", zorder=5,
                clip_on=False)
        if above:
            ax.annotate(own_label, (dist, star_y),
                        textcoords="offset points", xytext=(0, 24),
                        ha="center", va="bottom", fontsize=12.5,
                        fontweight="bold", zorder=6)
        else:
            ax.annotate(own_label, (dist, star_y),
                        textcoords="offset points", xytext=(26, 0),
                        ha="left", va="center", fontsize=12.5,
                        fontweight="bold", zorder=6)

    def _caption(ax):
        ax.text(0.01, 0.97, "点＝基準の実在 v6 フルソング26曲の距離",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=11, color="0.35",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2))

    if dist <= ref_max * 1.6:
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
        _strip(ax)
        ax.set_xlim(0, max(ref_max, dist) * 1.10)
        _star(ax)
        _caption(ax)
        ax.set_xlabel("刻印距離（v6 のサインからの距離）", fontsize=12)
        ax.set_title(f"{stem} の刻印距離：基準26曲の分布の中での位置",
                     fontsize=13.5)
        fig.savefig(fname, bbox_inches="tight")
        plt.close(fig)
        return

    # far outside: broken x axis (reference strip | the track's star)
    left_hi = ref_max * 1.08
    half_span = max(1.0, dist * 0.07)
    fig, (a1, a2) = plt.subplots(
        1, 2, sharey=True, figsize=(9.5, 4.6), dpi=150,
        gridspec_kw={"width_ratios": [3.4, 1.0], "wspace": 0.07})
    _strip(a1)
    a1.set_xlim(0, left_hi)
    _caption(a1)
    a2.set_xlim(dist - half_span, dist + half_span)
    a2.set_ylim(-0.55, 1.60)
    _star(a2, above=True)
    a1.spines["right"].set_visible(False)
    a2.spines["left"].set_visible(False)
    a2.tick_params(labelleft=False)
    d = 0.015
    kw = dict(color="k", clip_on=False, lw=1.0)
    a1.plot((1 - d, 1 + d), (-d, d), transform=a1.transAxes, **kw)
    a1.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=a1.transAxes, **kw)
    a2.plot((-d, d), (-d, d), transform=a2.transAxes, **kw)
    a2.plot((-d, d), (1 - d, 1 + d), transform=a2.transAxes, **kw)
    fig.suptitle(f"{stem} の刻印距離：基準26曲の分布の中での位置\n"
                 f"（横軸は {left_hi:.1f} 〜 {dist - half_span:.1f} の区間を"
                 "省略しています）", fontsize=13)
    fig.supxlabel("刻印距離（v6 のサインからの距離）", fontsize=12)
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)

def make_plots(path, result, outdir, reference):
    """Write <name>_cepstrum.png (0-150 ms, 60/120 ms peaks marked),
    <name>_ladder.png (0-50 ms, rung positions marked when a fine ladder
    was detected) and <name>_distance.png (the track's imprint distance
    against the reference population's distances) for one measured file.
    The curves come from the same avg_spectrum/cepstrum/ratio_curve
    computation as the measurement. Caller must have confirmed matplotlib
    is importable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _setup_japanese_font(plt)
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]

    freqs, P, _ = avg_spectrum(path)
    q_ms, cep = cepstrum(freqs, P)
    ratio = ratio_curve(q_ms, cep)

    def _ylim(vals, headroom=0.16):
        lo = float(np.nanmin(vals))
        hi = float(np.nanmax(vals))
        span = (hi - lo) or 1.0
        return lo - 0.08 * span, hi + headroom * span

    # --- cepstrum overview, 0-150 ms ------------------------------------
    sel = (q_ms >= 0) & (q_ms <= 150.0)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    ax.plot(q_ms[sel], ratio[sel], lw=1.1, color="#3366aa")
    ax.axhline(1.0, color="0.55", lw=0.9, ls="--")
    for t in COARSE_TARGETS:
        idx = int(np.argmin(np.abs(q_ms - t)))
        val = float(ratio[idx])
        ax.axvline(t, color="#dd7722", lw=1.0, ls="--", alpha=0.85)
        ax.plot([q_ms[idx]], [val], "o", color="#dd7722", ms=6)
        ax.annotate(f"{t} ms：{val:.1f}倍", (q_ms[idx], val),
                    textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=13, color="#aa5500")
    ylo, yhi = _ylim(ratio[sel])
    ax.set_ylim(ylo, yhi)
    ax.text(148, 1.0 + 0.02 * (yhi - ylo), "1倍＝周囲と同水準",
            fontsize=10, color="0.35", ha="right", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2))
    ax.text(4, yhi - 0.03 * (yhi - ylo),
            "0 ms付近の鋭い山は原点成分\n（格子の山ではありません）",
            fontsize=9.5, color="0.4", va="top")
    ax.set_xlim(0, 150)
    ax.set_xlabel("ケフレンシー（繰り返しの間隔、ms）", fontsize=12)
    ax.set_ylabel("正規化した高さ（倍）", fontsize=12)
    ax.set_title(f"{stem} のケプストラム（正規化曲線、0〜150 ms）",
                 fontsize=14)
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(outdir, f"{stem}_cepstrum.png"),
                bbox_inches="tight")
    plt.close(fig)

    # --- fine detail, 0-50 ms --------------------------------------------
    sel2 = (q_ms >= 0) & (q_ms <= FINE_RANGE[1])
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    ax.plot(q_ms[sel2], ratio[sel2], lw=1.1, color="#3366aa")
    ax.axhline(PEAK_HEIGHT, color="#cc4444", lw=0.9, ls=":")
    ylo, yhi = _ylim(ratio[sel2], headroom=0.22)
    ax.set_ylim(ylo, yhi)
    ax.text(49.5, PEAK_HEIGHT + 0.02 * (yhi - ylo), "検出のしきい値（4倍）",
            fontsize=10, color="#cc4444", ha="right", va="bottom",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2))
    fl = result["fine_ladder"]
    base = fl["base_interval_ms"]
    if base is not None:
        for rung in fl["expected_rungs_ms"]:
            ax.axvline(rung, color="#228833", lw=1.0, alpha=0.55)
        ax.set_title(f"{stem} の細部（0〜50 ms）\n"
                     f"櫛の歯あり：基本間隔 {base:.3f} ms、"
                     f"完全度 {fl['completeness']:.2f}"
                     "（縦線＝予想される歯の位置）", fontsize=12.5)
    else:
        ax.set_title(f"{stem} の細部（0〜50 ms）\n"
                     "櫛の歯は検出されず（等間隔の歯の並びなし）",
                     fontsize=12.5)
    ax.set_xlim(0, FINE_RANGE[1])
    ax.set_xlabel("ケフレンシー（繰り返しの間隔、ms）", fontsize=12)
    ax.set_ylabel("正規化した高さ（倍）", fontsize=12)
    ax.grid(alpha=0.25)
    fig.savefig(os.path.join(outdir, f"{stem}_ladder.png"),
                bbox_inches="tight")
    plt.close(fig)

    # --- distance position against the reference population --------------
    sp = result["imprint_space"]
    _distance_plot(plt,
                   np.array(reference["reference_distances"], dtype=float),
                   sp["distance_to_imprint_signature"],
                   sp["percentile_in_real_v6"], stem, outdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="WAV file(s) to measure")
    ap.add_argument("--json", action="store_true",
                    help="print the full readings as JSON")
    ap.add_argument("--plot", metavar="OUTDIR", default=None,
                    help="also write <name>_cepstrum.png, "
                         "<name>_ladder.png and <name>_distance.png "
                         "per file into OUTDIR (needs matplotlib)")
    args = ap.parse_args()
    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("--plot needs matplotlib (pip install matplotlib); "
                  "continuing with measurements only.", file=sys.stderr)
            args.plot = None
    reference = load_reference()
    results = []
    for path in args.files:
        path = os.path.expanduser(path)
        if not os.path.exists(path):
            print(f"MISSING {path}", file=sys.stderr)
            results.append({"file": path, "error": "missing"})
            continue
        r = measure(path, reference)
        results.append(r)
        if args.plot:
            make_plots(path, r, args.plot, reference)
        if not args.json:
            cg = r["coarse_grid"]
            fl = r["fine_ladder"]
            sp = r["imprint_space"]
            base = fl["base_interval_ms"]
            print(f"{os.path.basename(path)}")
            print(f"  windows (2^17 samples each): {r['windows']}")
            print(f"  coarse grid: 60 ms = {cg['60ms']['ratio_normalized']:.2f}x, "
                  f"120 ms = {cg['120ms']['ratio_normalized']:.2f}x")
            print(f"  fine ladder: base interval = "
                  f"{('%.3f ms' % base) if base is not None else 'not detected'}, "
                  f"completeness = "
                  f"{('%.2f' % fl['completeness']) if fl['completeness'] is not None else '-'}")
            print(f"  band energy share (4-17 kHz): "
                  f"{r['band_energy']['share_percent']:.4f}%")
            print(f"  imprint distance to the v6 signature: "
                  f"{sp['distance_to_imprint_signature']:.2f} "
                  f"(percentile {sp['percentile_in_real_v6']:.0f} in real v6, "
                  f"{'inside' if sp['inside_real_v6_distribution'] else 'outside'} "
                  f"the reference range)")
    if args.json:
        print(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
