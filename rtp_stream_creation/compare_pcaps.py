"""
Compare a real (CGReplay replay) and a synthetic PCAP, optionally under matched
jitter / random loss (robustness experiment, as in the TOMM online appendix).

Metrics, computed on the RTP video flow of each PCAP (found automatically):
  IPG_i  = t_i - t_{i-1}             inter-packet gap (capture times)
  J_i    = |IPG_i - IPG_{i-1}|        packet-arrival variation
  IFG_f  = T_f - T_{f-1}              inter-frame gap; T_f = arrival of the last
                                      packet of RTP frame f (frames = RTP timestamps)
  IPG WD  Wasserstein distance between the real and synthetic IPG distributions (ms)
  Jitter error  |mean(J_real) - mean(J_synth)| (ms)
  IFG WD  Wasserstein distance between the IFG distributions (ms)
  Incomplete frames  N_incomplete / N_total, per trace (%): a frame is
                     incomplete if at least one of its packets was removed

Two modes:

  1) one pair, no impairment
     python3 compare_pcaps.py pair REAL.pcap SYNTH.pcap

  2) robustness experiment: each condition is applied with impair_pcap.py to
     BOTH traces with the same seed, repeated over --seeds; mean +- std
     python3 compare_pcaps.py robustness --real REAL.pcap --synth SYNTH.pcap --out results/
     python3 compare_pcaps.py robustness --game Kombat --bw 4Mbit --out results/
     python3 compare_pcaps.py robustness --all --out results/

   Default conditions: baseline, jitter 5 ms, jitter 10 ms, loss 0.5 %, 1 %, 2 %.
   Change them with e.g. --conditions baseline jitter:5 jitter:10 loss:1 loss:2:jitter:5
"""

from pathlib import Path
import argparse
import csv
import statistics as st
import struct
import sys

import numpy as np
from scapy.all import rdpcap, IP, UDP

sys.path.insert(0, str(Path(__file__).resolve().parent))
from impair_pcap import impair, find_video_flow, _rtp_fields  # noqa: E402

BASE_PATH = Path(__file__).resolve().parent
REPO_ROOT = BASE_PATH.parent
GAMES = ["Fortnite", "Forza", "Kombat"]
BANDWIDTHS = ["2Mbit", "4Mbit", "6Mbit", "8Mbit", "10Mbit"]
DEFAULT_CONDITIONS = ["baseline", "jitter:5", "jitter:10", "loss:0.5", "loss:1", "loss:2"]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def wasserstein(a, b):
    """1-D Wasserstein-1 distance (same as scipy.stats.wasserstein_distance)."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.sort(np.concatenate([a, b]))
    d = np.diff(allv)
    ca = np.searchsorted(a, allv[:-1], side="right") / len(a)
    cb = np.searchsorted(b, allv[:-1], side="right") / len(b)
    return float(np.sum(np.abs(ca - cb) * d))


def video_series(packets, flow=None):
    """
    Capture times, RTP seq/ts/marker of the video flow, in capture order.
    Returns dict(t, seq, ts, marker).
    """
    flow = flow or find_video_flow(packets)
    t, seq, ts, mk = [], [], [], []
    for p in sorted(packets, key=lambda p: float(p.time)):
        if IP in p and UDP in p and (p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport) == flow:
            f = _rtp_fields(p[UDP].payload)
            if f:
                t.append(float(p.time)); seq.append(f[1]); ts.append(f[2]); mk.append(f[3])
    return dict(t=np.array(t), seq=np.array(seq), ts=np.array(ts), marker=np.array(mk), flow=flow)


def _unwrap(x, mod):
    x = np.asarray(x, dtype=np.int64)
    if len(x) == 0:
        return x
    d = np.diff(x)
    d = np.where(d < -mod // 2, d + mod, np.where(d > mod // 2, d - mod, d))
    return np.concatenate([[x[0]], x[0] + np.cumsum(d)])


def trace_metrics(packets, removed_frames=None):
    """
    IPG, J, IFG arrays (ms) and incomplete-frame ratio for one trace.
    removed_frames: set of RTP timestamps that lost packets (exact, from the
    impairment step); if None, estimated from RTP sequence gaps.
    """
    v = video_series(packets)
    t = v["t"]
    ipg = np.diff(t) * 1e3
    jit = np.abs(np.diff(ipg))

    # frames in RTP order (first appearance), T_f = last packet arrival
    ts_u = _unwrap(v["ts"], 2 ** 32)
    order, last, first_seen = [], {}, {}
    for i, x in enumerate(ts_u):
        if x not in first_seen:
            first_seen[x] = i
            order.append(x)
        last[x] = t[i]
    order.sort()
    T = np.array([last[x] for x in order])
    ifg = np.diff(T) * 1e3

    if removed_frames is not None:
        raw_order = {int(x) % 2 ** 32 for x in order}
        n_total = len(raw_order | set(removed_frames))
        n_inc = len(set(removed_frames))
    else:
        seq_u = _unwrap(v["seq"], 2 ** 16)
        groups = {}
        for s, x, m in zip(seq_u, ts_u, v["marker"]):
            g = groups.setdefault(x, [s, s, 0, 0])
            g[0] = min(g[0], s); g[1] = max(g[1], s); g[2] += 1; g[3] |= int(m)
        # A seq gap before a frame belongs to that frame only if the previous
        # frame ended cleanly (its marker packet arrived); otherwise the gap is
        # the previous frame's lost tail, already counted there.
        n_total, n_inc, prev_max, prev_marker = len(order), 0, None, True
        for x in order:
            lo, hi, n, m = groups[x]
            gap_before = prev_max is not None and lo != prev_max + 1 and prev_marker
            if (hi - lo + 1) != n or not m or gap_before:
                n_inc += 1
            prev_max, prev_marker = hi, bool(m)
    return dict(ipg=ipg, jit=jit, ifg=ifg, frames=n_total, incomplete=n_inc,
                incomplete_pct=100.0 * n_inc / n_total if n_total else 0.0,
                packets=len(t), duration_s=float(t[-1] - t[0]) if len(t) > 1 else 0.0)


def compare(real_m, synth_m):
    return dict(
        ipg_wd_ms=wasserstein(real_m["ipg"], synth_m["ipg"]),
        jitter_err_ms=abs(float(np.mean(real_m["jit"])) - float(np.mean(synth_m["jit"]))),
        ifg_wd_ms=wasserstein(real_m["ifg"], synth_m["ifg"]),
        real_incomplete_pct=real_m["incomplete_pct"],
        synth_incomplete_pct=synth_m["incomplete_pct"],
    )


# --------------------------------------------------------------------------
# Impairment + robustness experiment
# --------------------------------------------------------------------------

def parse_condition(c):
    """'baseline' | 'jitter:5' | 'loss:1' | 'loss:1:jitter:5' -> (label, loss_pct, jitter_ms)."""
    if c == "baseline":
        return "Baseline", 0.0, 0.0
    parts = c.split(":")
    loss = jit = 0.0
    for k, val in zip(parts[0::2], parts[1::2]):
        if k == "loss":
            loss = float(val)
        elif k == "jitter":
            jit = float(val)
        else:
            raise ValueError(f"Unknown condition key '{k}' in '{c}'")
    label = " + ".join(x for x in [f"Jitter {jit:g} ms" if jit else "", f"Loss {loss:g}%" if loss else ""] if x)
    return label, loss, jit


def _removed_frames(original, impaired_stats_flow, kept):
    """RTP timestamps of video frames that lost at least one packet."""
    flow = tuple(impaired_stats_flow)
    def tss(pk):
        out = []
        for p in pk:
            if IP in p and UDP in p and (p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport) == flow:
                f = _rtp_fields(p[UDP].payload)
                if f:
                    out.append((f[0], f[1], f[2]))
        return out
    before = tss(original)
    after = set(tss(kept))
    return {ts for (ssrc, seq, ts) in before if (ssrc, seq, ts) not in after}


def run_condition(real_pk, synth_pk, loss, jit, seed, apply="all", keep_dir=None, tag=""):
    res = {}
    mets = {}
    for name, pk in (("real", real_pk), ("synth", synth_pk)):
        if loss == 0 and jit == 0:
            mets[name] = trace_metrics(pk, removed_frames=set())
            continue
        out, stats = impair(pk, loss_pct=loss, jitter_ms=jit, apply=apply, seed=seed)
        removed = _removed_frames(pk, stats["video_flow"], out) if loss > 0 else set()
        mets[name] = trace_metrics(out, removed_frames=removed)
        if keep_dir:
            from scapy.all import wrpcap
            Path(keep_dir).mkdir(parents=True, exist_ok=True)
            wrpcap(str(Path(keep_dir) / f"{name}_{tag}_seed{seed}.pcap"), out, nano=True)
    res.update(compare(mets["real"], mets["synth"]))
    return res


def robustness(real_pcap, synth_pcap, conditions, seeds, out_dir, name, apply="all", keep_pcaps=False):
    real_pk, synth_pk = rdpcap(str(real_pcap)), rdpcap(str(synth_pcap))
    out_dir = Path(out_dir) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, table = [], []
    for c in conditions:
        label, loss, jit = parse_condition(c)
        reps = [1] if (loss == 0 and jit == 0) else list(range(1, seeds + 1))
        results = []
        for seed in reps:
            r = run_condition(real_pk, synth_pk, loss, jit, seed, apply,
                              keep_dir=(out_dir / "pcaps") if keep_pcaps else None,
                              tag=c.replace(":", ""))
            r.update(condition=label, seed=seed)
            rows.append(r)
            results.append(r)
        agg = dict(condition=label, n=len(results))
        for k in ("ipg_wd_ms", "jitter_err_ms", "ifg_wd_ms", "real_incomplete_pct", "synth_incomplete_pct"):
            vals = [r[k] for r in results]
            agg[k] = st.mean(vals)
            agg[k + "_std"] = st.stdev(vals) if len(vals) > 1 else 0.0
        table.append(agg)
    for r in rows:
        r["pair"] = name

    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pair", "condition", "seed", "ipg_wd_ms", "jitter_err_ms",
                                           "ifg_wd_ms", "real_incomplete_pct", "synth_incomplete_pct"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    md = markdown_table(table, real_pcap, synth_pcap, seeds, apply)
    (out_dir / "table.md").write_text(md)
    print(md)
    return rows


def summary(all_rows, conditions, out_dir, n_pairs, seeds, apply):
    """One table over all pairs: mean +- std over every (pair, seed) row."""
    table = []
    for c in conditions:
        label = parse_condition(c)[0]
        rs = [r for r in all_rows if r["condition"] == label]
        if not rs:
            continue
        agg = dict(condition=label, n=len(rs))
        for k in ("ipg_wd_ms", "jitter_err_ms", "ifg_wd_ms", "real_incomplete_pct", "synth_incomplete_pct"):
            vals = [r[k] for r in rs]
            agg[k] = st.mean(vals)
            agg[k + "_std"] = st.stdev(vals) if len(vals) > 1 else 0.0
        table.append(agg)
    md = markdown_table(table, f"{n_pairs} real replays", f"{n_pairs} synthetic PCAPs", seeds, apply)
    md = md.replace(f"impaired conditions are mean ± std over {seeds} seeds.",
                    f"Baseline: mean ± std over the {n_pairs} pairs; impaired: over {n_pairs} pairs x {seeds} seeds.")
    (Path(out_dir) / "summary.md").write_text(md)
    print("\n### Summary over all pairs\n" + md)


def markdown_table(table, real_pcap, synth_pcap, seeds, apply):
    def pm(a, k, d=3):
        return f"{a[k]:.{d}f}" if a["n"] == 1 else f"{a[k]:.{d}f} ± {a[k + '_std']:.{d}f}"
    lines = [
        f"Real: `{real_pcap}`  ",
        f"Synthetic: `{synth_pcap}`  ",
        f"Impairments applied to: {apply}; impaired conditions are mean ± std over {seeds} seeds.",
        "",
        "| Condition | IPG WD (ms) | Jitter error (ms) | IFG WD (ms) | Incomplete frames: real/synthetic (%) |",
        "|---|---|---|---|---|",
    ]
    for a in table:
        lines.append(f"| {a['condition']} | {pm(a, 'ipg_wd_ms')} | {pm(a, 'jitter_err_ms')} | "
                     f"{pm(a, 'ifg_wd_ms', 2)} | {a['real_incomplete_pct']:.2f} / {a['synth_incomplete_pct']:.2f} |")
    return "\n".join(lines) + "\n"


def default_pair(game, bw, synth_dir=None):
    real = REPO_ROOT / "acm_tomm_experiments" / "reference_vs_real" / game / f"{bw}_{game}" / "output.pcap"
    synth = Path(synth_dir or BASE_PATH / "result_pcaps") / f"{game}_{bw}_rtp_stream.pcap"
    return real, synth


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("pair", help="Compare two PCAPs, no impairment")
    a.add_argument("real")
    a.add_argument("synth")

    b = sub.add_parser("robustness", help="Matched jitter/loss experiment")
    b.add_argument("--real", help="Real replayed PCAP")
    b.add_argument("--synth", help="Synthetic PCAP")
    b.add_argument("--game", choices=GAMES)
    b.add_argument("--bw", choices=BANDWIDTHS)
    b.add_argument("--all", action="store_true", help="All games x bandwidths (main layout)")
    b.add_argument("--synth-dir", help="Folder with <game>_<bw>_rtp_stream.pcap (default: result_pcaps/)")
    b.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    b.add_argument("--seeds", type=int, default=3)
    b.add_argument("--apply", choices=["all", "dl", "ul", "video"], default="all")
    b.add_argument("--keep-pcaps", action="store_true", help="Also save every impaired PCAP")
    b.add_argument("--out", default="robustness_results")
    args = p.parse_args()

    if args.cmd == "pair":
        rm, sm = trace_metrics(rdpcap(args.real)), trace_metrics(rdpcap(args.synth))
        c = compare(rm, sm)
        for name, m in (("real", rm), ("synth", sm)):
            print(f"{name:5s}: {m['packets']} video pkts, {m['frames']} frames over {m['duration_s']:.1f} s; "
                  f"IPG p50 {np.median(m['ipg']):.3f} ms, IFG p50 {np.median(m['ifg']):.2f} ms, "
                  f"mean J {np.mean(m['jit']):.3f} ms, incomplete {m['incomplete_pct']:.2f}%")
        print(f"IPG WD {c['ipg_wd_ms']:.3f} ms | jitter error {c['jitter_err_ms']:.3f} ms | "
              f"IFG WD {c['ifg_wd_ms']:.2f} ms")
        return

    pairs = []
    if args.real and args.synth:
        pairs.append((Path(args.real), Path(args.synth), Path(args.synth).stem))
    elif args.all or (args.game and args.bw):
        games = GAMES if args.all else [args.game]
        bws = BANDWIDTHS if args.all else [args.bw]
        for g in games:
            for bw in bws:
                r, s = default_pair(g, bw, args.synth_dir)
                pairs.append((r, s, f"{g}_{bw}"))
    else:
        p.error("give --real and --synth, or --game and --bw, or --all")

    all_rows, done = [], 0
    for r, s, name in pairs:
        for f in (r, s):
            if not f.exists():
                print(f"Missing {f}; skipping {name}")
                break
        else:
            print(f"\n### {name}")
            all_rows += robustness(r, s, args.conditions, args.seeds, args.out, name, args.apply,
                                   args.keep_pcaps)
            done += 1
    if done > 1:
        summary(all_rows, args.conditions, args.out, done, args.seeds, args.apply)


if __name__ == "__main__":
    main()
