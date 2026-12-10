"""
Build network_profiles.yaml from the real CGReplay runs (Mininet, 2-10 Mbit).
Supports FIX F6 (network), F13 (frame clock) and F14 (packet size) of the
rtp_video_packetizer.py fix log.

For each <game>/<bw>Mbit_<game> folder it reads:
  logs copy/srv_QoEMetrics.csv  -> per-frame DL delay (received_time - send_time):
                                   min -> fixed_delay_ms, mean -> target_mean_delay_ms,
                                   std -> target_std_delay_ms
                                   bitrate column -> encoder_bitrate_kbps (mean)
  config.yaml                   -> fps (nominal)
  output.pcap (real replay)     -> frame clock: quantiles of the RTP timestamp
                                   steps of the video flow (sender-side frame
                                   pacing, ms) -> frame_interval_q_ms, mean_fps;
                                   largest RTP payload -> rtp_max_payload
and adds one generic profile per bandwidth (average of the games).

Default input: ../acm_tomm_experiments/reference_vs_real (main-branch layout):
    python3 calibrate_profiles.py
"""

from pathlib import Path
import argparse
import math
import statistics as st

import numpy as np
import pandas as pd
import yaml

PROBS = [i / 100 for i in range(100)] + [0.995, 0.999, 0.9999, 1.0]

GAMES = ("Fortnite", "Forza", "Kombat")
BANDWIDTHS = (2, 4, 6, 8, 10)

DEFAULTS = dict(
    # RTP payload size used for packetization. 1200 B is the common choice for
    # video over RTP (fits typical MTUs / tunnels; WebRTC uses ~1200). The real
    # CGReplay replays use 1388 B (rtp_max_payload, kept per profile for reference);
    # set max_payload_size in a profile to override.
    max_payload_size=1200,
    jitter_tau_ms=10.0,
    queue_limit_ms=200.0,
    distributed_delay_ms=0.0,
    jitter_ms=5.0,  # starting point; calibrated against target_std_delay_ms
)


def run_stats(run_dir):
    run_dir = Path(run_dir)
    qoe = run_dir / "logs copy" / "srv_QoEMetrics.csv"
    if not qoe.exists():
        qoe = run_dir / "logs" / "srv_QoEMetrics.csv"
    if not qoe.exists():
        return None
    d = pd.read_csv(qoe)
    d.columns = [c.strip() for c in d.columns]
    delay = (d["received_time"] - d["send_time"]) * 1e3
    bitrate = pd.to_numeric(d["bitrate"], errors="coerce").dropna()
    fps = 30
    cfg = run_dir / "config.yaml"
    if cfg.exists():
        fps = (yaml.safe_load(cfg.read_text()) or {}).get("encoding", {}).get("fps", 30)
    out = dict(min=float(delay.min()), mean=float(delay.mean()), std=float(delay.std()),
               n=int(len(delay)), bitrate=float(bitrate.mean()), fps=int(fps))
    pcap = run_dir / "output.pcap"
    if pcap.exists():
        out.update(pcap_clock(pcap))
    return out


def pcap_clock(pcap):
    """Sender frame clock and max RTP payload from a real replay PCAP."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scapy.all import rdpcap, IP, UDP
    from impair_pcap import find_video_flow, _rtp_fields
    pk = rdpcap(str(pcap))
    flow = find_video_flow(pk)
    ts, plen = [], []
    for p in pk:
        if IP in p and UDP in p and (p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport) == flow:
            f = _rtp_fields(p[UDP].payload)
            if f:
                ts.append(f[2]); plen.append(len(bytes(p[UDP].payload)) - 12)
    u = np.unique(np.array(ts, dtype=np.int64))  # one entry per frame (no wrap in these traces)
    steps = np.diff(u) / 90.0  # ms
    steps = steps[steps > 0]
    q = [round(float(np.quantile(steps, pr)), 3) for pr in PROBS]
    return dict(frame_interval_q_ms=q, mean_fps=round(1000.0 / float(steps.mean()), 2),
                rtp_max_payload=int(max(plen)), frames=int(len(u)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tomm-dir", default=str(Path(__file__).resolve().parent.parent
                                             / "acm_tomm_experiments" / "reference_vs_real"),
                   help="Path to acm_tomm_experiments/reference_vs_real")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "network_profiles.yaml"))
    args = p.parse_args()

    profiles, per_bw = {}, {bw: [] for bw in BANDWIDTHS}
    for g in GAMES:
        for bw in BANDWIDTHS:
            s = run_stats(Path(args.tomm_dir) / g / f"{bw}Mbit_{g}")
            if s is None:
                print(f"missing: {g} {bw}Mbit")
                continue
            per_bw[bw].append(s)
            profiles[f"{g}_{bw}Mbit"] = dict(
                bandwidth_mbps=float(bw),
                fixed_delay_ms=round(max(s["min"], 0.0), 3),
                target_mean_delay_ms=round(s["mean"], 3),
                target_std_delay_ms=round(s["std"], 3),
                encoder_bitrate_kbps=round(s["bitrate"]),
                fps=s["fps"],
                source=f"reference_vs_real/{g}/{bw}Mbit_{g} (n={s['n']} frames)",
            )
            if "frame_interval_q_ms" in s:
                profiles[f"{g}_{bw}Mbit"].update(
                    mean_fps=s["mean_fps"], rtp_max_payload=s["rtp_max_payload"],
                    frame_interval_q_ms=s["frame_interval_q_ms"])
            print(f"{g:8s} {bw:2d}Mbit: delay min/mean/std = {s['min']:.2f}/{s['mean']:.2f}/{s['std']:.2f} ms, "
                  f"bitrate {s['bitrate']:.0f} kbps, frame clock {s.get('mean_fps', '-')} fps, "
                  f"RTP payload {s.get('rtp_max_payload', '-')} B")

    for bw, rows in per_bw.items():
        if not rows:
            continue
        profiles[f"{bw}Mbit"] = dict(
            bandwidth_mbps=float(bw),
            fixed_delay_ms=round(st.median(r["min"] for r in rows), 3),
            target_mean_delay_ms=round(st.mean(r["mean"] for r in rows), 3),
            target_std_delay_ms=round(st.mean(r["std"] for r in rows), 3),
            encoder_bitrate_kbps=round(st.mean(r["bitrate"] for r in rows)),
            fps=rows[0]["fps"],
            source=f"mean of {len(rows)} games at {bw}Mbit",
        )
        clk = [r for r in rows if "frame_interval_q_ms" in r]
        if clk:
            profiles[f"{bw}Mbit"].update(
                mean_fps=round(st.mean(r["mean_fps"] for r in clk), 2),
                rtp_max_payload=max(r["rtp_max_payload"] for r in clk),
                frame_interval_q_ms=[round(st.mean(v), 3) for v in zip(*(r["frame_interval_q_ms"] for r in clk))])

    header = (
        "# Network profiles for rtp_video_packetizer.py --profile <name>\n"
        "# Generated by calibrate_profiles.py from the real CGReplay runs; edit freely.\n"
        "# max_payload_size: RTP payload size used for packetization (default 1200 B, common\n"
        "# for video over RTP). rtp_max_payload: what the real CGReplay replay used (info only).\n"
        "# frame_interval_q_ms / mean_fps: frame pacing of the real replay (--frame-clock profile).\n"
        "# fixed_delay_ms: constant part (3-1). distributed part + jitter are calibrated so the\n"
        "# synthetic per-frame DL delay matches target_mean/std_delay_ms. Remove the targets to\n"
        "# use distributed_delay_ms / jitter_ms as given.\n"
    )
    with open(args.out, "w") as fh:
        fh.write(header)
        yaml.safe_dump({"defaults": DEFAULTS, "profiles": profiles}, fh, sort_keys=False,
                       width=250, default_flow_style=None)
    print(f"Wrote {len(profiles)} profiles to {args.out}")


if __name__ == "__main__":
    main()
