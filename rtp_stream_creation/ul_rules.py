"""
Rule-based uplink (UL) model for CGSynth (item 1 of the fix plan).

FIX F11 (see rtp_video_packetizer.py fix log).
Why rules and not a learned IPI model: in the real traces the UL is not a
stream. It is a few independent clocked processes (input channel, heartbeat,
RTCP, STUN), and the gap from the last DL frame to a UL packet is close to
uniform over one frame interval, i.e. UL timing is barely coupled to DL packets.
A GRU on the merged UL IPI sequence (or on the DL->UL gap alone) mostly learns
noise; per-class rules reproduce the traces directly.

Identification (fit): UL = packets whose 5-tuple is the reverse of the DL video
flow (FlowSync's UL_only CSVs are already filtered that way). Each UL packet
is put in a class: protocol (DTLS, RTCP, STUN) or UDP:<dst port>.

Rules (generate), per game:
  R1 background classes: each class is a renewal process whose IPIs and sizes
     are drawn from that class's empirical quantiles (101 points), with a random
     initial phase. Periodic classes (heartbeat 50 ms / 62.5 ms) come out
     periodic because their IPI quantiles are narrow.
  R2 commands (CGReplay sync file): a command of frame f is sent at
     arrival(last packet of frame f at the gamer) + phase * frame_interval,
     where phase is drawn from the real distribution of
     (UL time - last DL frame end) / (next frame end - last frame end) of the
     input class. This is the DL->UL relation, kept causal (after the gamer
     sees the frame).
  R3 command_mode 'extra' (default; command latency first): commands are
     standalone packets at their R2 time, on top of the unchanged background.
     command_mode 'carry': the input channel is a clock, so a
     command rides on the first input-class tick at or after its R2 time (the
     tick becomes the command packet; at most one command per tick). If no
     free tick comes within max_wait (default one frame interval), the command
     goes standalone at its R2 time, so command latency stays bounded.
     Input-class rate and periodicity stay as in the real trace.

    python3 ul_rules.py fit --flowsync-dir <FlowSync> [--out ul_rules.yaml]
"""

from pathlib import Path
import argparse
import bisect
import math
import os
import random

import yaml

RULES_FILE = Path(__file__).resolve().parent / "ul_rules.yaml"
GAMES = ("Forza", "Kombat", "Fortnite")
L2L4_BYTES = 14 + 20 + 8  # Ethernet + IPv4 + UDP
# Quantile probabilities: 1% steps, denser in the tail so rare long gaps
# (a uniform 101-point grid interpolated up to one 3.3 s idle gap made the
# synthetic DTLS input class run at 40% of the real rate)
# (e.g. one 3.3 s idle period) do not inflate the mean IPI when interpolating.
PROBS = [i / 100 for i in range(100)] + [0.995, 0.999, 0.9999, 1.0]
MIN_SHARE = 0.003


# --------------------------------------------------------------------------
# Quantile helpers
# --------------------------------------------------------------------------

def quantiles(values, probs=PROBS):
    v = sorted(values)
    if not v:
        return []
    out = []
    for p in probs:
        pos = p * (len(v) - 1)
        lo = int(math.floor(pos)); hi = min(lo + 1, len(v) - 1)
        out.append(float(v[lo] + (v[hi] - v[lo]) * (pos - lo)))
    return out


def sample_q(q, rng, probs=PROBS):
    """Inverse-CDF sample from quantiles q at probabilities probs (linear)."""
    if len(q) == 1:
        return q[0]
    if len(q) != len(probs):  # uniform grid (older files)
        probs = [i / (len(q) - 1) for i in range(len(q))]
    u = rng.random()
    i = bisect.bisect_right(probs, u) - 1
    i = min(max(i, 0), len(q) - 2)
    w = (u - probs[i]) / (probs[i + 1] - probs[i])
    return q[i] + (q[i + 1] - q[i]) * w


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------

def _read_dl_frame_ends(dl_csv):
    import pandas as pd
    dl = pd.read_csv(dl_csv)
    dl["ssrc"] = dl.Info.str.extract(r"SSRC=(0x[0-9A-Fa-f]+)")
    dl["ts"] = dl.Info.str.extract(r"Time=(\d+)").astype(float)
    v = dl[dl.ssrc == dl.ssrc.value_counts().index[0]].reset_index(drop=True)
    t = v.Time.values
    new = [True] + [a != b for a, b in zip(v.ts.values[1:], v.ts.values[:-1])]
    starts = [i for i, n in enumerate(new) if n]
    ends = [s - 1 for s in starts[1:]] + [len(v) - 1]
    frame_end = [float(t[i]) for i in ends]
    frame_start = [float(t[i]) for i in starts]
    gaps = sorted(b - a for a, b in zip(frame_start[:-1], frame_start[1:]))
    return frame_end, gaps[len(gaps) // 2]


def fit_game(flowsync_dir, game):
    import pandas as pd
    base = Path(flowsync_dir) / "data" / "extracted_csv"
    ul = pd.read_csv(base / f"DS_{game}_UL_only.csv")
    frame_end, frame_interval = _read_dl_frame_ends(base / f"DS_{game}_DL_only.csv")

    dport = ul.Info.str.extract(r"→ (\d+)")[0]
    ul["cls"] = [f"UDP:{p}" if proto == "UDP" else proto
                 for proto, p in zip(ul.Protocol, dport.fillna("?"))]
    dur = float(ul.Time.iloc[-1] - ul.Time.iloc[0])

    classes = []
    for name, d in ul.groupby("cls"):
        if len(d) < MIN_SHARE * len(ul):
            continue
        t = d.Time.values
        ipi = [float(b - a) * 1e3 for a, b in zip(t[:-1], t[1:])]
        med = sorted(ipi)[len(ipi) // 2]
        near = [x - med for x in ipi if abs(x - med) <= 0.2 * med]
        mad = sorted(abs(x) for x in near)[len(near) // 2] if near else 0.0
        proto, _, port = name.partition(":")
        classes.append(dict(
            name=name, proto=proto, dst_port=int(port) if port.isdigit() else None,
            count=int(len(d)), share=round(len(d) / len(ul), 4),
            rate_per_s=round(len(d) / dur, 3),
            period_ms=round(med, 3), jitter_ms=round(1.4826 * mad, 3),
            ipi_q_ms=[round(x, 4) for x in quantiles(ipi)],
            size_q=[round(x, 1) for x in quantiles(d.Length.astype(float).tolist())],
        ))
    classes.sort(key=lambda c: -c["count"])
    for i, c in enumerate(classes):
        c["role"] = "input" if i == 0 else "background"

    # R2: phase of the input-class packets inside the DL frame interval
    inp = ul[ul.cls == classes[0]["name"]].Time.values
    gaps_ms, phase = [], []
    for u in inp:
        k = bisect.bisect_right(frame_end, u) - 1
        if k < 0 or k + 1 >= len(frame_end):
            continue
        g = u - frame_end[k]
        gaps_ms.append(g * 1e3)
        # position inside this frame's actual interval (frame rates vary; normalising
        # by the median interval clipped 18% of Kombat phases at 1.0)
        phase.append(g / max(frame_end[k + 1] - frame_end[k], 1e-6))

    return dict(
        game=game, duration_s=round(dur, 1), ul_packets=int(len(ul)),
        real_frame_interval_ms=round(frame_interval * 1e3, 3),
        quantile_probs=PROBS,
        command_gap_ms_q=[round(x, 4) for x in quantiles(gaps_ms)],
        command_phase_q=[round(x, 5) for x in quantiles(phase)],
        classes=classes,
        source=f"FlowSync data/extracted_csv/DS_{game}_{{UL,DL}}_only.csv",
    )


def fit(flowsync_dir, out=RULES_FILE):
    rules = {}
    for g in GAMES:
        r = fit_game(flowsync_dir, g)
        rules[g] = r
        print(f"{g}: {r['ul_packets']} UL pkts, frame interval {r['real_frame_interval_ms']} ms, "
              f"command gap p50 {r['command_gap_ms_q'][50]:.2f} ms")
        for c in r["classes"]:
            print(f"   {c['name']:12s} {c['role']:10s} {c['rate_per_s']:7.2f}/s  period {c['period_ms']:8.2f} ms"
                  f"  jitter {c['jitter_ms']:6.2f} ms  size p50 {c['size_q'][50]:.0f} B")
    with open(out, "w") as fh:
        fh.write("# UL rules fitted by ul_rules.py from the real FlowSync traces. See ul_rules.py.\n")
        yaml.safe_dump(rules, fh, sort_keys=False, width=250, default_flow_style=None)
    print(f"Wrote {out}")


def load_rules(path=RULES_FILE):
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


# --------------------------------------------------------------------------
# Generate
# --------------------------------------------------------------------------

def _payload(proto, n, rng, seqno):
    n = max(n, 1)
    body = os.urandom(n) if n > 0 else b""
    if proto.startswith("DTLS") and n >= 13:
        hdr = bytes([0x17, 0xFE, 0xFD, 0x00, 0x01]) + seqno.to_bytes(6, "big") + (n - 13).to_bytes(2, "big")
        return hdr + body[13:]
    if proto == "RTCP" and n >= 8:
        words = n // 4 - 1
        return bytes([0x81, 201]) + words.to_bytes(2, "big") + (0x0BADC0DE).to_bytes(4, "big") + body[8:n - n % 4] \
            + body[:n % 4]
    if proto == "STUN" and n >= 20:
        return (1).to_bytes(2, "big") + (n - 20).to_bytes(2, "big") + (0x2112A442).to_bytes(4, "big") + body[8:]
    # FIX F15: opaque UDP: clear the top two bits so it never parses as RTP v2
    # (keeps RTP-only tools such as rtp_video_extractor.py from picking it up)
    return bytes([body[0] & 0x3F]) + body[1:]


def _renewal(cls, t_end, rng, probs=PROBS):
    """Event times in [0, t_end) for one class (renewal process, random phase)."""
    q = cls["ipi_q_ms"]
    t = rng.random() * sample_q(q, rng, probs) / 1e3
    out = []
    while t < t_end:
        out.append(t)
        t += max(sample_q(q, rng, probs), 1e-3) / 1e3
    return out


def _command_rec(t, cmd, f, net):
    return dict(direction="UL", kind="rtp", cls="command", t=t, ssrc=None, pt=None, seq=0,
                rtp_ts=int(t * 90000) & 0xFFFFFFFF, marker=1, payload=cmd.encode(),
                frame_id=f, sport=net["user_cmd_port"], dport=net["server_cmd_port"])


def generate_ul(rules_game, dl_records, commands, fps, rng, net, background=True,
                command_mode="extra", max_wait_s=None):
    """
    Build UL records.
      dl_records: DL records with 'arrival' (or 't'), 'frame_id', 'dropped'
      commands:   {frame_id: [encrypted_command, ...]}
      net:        dict with user/server command ports
    Returns (records, info).
    """
    probs = rules_game.get("quantile_probs", PROBS)
    frame_interval = 1.0 / fps
    if max_wait_s is None:
        max_wait_s = frame_interval
    seen, first_send = {}, {}
    for r in dl_records:
        f = r["frame_id"]
        first_send[f] = min(first_send.get(f, r["t"]), r["t"])
        if not r.get("dropped"):
            a = r.get("arrival")
            a = r["t"] if a is None else a
            seen[f] = max(seen.get(f, -math.inf), a)
    t_end = max(seen.values()) if seen else 0.0

    # R2: intended command times (after the gamer has the frame)
    intended = []
    for f in sorted(commands):
        if f not in first_send:
            continue
        base = seen.get(f, first_send[f] + frame_interval)
        for cmd in commands[f]:
            intended.append((base + sample_q(rules_game["command_phase_q"], rng, probs) * frame_interval,
                             cmd, f))
    intended.sort(key=lambda x: x[0])

    info = dict(commands=len(intended), command_mode=command_mode, classes={},
                command_rate_per_s=len(intended) / t_end if t_end > 0 else 0.0)
    recs = []
    input_ticks = None
    for i, c in enumerate(rules_game["classes"]):
        if not background and not (c["role"] == "input" and command_mode == "carry"):
            continue
        times = _renewal(c, t_end, rng, probs)
        if c["role"] == "input" and command_mode == "carry":
            input_ticks = (i, c, times)
            continue
        recs += _class_recs(i, c, times, rng, net)
        info["classes"][c["name"]] = dict(packets=len(times))

    if command_mode == "carry" and input_ticks is not None:
        i, c, ticks = input_ticks
        used = [False] * len(ticks)
        j, waits, standalone = 0, [], 0
        for t_cmd, cmd, f in intended:
            k = bisect.bisect_left(ticks, t_cmd, lo=0)
            k = max(k, j) if j < len(ticks) and ticks[j] >= t_cmd else k
            while k < len(ticks) and used[k]:
                k += 1
            if k < len(ticks) and ticks[k] - t_cmd <= max_wait_s:
                used[k] = True
                recs.append(_command_rec(ticks[k], cmd, f, net))
                waits.append(ticks[k] - t_cmd)
                j = k + 1
            else:
                recs.append(_command_rec(t_cmd, cmd, f, net))
                waits.append(0.0)
                standalone += 1
        free = [t for t, u in zip(ticks, used) if not u]
        if background:
            recs += _class_recs(i, c, free, rng, net)
        info["classes"][c["name"]] = dict(packets=len(free), carried_commands=sum(used))
        info["standalone_commands"] = standalone
        if waits:
            info["mean_command_wait_ms"] = 1e3 * sum(waits) / len(waits)
    else:
        recs += [_command_rec(t, cmd, f, net) for t, cmd, f in intended]

    recs.sort(key=lambda r: r["t"])
    return recs, info


def _class_recs(i, c, times, rng, net):
    sport = 50000 + i
    dport = c["dst_port"] or (net["server_cmd_port"] + 10 + i)
    out = []
    for k, t in enumerate(times):
        size = int(round(sample_q(c["size_q"], rng)))
        out.append(dict(direction="UL", kind="raw", cls=c["name"], t=t, ssrc=None, pt=None,
                        seq=k, rtp_ts=None, marker=0,
                        payload=_payload(c["proto"], size - L2L4_BYTES, rng, k),
                        frame_id=None, sport=sport, dport=dport))
    return out


def main():
    p = argparse.ArgumentParser(description="Fit the UL rules")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--flowsync-dir", required=True)
    f.add_argument("--out", default=str(RULES_FILE))
    a = p.parse_args()
    if a.cmd == "fit":
        fit(a.flowsync_dir, a.out)


if __name__ == "__main__":
    main()
