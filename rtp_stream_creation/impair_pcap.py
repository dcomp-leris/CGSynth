"""
Apply matched jitter and/or independent random packet loss to a PCAP.

Works on any PCAP: a real CGReplay replay (acm_tomm_experiments/reference_vs_real/
.../output.pcap) or a synthetic one from rtp_video_packetizer.py. Using the same
tool, settings and seeds on both is what makes the comparison "matched".

  Loss    every selected packet is dropped independently with probability p.
  Jitter  every selected packet gets an extra delay e = max(0, delay + N(0, jitter)),
          where delay defaults to the jitter value (like `netem delay J J`).
          By default packet order is kept (arrival_i >= arrival_{i-1}, FIFO);
          --allow-reorder lets packets overtake each other.

Only IPv4/UDP packets are touched (selected by --apply); everything else
(ICMP, IPv6 noise, ...) passes through unchanged.

The video flow (largest UDP flow by bytes, parsed as RTP) is found
automatically. A frame (RTP timestamp group of that flow) counts as incomplete
when at least one of its packets is removed. Stats go to <out>.impair.json.

  python3 impair_pcap.py in.pcap out.pcap --loss 1 --seed 1
  python3 impair_pcap.py in.pcap out.pcap --jitter-ms 5 --seed 2
"""

from pathlib import Path
import argparse
import collections
import json
import random
import struct
import sys

from scapy.all import rdpcap, wrpcap, IP, UDP


def _rtp_fields(udp_payload):
    """(ssrc, seq, ts, marker, pt) for an RTP v2 payload, else None."""
    b = bytes(udp_payload)
    if len(b) < 12 or (b[0] >> 6) != 2:
        return None
    marker = b[1] >> 7
    pt = b[1] & 0x7F
    seq, ts, ssrc = struct.unpack("!HII", b[2:12])
    return ssrc, seq, ts, marker, pt


def find_video_flow(packets):
    """5-tuple (src, sport, dst, dport) of the largest UDP flow that parses as RTP."""
    size = collections.Counter()
    for p in packets:
        if IP in p and UDP in p:
            size[(p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport)] += len(p)
    for flow, _ in size.most_common():
        sample = [p for p in packets if IP in p and UDP in p and
                  (p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport) == flow][:20]
        if sample and all(_rtp_fields(p[UDP].payload) for p in sample):
            return flow
    raise RuntimeError("No RTP video flow found (no UDP flow parses as RTP v2)")


def classify(packets, flow):
    """Per packet: 'video', 'dl' (other server->gamer), 'ul' (gamer->server) or None."""
    srv, gamer = flow[0], flow[2]
    out = []
    for p in packets:
        if IP in p and UDP in p:
            key = (p[IP].src, p[UDP].sport, p[IP].dst, p[UDP].dport)
            if key == flow:
                out.append("video")
            elif p[IP].src == srv and p[IP].dst == gamer:
                out.append("dl")
            elif p[IP].src == gamer and p[IP].dst == srv:
                out.append("ul")
            else:
                out.append("other_udp")
        else:
            out.append(None)
    return out


def impair(packets, loss_pct=0.0, jitter_ms=0.0, delay_ms=None, apply="all",
           allow_reorder=False, seed=1):
    """
    Return (new_packets, stats). packets: scapy packets with .time.
    apply: 'all' (all server<->gamer UDP), 'dl' (server->gamer), 'ul', or 'video'.
    """
    rng = random.Random(seed)
    flow = find_video_flow(packets)
    kinds = classify(packets, flow)
    p_loss = loss_pct / 100.0
    jit = jitter_ms / 1e3
    base = (jitter_ms if delay_ms is None else delay_ms) / 1e3  # mean extra delay

    def selected(kind):
        if kind is None or kind == "other_udp":
            return False
        if apply == "all":
            return True
        if apply == "dl":
            return kind in ("video", "dl")
        return kind == apply

    frames = collections.defaultdict(lambda: [0, 0])  # rtp ts -> [packets, removed]
    kept = []
    lost = collections.Counter()
    last_arrival = {}  # FIFO per direction
    order = sorted(range(len(packets)), key=lambda i: float(packets[i].time))
    for i in order:
        p, kind = packets[i], kinds[i]
        rtp = _rtp_fields(p[UDP].payload) if kind == "video" else None
        if rtp:
            frames[rtp[2]][0] += 1
        if not selected(kind):
            kept.append((float(p.time), p))
            continue
        if p_loss > 0 and rng.random() < p_loss:
            lost[kind] += 1
            if rtp:
                frames[rtp[2]][1] += 1
            continue
        t = float(p.time)
        if jit > 0 or base > 0:
            t += max(0.0, base + (rng.gauss(0.0, jit) if jit > 0 else 0.0))
            direction = "ul" if kind == "ul" else "dl"
            if not allow_reorder:
                t = max(t, last_arrival.get(direction, t))
                last_arrival[direction] = t
        kept.append((t, p))

    kept.sort(key=lambda x: x[0])
    out = []
    for t, p in kept:
        q = p.copy()
        q.time = t
        out.append(q)

    n_frames = len(frames)
    n_incomplete = sum(1 for n, r in frames.values() if r > 0)
    stats = dict(
        seed=seed, loss_pct=loss_pct, jitter_ms=jitter_ms,
        delay_ms=base * 1e3, apply=apply, allow_reorder=allow_reorder,
        video_flow=list(flow), packets_in=len(packets), packets_out=len(out),
        lost=dict(lost), lost_total=sum(lost.values()),
        frames_total=n_frames, frames_incomplete=n_incomplete,
        incomplete_pct=100.0 * n_incomplete / n_frames if n_frames else 0.0,
    )
    return out, stats


def impair_file(in_pcap, out_pcap, **kw):
    packets = rdpcap(str(in_pcap))
    out, stats = impair(packets, **kw)
    out_pcap = Path(out_pcap)
    out_pcap.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(out_pcap), out, nano=True)
    stats["input"] = str(in_pcap)
    stats["output"] = str(out_pcap)
    with open(str(out_pcap) + ".impair.json", "w") as fh:
        json.dump(stats, fh, indent=2)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--loss", type=float, default=0.0, help="Random loss in percent, e.g. 0.5, 1, 2")
    p.add_argument("--jitter-ms", type=float, default=0.0, help="Jitter (std of the extra delay), ms")
    p.add_argument("--delay-ms", type=float, help="Mean extra delay, ms (default: = jitter)")
    p.add_argument("--apply", choices=["all", "dl", "ul", "video"], default="all",
                   help="Which packets to impair (default: all server<->gamer UDP)")
    p.add_argument("--allow-reorder", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    s = impair_file(a.input, a.output, loss_pct=a.loss, jitter_ms=a.jitter_ms, delay_ms=a.delay_ms,
                    apply=a.apply, allow_reorder=a.allow_reorder, seed=a.seed)
    print(f"{s['output']}: {s['packets_out']}/{s['packets_in']} packets kept, lost {s['lost_total']}, "
          f"incomplete frames {s['frames_incomplete']}/{s['frames_total']} ({s['incomplete_pct']:.2f}%)")


if __name__ == "__main__":
    sys.exit(main())
