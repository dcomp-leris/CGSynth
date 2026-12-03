"""
Network-condition timeline for CGSynth (items 3-1 .. 3-4 of the fix plan).
FIX F6 (see rtp_video_packetizer.py fix log): before, bandwidth_limit only chose
folders and file names; no delay, jitter or rate was applied to the PCAP.

Takes the sender-side packet schedule (send time + wire length per packet) and
turns it into arrival times under a network profile:

    bottleneck   depart_j = max(send_j, depart_{j-1}) + 8*L_j / C
                 (FIFO at rate C; packet dropped if its queueing delay would
                 exceed queue_limit_ms -> tail drop, shows as RTP seq gap)
    delay 3-1    arrival_j = depart_j + D_fixed + d_j
                 D_fixed shifts the whole trace (does not change IPIs);
                 d_j = max(0, D_dist + x_j) is the distributed part (D_dist is
                 its centre; it may be < 0 after calibration, d_j never is)
    jitter 3-2   x_j: zero-mean Gaussian AR(1) in time,
                 corr(x_i, x_j) = exp(-|t_i - t_j| / tau), std = jitter_ms
    order        arrival_j = max(arrival_j, arrival_{j-1})  (no reordering)

The adjusted IPI is arrival_j - arrival_{j-1}. Each direction has its own
queue and jitter process. If target_mean_delay_ms is given, D_dist is
calibrated (a few passes; jitter_ms too if target_std_delay_ms is given) so
the mean per-frame DL delay (last packet arrival
- frame send time, as CGReplay logs it) matches the target, i.e. queueing at
the bottleneck is accounted for instead of double-counted.

The capture point decides which time goes to the PCAP:
    gamer  (default, like CGReplay/real traces): DL at arrival, UL at send
    server: DL at send, UL at arrival

stack_per_second() bins the captured packets into 1-s windows (item 3-3).
"""

from dataclasses import dataclass, asdict, field
from pathlib import Path
import csv
import math
import random

import yaml

PROFILES_FILE = Path(__file__).resolve().parent / "network_profiles.yaml"


@dataclass
class NetworkProfile:
    name: str = "custom"
    bandwidth_mbps: float = 10.0          # DL bottleneck rate
    ul_bandwidth_mbps: float = None       # None -> same as DL
    fixed_delay_ms: float = 1.0           # constant one-way part (3-1)
    distributed_delay_ms: float = 0.0     # mean extra delay spread over packets (3-1)
    target_mean_delay_ms: float = None    # if set, distributed_delay_ms is calibrated
    target_std_delay_ms: float = None     # if set, jitter_ms is calibrated too
    jitter_ms: float = 0.0                # std of the AR(1) jitter (3-2)
    jitter_tau_ms: float = 10.0           # jitter correlation time
    queue_limit_ms: float = 200.0         # bottleneck buffer, in ms of queueing
    encoder_bitrate_kbps: float = None    # suggested encoder bitrate for this profile
    fps: int = None                       # nominal frame rate (CGReplay config)
    mean_fps: float = None                # real replay frame rate (from its RTP clock)
    rtp_max_payload: int = None           # largest RTP payload in the real replay (info only)
    max_payload_size: int = 1200          # RTP payload size used by the packetizer (bytes)
    frame_interval_q_ms: list = None      # real replay frame intervals (quantiles)
    source: str = ""                      # where the numbers came from

    def ul_rate(self):
        return self.ul_bandwidth_mbps or self.bandwidth_mbps


def load_profiles(path=PROFILES_FILE):
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    defaults = raw.get("defaults", {})
    out = {}
    for name, vals in (raw.get("profiles") or {}).items():
        merged = {**defaults, **(vals or {}), "name": name}
        out[name] = NetworkProfile(**merged)
    return out


def get_profile(name_or_path, path=PROFILES_FILE):
    profiles = load_profiles(path)
    if name_or_path not in profiles:
        raise KeyError(f"Unknown profile '{name_or_path}'. Available: {', '.join(sorted(profiles))}")
    return profiles[name_or_path]


# --------------------------------------------------------------------------
# Core
# --------------------------------------------------------------------------

def _simulate_direction(pkts, rate_mbps, fixed_s, dist_s, jitter_s, tau_s, qlimit_s, rng):
    """
    pkts: list of records (dicts with 't', 'wire_len'), sorted by 't'.
    Writes 'depart', 'arrival', 'queue_delay', 'dropped' into each record.
    """
    rate_bps = rate_mbps * 1e6
    last_depart = -math.inf
    last_arrival = -math.inf
    x, last_t = 0.0, None
    for r in pkts:
        s = r["t"]
        ser = 8.0 * r["wire_len"] / rate_bps
        start = max(s, last_depart)
        q = start - s
        if qlimit_s is not None and q > qlimit_s:
            r.update(dropped=True, depart=None, arrival=None, queue_delay=q)
            continue
        depart = start + ser
        last_depart = depart

        # AR(1) jitter, correlation defined in time (independent of packet rate)
        if jitter_s > 0:
            a = 0.0 if last_t is None else math.exp(-max(s - last_t, 0.0) / tau_s)
            x = a * x + math.sqrt(1.0 - a * a) * rng.gauss(0.0, jitter_s)
        last_t = s
        d = max(0.0, dist_s + x)

        arrival = max(depart + fixed_s + d, last_arrival)
        last_arrival = arrival
        r.update(dropped=False, depart=depart, arrival=arrival, queue_delay=q)


def _frame_delays(dl_pkts):
    """Per-frame DL delay: last packet arrival - frame send time (first packet)."""
    first, last, lost = {}, {}, set()
    for r in dl_pkts:
        f = r["frame_id"]
        first[f] = min(first.get(f, r["t"]), r["t"])
        if r["dropped"]:
            lost.add(f)
        else:
            last[f] = max(last.get(f, -math.inf), r["arrival"])
    return {f: last[f] - first[f] for f in last if f not in lost}


def apply_network(records, profile, seed=1, calibrate_passes=25):
    """
    Annotate records in place with depart/arrival/queue_delay/dropped.
    Returns a dict with the effective parameters and summary statistics.
    """
    dl = sorted((r for r in records if r["direction"] == "DL"), key=lambda r: r["t"])
    ul = sorted((r for r in records if r["direction"] == "UL"), key=lambda r: r["t"])
    ms = 1e-3
    fixed = profile.fixed_delay_ms * ms
    jit = profile.jitter_ms * ms
    tau = max(profile.jitter_tau_ms, 1e-3) * ms
    qlim = profile.queue_limit_ms * ms if profile.queue_limit_ms is not None else None
    dist = profile.distributed_delay_ms * ms

    def run_dl(dist_s, jit_s):
        _simulate_direction(dl, profile.bandwidth_mbps, fixed, dist_s, jit_s, tau, qlim,
                            random.Random(seed))
        v = list(_frame_delays(dl).values())
        if not v:
            return float("nan"), float("nan")
        m = sum(v) / len(v)
        return m, math.sqrt(sum((x - m) ** 2 for x in v) / len(v))

    mean_fd, std_fd = run_dl(dist, jit)
    t_mean = profile.target_mean_delay_ms * ms if profile.target_mean_delay_ms is not None else None
    t_std = profile.target_std_delay_ms * ms if profile.target_std_delay_ms is not None else None
    for _ in range(calibrate_passes if (t_mean or t_std) else 0):
        if math.isnan(mean_fd):
            break
        ok_m = t_mean is None or abs(mean_fd - t_mean) < 0.2 * ms
        ok_s = t_std is None or abs(std_fd - t_std) < 0.2 * ms
        if ok_m and ok_s:
            break
        if t_std is not None and std_fd > 0:
            jit = min(max(jit * t_std / std_fd, 0.0), 10 * t_std) if jit > 0 else t_std
        if t_mean is not None:
            # The centre may go below 0: each packet's extra delay is still
            # max(0, centre + jitter) >= 0, but a negative centre lets the mean
            # come down when a large jitter std is needed.
            dist = max(-3.0 * jit, dist + (t_mean - mean_fd))
        mean_fd, std_fd = run_dl(dist, jit)

    _simulate_direction(ul, profile.ul_rate(), fixed, dist, jit, tau, qlim,
                        random.Random(seed + 1))

    fd = _frame_delays(dl)
    vals = sorted(fd.values())
    pct = lambda p: vals[min(len(vals) - 1, int(p / 100 * len(vals)))] * 1e3 if vals else float("nan")
    std = (math.sqrt(sum((v - mean_fd) ** 2 for v in vals) / len(vals)) * 1e3) if vals else float("nan")
    n_drop_dl = sum(r["dropped"] for r in dl)
    n_drop_ul = sum(r["dropped"] for r in ul)
    return dict(
        profile=profile.name,
        effective_distributed_delay_ms=dist * 1e3,
        mean_extra_delay_ms=1e3 * sum(r["arrival"] - r["depart"] - fixed for r in dl
                                      if not r["dropped"]) / max(1, sum(not r["dropped"] for r in dl)),
        effective_jitter_ms=jit * 1e3,
        frame_delay_mean_ms=mean_fd * 1e3,
        frame_delay_p50_ms=pct(50), frame_delay_p95_ms=pct(95), frame_delay_std_ms=std,
        target_mean_delay_ms=profile.target_mean_delay_ms,
        target_std_delay_ms=profile.target_std_delay_ms,
        dl_drops=n_drop_dl, ul_drops=n_drop_ul,
        dl_loss_pct=100.0 * n_drop_dl / max(len(dl), 1),
        frames_complete=len(fd),
    )


def capture_time(r, capture_point="gamer"):
    """Time at which this packet is seen at the capture point (None if not seen)."""
    at_receiver = (r["direction"] == "DL") == (capture_point == "gamer")
    if at_receiver:
        return None if r.get("dropped") else r.get("arrival", r["t"])
    return r["t"]


# --------------------------------------------------------------------------
# 1-second stacking (3-3)
# --------------------------------------------------------------------------

def stack_per_second(records, capture_point="gamer", window=1.0):
    """
    Bin packets by capture time. Returns a list of dict rows:
    second, dl_mbps, ul_kbps, dl_pkts, ul_pkts, dl_frames_done, dl_drops,
    ul_drops, dl_delay_mean_ms, dl_delay_std_ms (per-packet one-way delay of DL packets
    received in that window).
    """
    t0 = min(r["t"] for r in records)
    rows = {}

    def row(w):
        return rows.setdefault(w, dict(second=w, dl_bytes=0, ul_bytes=0, dl_pkts=0,
                                       ul_pkts=0, dl_frames_done=0, dl_drops=0,
                                       ul_drops=0, _d=[]))

    for r in records:
        ct = capture_time(r, capture_point)
        if r.get("dropped"):
            # Count a loss in the window it was sent, whatever the capture point
            row(int((r["t"] - t0) // window))["dl_drops" if r["direction"] == "DL" else "ul_drops"] += 1
        if ct is None:
            continue
        w = row(int((ct - t0) // window))
        if r["direction"] == "DL":
            w["dl_bytes"] += r["wire_len"]; w["dl_pkts"] += 1
            w["dl_frames_done"] += r["marker"]
            if r.get("arrival") is not None:
                w["_d"].append((r["arrival"] - r["t"]) * 1e3)
        else:
            w["ul_bytes"] += r["wire_len"]; w["ul_pkts"] += 1

    out = []
    for w in sorted(rows):
        r = rows[w]
        d = r.pop("_d")
        m = sum(d) / len(d) if d else float("nan")
        s = math.sqrt(sum((v - m) ** 2 for v in d) / len(d)) if d else float("nan")
        out.append(dict(second=w,
                        dl_mbps=r["dl_bytes"] * 8 / window / 1e6,
                        ul_kbps=r["ul_bytes"] * 8 / window / 1e3,
                        dl_pkts=r["dl_pkts"], ul_pkts=r["ul_pkts"],
                        dl_frames_done=r["dl_frames_done"], dl_drops=r["dl_drops"],
                        ul_drops=r["ul_drops"],
                        dl_delay_mean_ms=m, dl_delay_std_ms=s))
    return out


def write_per_second_csv(rows, path):
    path = Path(path)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    return path


def simulate_ul(ul_records, profile, stats, seed=1):
    """
    Apply the profile to UL records that were scheduled after the DL network
    (commands depend on DL arrivals). Uses the DL-calibrated distributed delay
    and jitter from apply_network()'s stats; separate queue and jitter process.
    """
    ul = sorted(ul_records, key=lambda r: r["t"])
    ms = 1e-3
    qlim = profile.queue_limit_ms * ms if profile.queue_limit_ms is not None else None
    _simulate_direction(ul, profile.ul_rate(), profile.fixed_delay_ms * ms,
                        stats["effective_distributed_delay_ms"] * ms,
                        stats["effective_jitter_ms"] * ms,
                        max(profile.jitter_tau_ms, 1e-3) * ms, qlim, random.Random(seed + 1))
    return sum(r["dropped"] for r in ul)
