"""
RTP video packetizer for CGSynth (main-branch layout).

Reads PNG frames, encodes them as one H.264/H.265 stream, RTP-packetizes the
NAL units (payload path unchanged) and writes a PCAP whose timing follows the
frame clock, the network profile and the uplink rules.

Timing pipeline
  1. DL sender schedule: frame i starts at i/fps, RTP ts = i*90000/fps.
     Packets inside a frame are spaced by --intra-frame-model:
       template (default): arrival shape of a real frame of the same game with
                           a similar packet count (dl_intraframe_templates.npz)
       ipi:                DL IPIs from --ipi-file (FlowSync generated CSV, or
                           legacy all_packets.txt), scaled down if the burst
                           exceeds --burst-fraction of the frame interval
     Gaps are floored to the sender NIC serialization time (--sender-link-mbps).
  2. DL network (--profile, network_profiles.yaml; netem_timeline.py):
     bottleneck FIFO + queue limit, fixed + distributed delay, correlated
     jitter, no reordering -> arrival times.
  3. UL (ul_rules.py, fitted on the real traces):
       commands of frame f sent at arrival(frame f) + phase * frame interval,
       phase from the real (UL - last DL frame end) distribution;
       background classes (input channel, heartbeat, RTCP, STUN) as renewal
       processes with the real per-class IPI/size distributions; the input
       class is thinned by the command rate.
     --ul-model placeholder keeps the old rule (uniform gap after frame send).
  4. UL network: same profile, own queue/jitter.
  5. PCAP at --capture-point (gamer: DL at arrival, UL at send, like the real
     traces). Dropped packets are absent (RTP seq gaps). Sidecars:
     <pcap>.truth.csv (per packet) and <pcap>.per_second.csv (1-s stacking:
     Mbps, pkts, frames, delay, drops).

FIX LOG (2026-12-03, branch alireza; grep "FIX F" to find each spot in the code)
  Bugs in the previous packetizer (main, before this change):
  F1  PCAP time was set only for SPS/PPS; video and command packets kept
      Scapy's creation wall-clock time. Effect: PCAP timing = script speed,
      1-s throughput meaningless (one stored PCAP spanned ~56 years).
      Fix: every packet gets pkt.time = epoch + capture time (write_outputs).
  F2  Commands did `timestamp += int(ipi * 90000)` on a variable that held
      seconds for video: seconds and RTP ticks mixed. Fix: send times in
      seconds everywhere; RTP ts derived once (90 kHz) per stream.
  F3  RTP timestamp stayed 0 for every frame, so frames could not be told
      apart by RTP ts. Fix: RTP ts = frame send time * 90000 (build_dl_schedule).
  F4  UL commands shared the video SSRC and sequence counter, leaving a hole
      in the video seq for each command (looks like loss). Fix: commands use
      their own SSRC (COMMAND_SSRC), PT 97, seq space and ports (finalize_ul).
  F5  One IPI list was cycled for DL and UL; all_packets.txt mixed CG and
      "Other" rows (/1e5, unclear units) and restarted for every run.
      Fix: load_ipi_values auto-detects FlowSync CSV (s) vs legacy file and
      drops non-CG rows; DL IPIs are only used inside frames (ipi mode).
  F6  bandwidth_limit only picked folders/names; no network was applied.
      Fix: --profile -> netem_timeline (bottleneck, delay, jitter, queue drop),
      calibrated to the real CGReplay runs (network_profiles.yaml).
  F7  Packets were spaced only by per-packet IPIs, nothing anchored them to
      frames: fps came from the IPI sum and drifted. Fix: frame clock
      (frame_start_times), packets spaced inside their frame.
  F8  Packets were written in generation order. Fix: sorted by capture time.
  Further fixes / changes:
  F9  The encoder emitted no access unit delimiters on some versions, so the
      AUD-based frame split could put the whole video in one "frame".
      Fix: aud=1 for x264/x265 (encode_images_to_video).
  F10 Sync file path pointed to player/syncs and Kombat was hard-coded.
      Fix: CGReplay/player/syncs/sync_<game>.txt chosen by game (default_sync_file).
  F11 UL timing: a learned UL IPI model fails because the UL is a set of
      independent clocked classes, barely coupled to DL. Fix: rule-based UL
      fitted on the real traces (ul_rules.py), commands sent after the frame
      reaches the gamer + real DL->UL phase; default 'extra' mode = no added
      command latency.
  F12 GRU DL IPIs (~20 ns for 96% of Kombat values) copy capture batching but
      cannot place the gaps between packet trains inside a frame.
      Fix: --intra-frame-model template (shape of real frames, dl_intraframe.py).
  F13 Frame pacing: the real CGReplay replays run at ~16-21 fps, not 30, so
      inter-frame gaps did not match. Fix: --frame-clock profile draws frame
      intervals from the real replay's RTP clock (IFG WD 28 -> ~10 ms).
  F14 Packet size: default RTP payload 1200 B (profile max_payload_size,
      network_profiles.yaml); the real replays' 1388 B is kept as info.
  F15 Background UDP payloads could parse as RTP v2/PT 96 and confuse
      rtp_video_extractor.py. Fix: top two bits cleared (ul_rules._payload).
Default run (no --game/--img-dir): every game x bandwidth, frames from
acm_tomm_experiments/reference_vs_synth/<game>/<bw>_<game>/received_frames,
profile <game>_<bw>, output result_pcaps/<game>_<bw>_rtp_stream.pcap.
"""

from pathlib import Path
import argparse
import csv
import itertools
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

from scapy.all import Ether, IP, UDP, Raw, wrpcap
from scapy.layers.rtp import RTP

sys.path.insert(0, str(Path(__file__).resolve().parent))
import netem_timeline as nt  # noqa: E402
import ul_rules  # noqa: E402
from dl_intraframe import TemplateBank  # noqa: E402

DEFAULT_CODEC = "h264"
MAX_PAYLOAD_SIZE_LIMIT = 1400
RTP_CLOCK_RATE = 90000  # Hz

VIDEO_SSRC = 0x00003039    # 12345 (as before)
# FIX F4: uplink commands get their own SSRC (before: shared the video SSRC 12345)
COMMAND_SSRC = 0x0000D431  # 54321, separate stream for uplink commands
VIDEO_PT = 96
COMMAND_PT = 97
L2L4_BYTES = 14 + 20 + 8   # Ethernet + IPv4 + UDP
RTP_HDR = 12

BASE_PATH = Path(__file__).resolve().parent
REPO_ROOT = BASE_PATH.parent
GAMES = ["Fortnite", "Forza", "Kombat"]
BANDWIDTHS = ["2Mbit", "4Mbit", "6Mbit", "8Mbit", "10Mbit"]

VERBOSE = False


def log(msg):
    if VERBOSE:
        print(msg)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

# FIX F10: sync file chosen by game under CGReplay/player/syncs (before: wrong path, Kombat only)
def default_sync_file(game):
    return REPO_ROOT / "CGReplay" / "player" / "syncs" / f"sync_{game.lower()}.txt"


def read_commands(sync_file):
    """{frame_id: [encrypted_command, ...]} from a CGReplay sync file."""
    commands = defaultdict(list)
    sync_file = Path(sync_file)
    if not sync_file.exists():
        print(f"Warning: {sync_file} does not exist. Continuing without commands.")
        return commands
    with sync_file.open("r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("ID"):
                continue
            parts = line.split(",")
            try:
                commands[int(parts[0])].append(parts[-1])
            except (ValueError, IndexError) as exc:
                print(f"Invalid line format: {line} - {exc}")
    print(f"Commands: {sum(len(v) for v in commands.values())} for {len(commands)} frames ({sync_file.name})")
    return commands


# FIX F5: auto-detect FlowSync CSV (seconds) vs legacy all_packets.txt (x1e-5, CG rows only)
def load_ipi_values(ipi_file, ipi_scale=None, keep_other=False):
    """
    DL IPIs in seconds. FlowSync generated CSV (header 'IPI', seconds) or
    legacy all_packets.txt (IPI,PS,FS,Class; x1e-5, non-CG rows dropped).
    """
    fallback = [1.0 / 30 / 40] * 100
    ipi_file = Path(ipi_file) if ipi_file else None
    if ipi_file is None or not ipi_file.exists():
        print(f"Warning: IPI file {ipi_file} does not exist. Using default values.")
        return fallback
    ipis, dropped = [], 0
    with open(ipi_file, "r") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in (next(reader, None) or [])]
        legacy = "Class" in header
        ccol = header.index("Class") if legacy else None
        scale = ipi_scale if ipi_scale is not None else (1e-5 if legacy else 1.0)
        for row in reader:
            if not row:
                continue
            if legacy and not keep_other and row[ccol].strip() != "CG":
                dropped += 1
                continue
            try:
                v = float(row[0]) * scale
            except (ValueError, IndexError):
                continue
            if v > 0:
                ipis.append(v)
    if not ipis:
        return fallback
    print(f"IPI file: {len(ipis)} values ({'legacy' if legacy else 'FlowSync'}, scale={scale:g}"
          + (f", dropped {dropped} non-CG rows" if dropped else "") + ")")
    return ipis


# --------------------------------------------------------------------------
# Encoding (payload path)
# --------------------------------------------------------------------------

def _split_annexb(data):
    starts, i, n = [], 0, len(data)
    while i < n - 2:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                starts.append((i, 3)); i += 3; continue
            if i < n - 3 and data[i + 2] == 0 and data[i + 3] == 1:
                starts.append((i, 4)); i += 4; continue
        i += 1
    out = []
    for k, (pos, sc) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else n
        if data[pos + sc:end]:
            out.append(data[pos + sc:end])
    return out


def encode_images_to_video(img_dir, codec=DEFAULT_CODEC, fps=30, target_bitrate="5M"):
    """Encode PNGs into one stream; return (parameter_sets, frames[list of NALs])."""
    assert codec in ("h264", "h265"), "Codec must be 'h264' or 'h265'"
    image_files = sorted(Path(img_dir).glob("*.png"))
    if not image_files:
        raise RuntimeError(f"No PNG files found in {img_dir}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not in PATH")
    print(f"Found {len(image_files)} PNG files to encode")

    temp_dir = tempfile.mkdtemp()
    encoded = os.path.join(temp_dir, "out." + ("h264" if codec == "h264" else "hevc"))
    try:
        for idx, img in enumerate(image_files):
            link = Path(temp_dir) / f"frame_{idx:06d}.png"
            try:
                link.symlink_to(img.absolute())
            except OSError:
                shutil.copy2(img, link)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
               "-i", str(Path(temp_dir) / "frame_%06d.png"),
               "-frames:v", str(len(image_files)), "-pix_fmt", "yuv420p",
               "-c:v", "libx264" if codec == "h264" else "libx265",
               "-profile:v", "main", "-preset", "veryfast", "-tune", "zerolatency",
               "-b:v", target_bitrate, "-maxrate", target_bitrate, "-bufsize", "2M",
               "-g", "60", "-keyint_min", "60", "-sc_threshold", "40",
               "-bf", "0", "-refs", "1"]
# FIX F9: emit access unit delimiters so every picture becomes its own frame below
        cmd += (["-level", "4.1", "-x264-params", "aud=1"] if codec == "h264"
                else ["-x265-params", "aud=1"])
        cmd += ["-f", "h264" if codec == "h264" else "hevc", encoded]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg encoding failed: {res.stderr.strip()}")
        data = Path(encoded).read_bytes()
        if not data:
            raise RuntimeError("No data generated from encoding")

        frames, current, params = [], [], []
        for nalu in _split_annexb(data):
            if codec == "h264":
                t = nalu[0] & 0x1F
                if t in (7, 8):
                    if nalu not in params:
                        params.append(nalu)
                elif t == 9:
                    if current:
                        frames.append(current); current = []
                elif t in (1, 5, 6):
                    current.append(nalu)
            else:
                t = (nalu[0] >> 1) & 0x3F
                if t in (32, 33, 34):
                    if nalu not in params:
                        params.append(nalu)
                elif t == 35:
                    if current:
                        frames.append(current); current = []
                elif t <= 31 or t in (39, 40):
                    current.append(nalu)
        if current:
            frames.append(current)
        print(f"Encoded {len(data)} bytes -> {len(frames)} frames, {len(params)} parameter sets")
        if len(frames) != len(image_files):
            print(f"WARNING: frame count mismatch ({len(frames)} encoded vs {len(image_files)} PNGs)")
        return params, frames
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def fragment_nalu(nalu, max_payload_size, codec=DEFAULT_CODEC):
    """RTP payloads for one NAL unit (single NAL unit packet or FU-A / H.265 FU)."""
    if len(nalu) <= max_payload_size:
        return [nalu]
    out = []
    if codec != "h264":
        nal_type = (nalu[0] >> 1) & 0x3F
        ph = bytes([(nalu[0] & 0x81) | (49 << 1), nalu[1]])
        body, chunk = nalu[2:], max_payload_size - 3
        for off in range(0, len(body), chunk):
            s, e = int(off == 0), int(off + chunk >= len(body))
            out.append(ph + bytes([(s << 7) | (e << 6) | nal_type]) + body[off:off + chunk])
        return out
    nal_type, nri = nalu[0] & 0x1F, (nalu[0] >> 5) & 0x03
    body, chunk = nalu[1:], max_payload_size - 2
    for off in range(0, len(body), chunk):
        s, e = int(off == 0), int(off + chunk >= len(body))
        out.append(bytes([(nri << 5) | 28, (s << 7) | (e << 6) | nal_type]) + body[off:off + chunk])
    return out


# --------------------------------------------------------------------------
# DL sender schedule
# --------------------------------------------------------------------------

def _ipi_offsets(n, ipi_cycler, frame_interval, burst_fraction):
    if n <= 0:
        return []
    gaps = [next(ipi_cycler) for _ in range(n - 1)]
    total, limit = sum(gaps), burst_fraction * frame_interval
    if total > limit > 0:
        gaps = [g * limit / total for g in gaps]
    offs, t = [0.0], 0.0
    for g in gaps:
        t += g
        offs.append(t)
    return offs


# FIX F7 + F13: frames anchored to a frame clock (fixed 1/fps or the real replay pacing)
def frame_start_times(n_frames, fps, clock_q_ms, rng):
    """
    Sender time of each frame. Fixed clock: i/fps. Profile clock: cumulative
    intervals drawn from the real replay's frame-interval quantiles.
    """
    if not clock_q_ms:
        return [i / fps for i in range(n_frames)]
    out, t = [], 0.0
    for _ in range(n_frames):
        out.append(t)
        t += max(ul_rules.sample_q(clock_q_ms, rng), 1.0) / 1e3
    return out


def build_dl_schedule(params, frames, starts, max_payload_size, codec, game, intra_model,
                      ipis, bank, burst_fraction, sender_link_mbps, rng):
    ipi_cycler = itertools.cycle(ipis) if ipis else None
    records, seq = [], 0
    mean_iv = (starts[-1] - starts[0]) / (len(starts) - 1) if len(starts) > 1 else 1 / 30
    for fi, nalus in enumerate(frames, start=1):
        start = starts[fi - 1]
        frame_interval = (starts[fi] - start) if fi < len(starts) else mean_iv
# FIX F3: RTP ts advances with the frame send time (before: always 0)
        rtp_ts = int(round(start * RTP_CLOCK_RATE)) & 0xFFFFFFFF
        payloads = [[p, 0] for nalu in nalus for p in fragment_nalu(nalu, max_payload_size, codec)]
        if payloads:
            payloads[-1][1] = 1
        if fi == 1 and params:
            payloads = [[p, 0] for nalu in params for p in fragment_nalu(nalu, max_payload_size, codec)] + payloads

        n = len(payloads)
        if intra_model == "template":
# FIX F12: intra-frame spacing from real frames of the same game
            offs = bank.offsets(game, n, rng)
            if offs and offs[-1] > burst_fraction * frame_interval:
                k = burst_fraction * frame_interval / offs[-1]
                offs = [o * k for o in offs]
        else:
            offs = _ipi_offsets(n, ipi_cycler, frame_interval, burst_fraction)

        # Physical floor: a packet cannot leave the sender NIC before the previous one
        prev_end = None
        for (payload, marker), off in zip(payloads, offs):
            wire = L2L4_BYTES + RTP_HDR + len(payload)
            t = start + off
            if sender_link_mbps and prev_end is not None:
                t = max(t, prev_end)
            if sender_link_mbps:
                prev_end = t + 8.0 * wire / (sender_link_mbps * 1e6)
            records.append(dict(direction="DL", kind="rtp", cls="video", t=t,
                                ssrc=VIDEO_SSRC, pt=VIDEO_PT, seq=seq % 65536, rtp_ts=rtp_ts,
                                marker=marker, payload=payload, frame_id=fi, wire_len=wire,
                                sport=None, dport=None))
            seq += 1
    return records


def placeholder_ul(dl_records, commands, fps, rng, net):
    """Previous rule: command sent at frame send time + uniform gap in one frame interval."""
    first = {}
    for r in dl_records:
        first[r["frame_id"]] = min(first.get(r["frame_id"], r["t"]), r["t"])
    recs = []
    for f in sorted(commands):
        if f not in first:
            continue
        for cmd in commands[f]:
            t = first[f] + rng.uniform(0.0, 1.0 / fps)
            recs.append(dict(direction="UL", kind="rtp", cls="command", t=t, ssrc=None, pt=None,
                             seq=0, rtp_ts=int(t * RTP_CLOCK_RATE) & 0xFFFFFFFF, marker=1,
                             payload=cmd.encode(), frame_id=f,
                             sport=net["user_cmd_port"], dport=net["server_cmd_port"]))
    return recs, dict(commands=len(recs))


# FIX F4 + F2: command seq numbers in their own space; RTP ts from seconds, no unit mixing
def finalize_ul(ul_records):
    """Command RTP fields (own SSRC, seq in time order) and wire lengths."""
    k = 0
    for r in sorted(ul_records, key=lambda r: r["t"]):
        if r["kind"] == "rtp":
            r.update(ssrc=COMMAND_SSRC, pt=COMMAND_PT, seq=k % 65536)
            k += 1
            r["wire_len"] = L2L4_BYTES + RTP_HDR + len(r["payload"])
        else:
            r["wire_len"] = L2L4_BYTES + len(r["payload"])


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_outputs(records, output_pcap, epoch0, net, capture_point="gamer"):
    seen = []
    for r in records:
        r["capture_t"] = nt.capture_time(r, capture_point)
        if r["capture_t"] is not None:
            seen.append(r)
# FIX F8: write packets in capture-time order (DL and UL interleaved)
    seen.sort(key=lambda r: (r["capture_t"], r["direction"] != "DL"))

    packets = []
    for r in seen:
        if r["direction"] == "DL":
            l2 = Ether(src=net["server_mac"], dst=net["user_mac"])
            l3 = IP(src=net["server_ip"], dst=net["user_ip"])
            l4 = UDP(sport=net["server_port"], dport=net["user_port"])
        else:
            l2 = Ether(src=net["user_mac"], dst=net["server_mac"])
            l3 = IP(src=net["user_ip"], dst=net["server_ip"])
            l4 = UDP(sport=r["sport"], dport=r["dport"])
        if r["kind"] == "rtp":
            body = RTP(version=2, padding=0, extension=0, marker=r["marker"],
                       payload_type=r["pt"], sequence=r["seq"], timestamp=r["rtp_ts"],
                       sourcesync=r["ssrc"]) / Raw(load=r["payload"])
        else:
            body = Raw(load=r["payload"])
        pkt = l2 / l3 / l4 / body
# FIX F1: every packet gets its PCAP time (before: only SPS/PPS; others had wall-clock time)
        pkt.time = epoch0 + r["capture_t"]
        packets.append(pkt)

    output_pcap = Path(output_pcap)
    output_pcap.parent.mkdir(parents=True, exist_ok=True)
    wrpcap(str(output_pcap), packets, nano=True)
    print(f"Wrote {len(packets)} packets to {output_pcap} (capture point: {capture_point})")

    fmt = lambda v: "" if v is None else f"{v:.9f}"
    with open(output_pcap.with_suffix(".truth.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["direction", "class", "ssrc", "pt", "seq", "rtp_ts", "marker", "frame_id",
                    "wire_len", "send_t", "depart_t", "arrival_t", "queue_delay", "dropped",
                    "pcap_time"])
        for r in sorted(records, key=lambda r: r["t"]):
            w.writerow([r["direction"], r["cls"], r["ssrc"] or "", r["pt"] or "", r["seq"],
                        "" if r["rtp_ts"] is None else r["rtp_ts"], r["marker"],
                        "" if r["frame_id"] is None else r["frame_id"], r["wire_len"],
                        fmt(r["t"]), fmt(r.get("depart")), fmt(r.get("arrival")),
                        fmt(r.get("queue_delay")), int(bool(r.get("dropped"))),
                        "" if r["capture_t"] is None else f"{epoch0 + r['capture_t']:.9f}"])
    return output_pcap


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------

def create_rtp_packets(codec=DEFAULT_CODEC,
                       server_ip="192.168.0.10", user_ip="192.168.0.20",
                       server_port=5004, user_port=5004,
                       server_cmd_port=5006, user_cmd_port=5006,
                       server_mac="00:11:22:33:44:55", user_mac="66:77:88:99:aa:bb",
                       img_dir=None, ipi_file=None, ipi_scale=None, keep_other=False,
                       max_payload_size=None, fps=None, target_bitrate=None,
                       frame_clock="profile", game="Fortnite", bandwidth_limit=None, sync_file=None,
                       include_commands=True, profile=None, profile_file=None,
                       capture_point="gamer", intra_frame_model="template",
                       burst_fraction=0.5, sender_link_mbps=1000.0,
                       ul_model="rules", ul_background=True, ul_command_mode="extra",
                       ul_max_wait_ms=None,
                       epoch0=0.0, seed=1, output_pcap=None, output_dir=None,
                       impair_conditions=None, impair_seeds=1):
    """
    One PCAP. With bandwidth_limit (e.g. '4Mbit') and no explicit paths, uses
    the main-branch layout: frames from reference_vs_synth/<game>/<bw>_<game>/
    received_frames, profile <game>_<bw>, output result_pcaps/<game>_<bw>_rtp_stream.pcap.
    """
    rng = random.Random(seed)
    if bandwidth_limit:
        folder = f"{bandwidth_limit}_{game}"
        img_dir = img_dir or (REPO_ROOT / "acm_tomm_experiments" / "reference_vs_synth" / game / folder / "received_frames")
        output_pcap = output_pcap or (Path(output_dir or BASE_PATH / "result_pcaps")
                                      / f"{game}_{bandwidth_limit}_rtp_stream.pcap")
        if profile is None:
            profile = f"{game}_{bandwidth_limit}"
    img_dir = Path(img_dir) if img_dir else None
    if img_dir is None or not img_dir.exists():
        print(f"Error: Image directory {img_dir} does not exist.")
        return False

    prof = None
    if profile and profile.lower() != "none":
        prof = nt.get_profile(profile, profile_file or nt.PROFILES_FILE)
        print(f"Profile {prof.name}: {prof.bandwidth_mbps:g} Mbit/s, fixed delay {prof.fixed_delay_ms:g} ms")
        if target_bitrate is None and prof.encoder_bitrate_kbps:
            target_bitrate = f"{int(prof.encoder_bitrate_kbps)}k"
    clock_q = None
    if prof and frame_clock == "profile" and prof.frame_interval_q_ms:
        clock_q = prof.frame_interval_q_ms
        if fps is None and prof.mean_fps:
            fps = max(1, int(round(prof.mean_fps)))  # encoder rate = real replay rate
    elif prof and fps is None and prof.fps:
        fps = int(prof.fps)
    # Packet size: --max-payload-size > profile max_payload_size (YAML default 1200 B) > 1200 B
# FIX F14: default packet size from the YAML profile (max_payload_size: 1200 B)
    if max_payload_size is None and prof and prof.max_payload_size:
        max_payload_size = int(prof.max_payload_size)
    fps = fps or 30
    max_payload_size = min(max_payload_size or 1200, MAX_PAYLOAD_SIZE_LIMIT)
    target_bitrate = target_bitrate or "5000k"
    output_pcap = Path(output_pcap) if output_pcap else Path(
        f"rtp_stream_{codec}_{game}{'_' + prof.name if prof else ''}.pcap")
    print(f"Encoder {target_bitrate} at {fps} fps, RTP payload <= {max_payload_size} B, frame clock "
          f"{'real replay (profile)' if clock_q else 'fixed 1/fps'} -> {output_pcap}")

    bank = None
    if intra_frame_model == "template":
        bank = TemplateBank.load()
        if bank is None or not bank.has(game):
            print(f"No intra-frame templates for {game}; falling back to --intra-frame-model ipi")
            intra_frame_model = "ipi"
    ipis = None
    if intra_frame_model == "ipi":
        ipis = load_ipi_values(ipi_file or BASE_PATH / "all_packets.txt", ipi_scale, keep_other)

    params, frames = encode_images_to_video(img_dir, codec, fps, target_bitrate)
    if not frames:
        print("Error: No frames generated from video encoding")
        return False

    # 1-2. DL schedule and network
    starts = frame_start_times(len(frames), fps, clock_q, rng)
    dl = build_dl_schedule(params, frames, starts, max_payload_size, codec, game, intra_frame_model,
                           ipis, bank, burst_fraction, sender_link_mbps, rng)
    fps_eff = (len(starts) - 1) / (starts[-1] - starts[0]) if len(starts) > 1 else fps
    stats = None
    if prof:
# FIX F6: the profile is actually applied (bottleneck, delay, jitter, queue drops)
        stats = nt.apply_network(dl, prof, seed=seed)
    else:
        for r in dl:
            r.update(arrival=r["t"], depart=r["t"], queue_delay=0.0, dropped=False)
        capture_point = "gamer"

    # 3-4. UL schedule (after DL arrivals) and network
    net = dict(server_ip=server_ip, user_ip=user_ip, server_port=server_port,
               user_port=user_port, server_cmd_port=server_cmd_port,
               user_cmd_port=user_cmd_port, server_mac=server_mac, user_mac=user_mac)
    commands = read_commands(sync_file or default_sync_file(game)) if include_commands else {}
    rules = ul_rules.load_rules().get(game) if ul_model == "rules" else None
    if ul_model == "rules" and rules is None:
        print(f"No UL rules for {game}; using the placeholder UL model")
    if rules:
# FIX F11: rule-based UL scheduled after the DL arrivals (causal DL->UL relation)
        ul, ul_info = ul_rules.generate_ul(rules, dl, commands, fps_eff, rng, net,
                                           background=ul_background, command_mode=ul_command_mode,
                                           max_wait_s=None if ul_max_wait_ms is None else ul_max_wait_ms / 1e3)
    else:
        ul, ul_info = placeholder_ul(dl, commands, fps_eff, rng, net)
    finalize_ul(ul)
    ul_drops = 0
    if prof:
        ul_drops = nt.simulate_ul(ul, prof, stats, seed=seed)
    else:
        for r in ul:
            r.update(arrival=r["t"], depart=r["t"], queue_delay=0.0, dropped=False)

    # 5. Output
    records = dl + ul
    write_outputs(records, output_pcap, epoch0, net, capture_point)
    rows = nt.stack_per_second(records, capture_point)
    nt.write_per_second_csv(rows, output_pcap.with_suffix(".per_second.csv"))

    if stats:
        print("  DL frame delay mean {frame_delay_mean_ms:.2f} ms (target {t}), std {frame_delay_std_ms:.2f} ms "
              "(target {ts}); DL drops {dl_drops} ({dl_loss_pct:.2f}%)".format(
                  t=prof.target_mean_delay_ms, ts=prof.target_std_delay_ms, **stats))
    ul_cls = ", ".join(f"{k} {v['packets']}" for k, v in ul_info.get("classes", {}).items())
    wait = ul_info.get("mean_command_wait_ms")
    print(f"  UL: {ul_info.get('commands', 0)} commands"
          + (f" ({ul_info.get('standalone_commands', 0)} standalone, rest on input ticks; "
             f"mean wait {wait:.1f} ms)" if wait is not None else "") + (f"; background {ul_cls}" if ul_cls else "")
          + (f"; UL drops {ul_drops}" if ul_drops else ""))
    # Optional impaired copies (same tool as for the real replays: impair_pcap.py)
    for cond in impair_conditions or []:
        from compare_pcaps import parse_condition
        from impair_pcap import impair_file
        _, loss, jit = parse_condition(cond)
        for sd in range(1, impair_seeds + 1):
            out = output_pcap.with_name(f"{output_pcap.stem}_{cond.replace(':', '')}_seed{sd}.pcap")
            st_ = impair_file(output_pcap, out, loss_pct=loss, jitter_ms=jit, seed=sd)
            print(f"  impaired copy {out.name}: lost {st_['lost_total']} pkts, "
                  f"incomplete frames {st_['incomplete_pct']:.2f}%")

    mb = [r["dl_mbps"] for r in rows]
    if mb:
        print(f"  DL Mbps per second: min {min(mb):.2f} / mean {sum(mb) / len(mb):.2f} / max {max(mb):.2f} "
              f"over {len(rows)} s (per-second CSV next to the PCAP)")
    return True


def main():
    global VERBOSE
    p = argparse.ArgumentParser(description="Generate RTP PCAPs from PNG frames")
    p.add_argument("--codec", default=DEFAULT_CODEC, choices=["h264", "h265"])
    p.add_argument("--game", choices=GAMES, help="Single game (default: all games x bandwidths)")
    p.add_argument("--games", nargs="+", choices=GAMES, help="Games for the batch run")
    p.add_argument("--bandwidths", nargs="+", choices=BANDWIDTHS, help="Bandwidths for the batch run")
    p.add_argument("--img-dir", help="PNG frames (single run)")
    p.add_argument("--output", help="Output PCAP (single run)")
    p.add_argument("--output-dir", help="Output folder for the batch run (default: result_pcaps/)")
    p.add_argument("--sync-file", help="Override the commands sync file")
    p.add_argument("--no-commands", action="store_true")
    p.add_argument("--server-ip", default="192.168.0.10")
    p.add_argument("--user-ip", default="192.168.0.20")
    p.add_argument("--server-port", type=int, default=5004)
    p.add_argument("--user-port", type=int, default=5004)
    p.add_argument("--server-cmd-port", type=int, default=5006)
    p.add_argument("--user-cmd-port", type=int, default=5006)
    p.add_argument("--server-mac", default="00:11:22:33:44:55")
    p.add_argument("--user-mac", default="66:77:88:99:aa:bb")
    p.add_argument("--max-payload-size", type=int,
                   help="Max RTP payload in bytes (default: profile's max_payload_size, 1200; "
                        "the real CGReplay replays used 1388)")
    p.add_argument("--frame-clock", choices=["profile", "fixed"], default="profile",
                   help="profile (default): frame pacing of the real CGReplay replay; fixed: 1/fps")
    p.add_argument("--fps", type=int, help="Default: profile's, else 30")
    p.add_argument("--bitrate", help="Encoder bitrate, e.g. 3000k (default: profile's, else 5000k)")
    p.add_argument("--profile", help="Network profile (network_profiles.yaml) or 'none'. "
                                     "Batch default: <game>_<bw>; single default: none")
    p.add_argument("--profile-file")
    p.add_argument("--list-profiles", action="store_true")
    p.add_argument("--capture-point", choices=["gamer", "server"], default="gamer")
    p.add_argument("--intra-frame-model", choices=["template", "ipi"], default="template")
    p.add_argument("--ipi-file", help="DL IPI CSV for --intra-frame-model ipi")
    p.add_argument("--ipi-scale", type=float)
    p.add_argument("--keep-other", action="store_true")
    p.add_argument("--burst-fraction", type=float, default=0.5)
    p.add_argument("--sender-link-mbps", type=float, default=1000.0,
                   help="Sender NIC rate for the minimum gap; 0 disables")
    p.add_argument("--ul-model", choices=["rules", "placeholder"], default="rules")
    p.add_argument("--ul-command-mode", choices=["extra", "carry"], default="extra",
                   help="extra (default): commands sent exactly at their rule time, no added "
                        "latency, on top of the background UL; carry: commands ride the next "
                        "input-clock tick (keeps the real input rate, adds a short wait)")
    p.add_argument("--ul-max-wait-ms", type=float,
                   help="carry mode: max wait for a free input tick before a command goes "
                        "standalone (default: one frame interval)")
    p.add_argument("--no-ul-background", action="store_true",
                   help="Only command packets in the UL (no input/heartbeat/RTCP/STUN)")
    p.add_argument("--impair", nargs="+", metavar="COND",
                   help="Also write impaired copies, e.g. --impair loss:1 jitter:5 loss:2:jitter:10")
    p.add_argument("--impair-seeds", type=int, default=1, help="Copies per condition (seeds 1..N)")
    p.add_argument("--epoch", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    VERBOSE = a.verbose

    if a.list_profiles:
        for name, pr in nt.load_profiles(a.profile_file or nt.PROFILES_FILE).items():
            print(f"{name:16s} {pr.bandwidth_mbps:5g} Mbit/s  enc {pr.encoder_bitrate_kbps} kbps  "
                  f"delay mean {pr.target_mean_delay_ms} ms")
        return

    common = dict(codec=a.codec, server_ip=a.server_ip, user_ip=a.user_ip,
                  server_port=a.server_port, user_port=a.user_port,
                  server_cmd_port=a.server_cmd_port, user_cmd_port=a.user_cmd_port,
                  server_mac=a.server_mac, user_mac=a.user_mac, ipi_file=a.ipi_file,
                  ipi_scale=a.ipi_scale, keep_other=a.keep_other,
                  max_payload_size=a.max_payload_size, fps=a.fps, target_bitrate=a.bitrate,
                  frame_clock=a.frame_clock,
                  sync_file=a.sync_file, include_commands=not a.no_commands,
                  profile_file=a.profile_file, capture_point=a.capture_point,
                  intra_frame_model=a.intra_frame_model, burst_fraction=a.burst_fraction,
                  sender_link_mbps=a.sender_link_mbps, ul_model=a.ul_model,
                  ul_background=not a.no_ul_background, ul_command_mode=a.ul_command_mode,
                  ul_max_wait_ms=a.ul_max_wait_ms, impair_conditions=a.impair,
                  impair_seeds=a.impair_seeds, epoch0=a.epoch, seed=a.seed)

    if a.game or a.img_dir:
        ok = create_rtp_packets(game=a.game or "Fortnite", img_dir=a.img_dir, output_pcap=a.output,
                                profile=a.profile, **common)
        sys.exit(0 if ok else 1)

    failed = []
    for game in (a.games or GAMES):
        for bw in (a.bandwidths or BANDWIDTHS):
            print(f"\n=== {game} {bw} ===")
            try:
                if not create_rtp_packets(game=game, bandwidth_limit=bw, profile=a.profile,
                                          output_dir=a.output_dir, **common):
                    failed.append(f"{game}_{bw}")
            except KeyboardInterrupt:
                sys.exit(1)
    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
