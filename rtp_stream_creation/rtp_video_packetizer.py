"""
RTP video packetizer for CGSynth.

Reads PNG frames, encodes them as one H.264/H.265 stream, packetizes the NAL
units into RTP and writes a PCAP. The payload path (encoding, NAL splitting,
FU-A fragmentation) is unchanged in spirit; this version fixes the timing:

  * every packet gets a PCAP timestamp (before, only SPS/PPS had one, so the
    PCAP time of video/command packets was the script's wall clock and the
    1-second throughput was meaningless);
  * frames are anchored to the frame clock: frame i is sent at t0 + i/fps and
    its packets are spaced by the downlink IPIs inside the frame;
  * the RTP timestamp advances per frame (i * 90000 / fps) instead of staying 0;
  * uplink commands get their own SSRC, sequence space and IPs/ports (before,
    they shared the video SSRC and seq counter, which made fake seq gaps);
  * seconds and RTP ticks are no longer mixed;
  * IPI files: FlowSync generated CSVs (header "IPI", seconds) and the legacy
    all_packets.txt (IPI,PS,FS,Class) are both supported; legacy "Other" rows
    are dropped by default;
  * the encoder emits access unit delimiters, so frames are split correctly;
  * packets are sorted by time before writing, and a ground-truth CSV is
    written next to the PCAP.

Network conditions: with --profile <name> (see network_profiles.yaml) the
schedule goes through netem_timeline.py (bottleneck FIFO + queue limit, fixed +
distributed delay, correlated jitter, no reordering). PCAP times are then the
times seen at --capture-point (gamer: DL at arrival, UL at send; like the real
traces). Dropped packets are left out of the PCAP (RTP seq gaps). A per-second
CSV (Mbps, pkts, frames, delay, drops) is written next to the PCAP.
Without --profile, PCAP times are sender-side times (no network).
"""

from pathlib import Path
import argparse
import csv
import itertools
import math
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

DEFAULT_CODEC = "h264"
MAX_PAYLOAD_SIZE_LIMIT = 1400
RTP_CLOCK_RATE = 90000  # Hz

VIDEO_SSRC = 0x00003039   # 12345, kept from the previous version
COMMAND_SSRC = 0x0000D431  # 54321, separate stream for uplink commands
VIDEO_PT = 96
COMMAND_PT = 97
HEADER_BYTES = 14 + 20 + 8 + 12  # Ethernet + IPv4 + UDP + RTP

REPO_ROOT = Path(__file__).resolve().parent.parent
GAMES = ("Kombat", "Fortnite", "Forza")

VERBOSE = False


def log(msg):
    if VERBOSE:
        print(msg)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def default_sync_file(game):
    return REPO_ROOT / "CGReplay" / "player" / "syncs" / f"sync_{game.lower()}.txt"


def read_commands(sync_file):
    """Return {frame_id: [encrypted_command, ...]} from a CGReplay sync file."""
    commands = defaultdict(list)
    sync_file = Path(sync_file)
    if not sync_file.exists():
        print(f"Warning: {sync_file} does not exist. Continuing without commands.")
        return commands

    print(f"Reading commands from: {sync_file}")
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
    print(f"Loaded {sum(len(v) for v in commands.values())} commands "
          f"for {len(commands)} frames")
    return commands


def load_ipi_values(ipi_file, ipi_scale=None, keep_other=False):
    """
    Load downlink IPIs in seconds.

    Supported formats (auto-detected from the header):
      * FlowSync generated CSV: header 'IPI', values already in seconds.
      * Legacy all_packets.txt: header 'IPI,PS,FS,Class'. Values are divided
        by 1e5 (the factor used so far) and rows with Class != 'CG' are dropped
        unless keep_other is set.
    ipi_scale overrides the factor (seconds = value * ipi_scale).
    """
    fallback = [1.0 / 30 / 40] * 100  # ~40 packets per frame at 30 fps
    ipi_file = Path(ipi_file) if ipi_file else None
    if ipi_file is None or not ipi_file.exists():
        print(f"Warning: IPI file {ipi_file} does not exist. Using default values.")
        return fallback

    ipis = []
    dropped_other = 0
    with open(ipi_file, "r") as fh:
        reader = csv.reader(fh)
        header = next(reader, None) or []
        header = [h.strip() for h in header]
        legacy = "Class" in header
        class_col = header.index("Class") if legacy else None
        scale = ipi_scale if ipi_scale is not None else (1e-5 if legacy else 1.0)

        for row_num, row in enumerate(reader, start=2):
            if not row:
                continue
            if legacy and not keep_other and row[class_col].strip() != "CG":
                dropped_other += 1
                continue
            try:
                ipi = float(row[0]) * scale
            except (ValueError, IndexError) as exc:
                print(f"Skipping invalid row {row_num}: {row} - {exc}")
                continue
            if ipi > 0:
                ipis.append(ipi)

    if not ipis:
        print("No valid IPI values found. Using default values.")
        return fallback

    fmt = "legacy all_packets" if legacy else "FlowSync IPI"
    print(f"Loaded {len(ipis)} IPI values ({fmt}, scale={scale:g}"
          + (f", dropped {dropped_other} non-CG rows" if dropped_other else "") + ")")
    return ipis


# --------------------------------------------------------------------------
# Encoding (payload path; only change vs. before: AUDs + image2 input so the
# frame split works)
# --------------------------------------------------------------------------

def _split_annexb(data):
    """Split an Annex-B byte stream into NAL units (start codes removed)."""
    nalus = []
    i, n = 0, len(data)
    starts = []
    while i < n - 2:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                starts.append((i, 3)); i += 3; continue
            if i < n - 3 and data[i + 2] == 0 and data[i + 3] == 1:
                starts.append((i, 4)); i += 4; continue
        i += 1
    for k, (pos, sc_len) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else n
        nal = data[pos + sc_len:end]
        if nal:
            nalus.append(nal)
    return nalus

'''
def encode_images_to_video(img_dir, codec=DEFAULT_CODEC, fps=30, target_bitrate="5M"):
    """
    Encode PNG frames into one stream and return (parameter_sets, frames),
    where frames is a list of lists of NAL units (one list per picture).
    """
    assert codec in ("h264", "h265"), "Codec must be 'h264' or 'h265'"
    img_dir = Path(img_dir)
    image_files = sorted(img_dir.glob("*.png"))
    if not image_files:
        raise RuntimeError(f"No PNG files found in {img_dir}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed or not in PATH")

    print(f"Found {len(image_files)} PNG files to encode")
    temp_dir = tempfile.mkdtemp()
    encoded_path = os.path.join(temp_dir, "out." + ("h264" if codec == "h264" else "hevc"))
    try:
        # Consecutive links so gaps in frame numbering don't stop the image2 demuxer
        for idx, img in enumerate(image_files):
            link = Path(temp_dir) / f"frame_{idx:06d}.png"
            try:
                link.symlink_to(img.absolute())
            except OSError:
                shutil.copy2(img, link)

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(Path(temp_dir) / "frame_%06d.png"),
            "-frames:v", str(len(image_files)),
            "-pix_fmt", "yuv420p",
            "-c:v", "libx264" if codec == "h264" else "libx265",
            "-profile:v", "main",
            "-preset", "veryfast",
            "-tune", "zerolatency",
            "-b:v", target_bitrate,
            "-maxrate", target_bitrate,
            "-bufsize", "2M",
            "-g", "60",
            "-keyint_min", "60",
            "-sc_threshold", "40",
            "-bf", "0",
            "-refs", "1",
        ]
        if codec == "h264":
            cmd += ["-level", "4.1", "-x264-params", "aud=1"]
        else:
            cmd += ["-x265-params", "aud=1"]
        cmd += ["-f", "h264" if codec == "h264" else "hevc", encoded_path]

        print(f"Encoding {len(image_files)} frames as video stream...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg encoding failed: {res.stderr.strip()}")

        with open(encoded_path, "rb") as fh:
            data = fh.read()
        if not data:
            raise RuntimeError("No data generated from encoding")
        print(f"Encoded video size: {len(data)} bytes")

        nalus = _split_annexb(data)
        frames, current, param_sets = [], [], []
        for idx, nalu in enumerate(nalus):
            if codec == "h264":
                t = nalu[0] & 0x1F
                log(f"NAL {idx}: type={t}, size={len(nalu)} bytes")
                if t in (7, 8):          # SPS, PPS
                    if nalu not in param_sets:
                        param_sets.append(nalu)
                    continue
                if t == 9:               # AUD = new access unit
                    if current:
                        frames.append(current); current = []
                    continue
                if t in (1, 5, 6):       # slices, SEI
                    current.append(nalu)
            else:
                t = (nalu[0] >> 1) & 0x3F
                log(f"NAL {idx}: type={t}, size={len(nalu)} bytes")
                if t in (32, 33, 34):    # VPS, SPS, PPS
                    if nalu not in param_sets:
                        param_sets.append(nalu)
                    continue
                if t == 35:              # AUD
                    if current:
                        frames.append(current); current = []
                    continue
                if t <= 31 or t in (39, 40):  # slices, SEI
                    current.append(nalu)
        if current:
            frames.append(current)

        print(f"Extracted {len(frames)} frames with {len(param_sets)} parameter sets "
              f"(expected {len(image_files)} frames)")
        if len(frames) != len(image_files):
            print("WARNING: frame count mismatch between PNGs and encoded pictures")
        return param_sets, frames
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# RTP packetization (payload only; timing is decided by the scheduler)
# --------------------------------------------------------------------------

def fragment_nalu(nalu, max_payload_size, codec=DEFAULT_CODEC):
    """Return the RTP payloads for one NAL unit (single NAL or FU-A)."""
    if len(nalu) <= max_payload_size:
        return [nalu]
    if codec != "h264":
        # H.265 FU (RFC 7798): 2-byte payload header + 1-byte FU header
        nal_type = (nalu[0] >> 1) & 0x3F
        ph = bytes([(nalu[0] & 0x81) | (49 << 1), nalu[1]])
        body, chunk = nalu[2:], max_payload_size - 3
        out = []
        for off in range(0, len(body), chunk):
            s = 1 if off == 0 else 0
            e = 1 if off + chunk >= len(body) else 0
            out.append(ph + bytes([(s << 7) | (e << 6) | nal_type]) + body[off:off + chunk])
        return out
    nal_type = nalu[0] & 0x1F
    nri = (nalu[0] >> 5) & 0x03
    body, chunk = nalu[1:], max_payload_size - 2
    out = []
    for off in range(0, len(body), chunk):
        s = 1 if off == 0 else 0
        e = 1 if off + chunk >= len(body) else 0
        out.append(bytes([(nri << 5) | 28, (s << 7) | (e << 6) | nal_type]) + body[off:off + chunk])
    return out


def frame_payloads(frame_nalus, max_payload_size, codec):
    """List of (payload, marker) for one picture; marker on its last packet."""
    out = []
    for nalu in frame_nalus:
        for frag in fragment_nalu(nalu, max_payload_size, codec):
            out.append([frag, 0])
    if out:
        out[-1][1] = 1
    return out


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------

def intra_frame_offsets(n_packets, ipi_cycler, frame_interval, burst_fraction):
    """
    Send offsets (s, relative to the frame start) for the packets of one frame.

    The first packet goes at the frame start; the next ones are spaced by the
    downlink IPIs. If the burst would run past burst_fraction * frame_interval,
    the frame's IPIs are scaled down proportionally (pattern kept, frame clock
    respected), so frames never overlap or drift.
    """
    if n_packets <= 0:
        return []
    gaps = [next(ipi_cycler) for _ in range(n_packets - 1)]
    total = sum(gaps)
    limit = burst_fraction * frame_interval
    if total > limit > 0:
        k = limit / total
        gaps = [g * k for g in gaps]
    offsets, t = [0.0], 0.0
    for g in gaps:
        t += g
        offsets.append(t)
    return offsets


def build_schedule(param_sets, frames, commands, ipis, fps, max_payload_size,
                   codec, burst_fraction, seed):
    """
    Return a list of packet records (dicts) with sender-side times in seconds
    from stream start. Directions: 'DL' video, 'UL' command.
    """
    rng = random.Random(seed)
    ipi_cycler = itertools.cycle(ipis)
    frame_interval = 1.0 / fps
    records = []
    video_seq = 0
    cmd_seq = 0

    for frame_index, frame_nalus in enumerate(frames, start=1):
        frame_start = (frame_index - 1) * frame_interval
        rtp_ts = ((frame_index - 1) * RTP_CLOCK_RATE // fps) & 0xFFFFFFFF

        payloads = frame_payloads(frame_nalus, max_payload_size, codec)
        if frame_index == 1 and param_sets:
            # Parameter sets go right before the first picture, same RTP ts
            ps = [[p, 0] for nalu in param_sets
                  for p in fragment_nalu(nalu, max_payload_size, codec)]
            payloads = ps + payloads

        offsets = intra_frame_offsets(len(payloads), ipi_cycler,
                                      frame_interval, burst_fraction)
        for (payload, marker), off in zip(payloads, offsets):
            records.append(dict(direction="DL", t=frame_start + off, ssrc=VIDEO_SSRC,
                                pt=VIDEO_PT, seq=video_seq % 65536, rtp_ts=rtp_ts,
                                marker=marker, payload=payload, frame_id=frame_index,
                                wire_len=HEADER_BYTES + len(payload)))
            video_seq += 1
        log(f"Frame {frame_index}/{len(frames)}: {len(payloads)} pkts")

        # Uplink commands of this frame. Placeholder rule until the fitted UL
        # generator lands: the real traces show the gap from the frame to the
        # UL packet is close to uniform over one frame interval.
        for command in commands.get(frame_index, []):
            t_cmd = frame_start + rng.uniform(0.0, frame_interval)
            records.append(dict(direction="UL", t=t_cmd, ssrc=COMMAND_SSRC,
                                pt=COMMAND_PT, seq=0,
                                rtp_ts=int(t_cmd * RTP_CLOCK_RATE) & 0xFFFFFFFF,
                                marker=1, payload=command.encode(),
                                frame_id=frame_index,
                                wire_len=HEADER_BYTES + len(command.encode())))

    # Command seq numbers follow time order (they were drawn per frame)
    for rec in sorted((r for r in records if r["direction"] == "UL"), key=lambda r: r["t"]):
        rec["seq"] = cmd_seq % 65536
        cmd_seq += 1

    records.sort(key=lambda r: (r["t"], r["direction"] != "DL"))
    return records


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_outputs(records, output_pcap, epoch0, net, capture_point="gamer"):
    """
    Build Scapy packets with PCAP time = epoch0 + capture time, sorted by that
    time; dropped packets are left out. Write PCAP + ground-truth CSV.
    """
    seen = []
    for r in records:
        ct = nt.capture_time(r, capture_point)
        r["capture_t"] = ct
        if ct is not None:
            seen.append(r)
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
            l4 = UDP(sport=net["user_cmd_port"], dport=net["server_cmd_port"])
        rtp = RTP(version=2, padding=0, extension=0, marker=r["marker"],
                  payload_type=r["pt"], sequence=r["seq"], timestamp=r["rtp_ts"],
                  sourcesync=r["ssrc"]) / Raw(load=r["payload"])
        pkt = l2 / l3 / l4 / rtp
        pkt.time = epoch0 + r["capture_t"]
        packets.append(pkt)

    output_pcap = Path(output_pcap)
    output_pcap.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(packets)} packets to {output_pcap} (capture point: {capture_point})")
    wrpcap(str(output_pcap), packets, nano=True)

    truth = output_pcap.with_suffix(".truth.csv")
    fmt = lambda v: "" if v is None else f"{v:.9f}"
    with open(truth, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["direction", "ssrc", "pt", "seq", "rtp_ts", "marker", "frame_id",
                    "wire_len", "send_t", "depart_t", "arrival_t", "queue_delay",
                    "dropped", "pcap_time"])
        for r in sorted(records, key=lambda r: r["t"]):
            w.writerow([r["direction"], r["ssrc"], r["pt"], r["seq"], r["rtp_ts"],
                        r["marker"], r["frame_id"], r["wire_len"], fmt(r["t"]),
                        fmt(r.get("depart")), fmt(r.get("arrival")),
                        fmt(r.get("queue_delay")), int(bool(r.get("dropped"))),
                        "" if r["capture_t"] is None else f"{epoch0 + r['capture_t']:.9f}"])
    print(f"Ground truth written to {truth}")
    return output_pcap


def create_rtp_packets(codec=DEFAULT_CODEC,
                       server_ip="192.168.0.10", user_ip="192.168.0.20",
                       server_port=5004, user_port=5004,
                       server_cmd_port=5006, user_cmd_port=5006,
                       server_mac="00:11:22:33:44:55", user_mac="66:77:88:99:aa:bb",
                       img_dir=None, ipi_file=None, ipi_scale=None, keep_other=False,
                       max_payload_size=1200, fps=None, target_bitrate=None,
                       game="Kombat", sync_file=None, include_commands=True,
                       burst_fraction=0.5, epoch0=0.0, seed=1, output_pcap=None,
                       profile=None, profile_file=None, capture_point="gamer"):
    img_dir = Path(img_dir) if img_dir else (
        REPO_ROOT / "frame_gen" / "rescaling" / "downscaled_original_frames_from_1920_1080_to_1280_720")
    ipi_file = Path(ipi_file) if ipi_file else REPO_ROOT / "rtp_stream_creation" / "all_packets.txt"
    prof = None
    if profile:
        prof = nt.get_profile(profile, profile_file or nt.PROFILES_FILE)
        print(f"Network profile {prof.name}: {prof.bandwidth_mbps:g} Mbit/s, "
              f"fixed delay {prof.fixed_delay_ms:g} ms ({prof.source})")
        if target_bitrate is None and prof.encoder_bitrate_kbps:
            target_bitrate = f"{int(prof.encoder_bitrate_kbps)}k"
        if fps is None and prof.fps:
            fps = int(prof.fps)
    fps = fps or 30
    target_bitrate = target_bitrate or "5000k"
    print(f"Encoder: {target_bitrate} at {fps} fps")
    suffix = f"_{prof.name}" if prof else ""
    output_pcap = Path(output_pcap) if output_pcap else Path(f"rtp_stream_{codec}_{game}{suffix}.pcap")

    if not img_dir.exists():
        print(f"Error: Image directory {img_dir} does not exist.")
        return False

    commands = defaultdict(list)
    if include_commands:
        commands = read_commands(sync_file or default_sync_file(game))

    ipis = load_ipi_values(ipi_file, ipi_scale=ipi_scale, keep_other=keep_other)
    param_sets, frames = encode_images_to_video(img_dir, codec, fps, target_bitrate)
    if not frames:
        print("Error: No frames generated from video encoding")
        return False

    records = build_schedule(param_sets, frames, commands, ipis, fps,
                             max_payload_size, codec, burst_fraction, seed)
    net = dict(server_ip=server_ip, user_ip=user_ip, server_port=server_port,
               user_port=user_port, server_cmd_port=server_cmd_port,
               user_cmd_port=user_cmd_port, server_mac=server_mac, user_mac=user_mac)
    if prof:
        stats = nt.apply_network(records, prof, seed=seed)
        print("Network: frame delay mean {frame_delay_mean_ms:.2f} ms (target {t}), "
              "std {frame_delay_std_ms:.2f} ms (target {ts}), p95 {frame_delay_p95_ms:.2f} ms; "
              "distributed delay mean {mean_extra_delay_ms:.2f} ms, jitter "
              "{effective_jitter_ms:.2f} ms; DL drops {dl_drops} ({dl_loss_pct:.2f}%), "
              "UL drops {ul_drops}".format(t=prof.target_mean_delay_ms,
                                          ts=prof.target_std_delay_ms, **stats))
    else:
        capture_point = "gamer"  # no network: capture time == send time
    write_outputs(records, output_pcap, epoch0, net, capture_point)

    rows = nt.stack_per_second(records, capture_point)
    per_sec = nt.write_per_second_csv(rows, Path(output_pcap).with_suffix(".per_second.csv"))
    n_dl = sum(r["direction"] == "DL" for r in records)
    print(f"Done: {n_dl} DL + {len(records) - n_dl} UL packets "
          f"({len(frames)} frames at {fps} fps); per-second stats in {per_sec}")
    for r in rows:
        print(f"  second {r['second']:4d}: DL {r['dl_mbps']:7.3f} Mbps | UL {r['ul_kbps']:7.2f} kbps"
              f" | frames {r['dl_frames_done']:3d} | delay {r['dl_delay_mean_ms']:6.2f} ms"
              f" | drops {r['dl_drops']}")
    return True


def main():
    global VERBOSE
    p = argparse.ArgumentParser(description="Generate an RTP PCAP from PNG frames")
    p.add_argument("--codec", default=DEFAULT_CODEC, choices=["h264", "h265"])
    p.add_argument("--game", default="Kombat", choices=GAMES,
                   help="Selects the CGReplay sync file (default: Kombat)")
    p.add_argument("--sync-file", help="Override the commands sync file")
    p.add_argument("--no-commands", action="store_true", help="Do not add UL commands")
    p.add_argument("--server-ip", default="192.168.0.10")
    p.add_argument("--user-ip", default="192.168.0.20")
    p.add_argument("--server-port", type=int, default=5004, help="Video source port")
    p.add_argument("--user-port", type=int, default=5004, help="Video destination port")
    p.add_argument("--server-cmd-port", type=int, default=5006, help="Command destination port")
    p.add_argument("--user-cmd-port", type=int, default=5006, help="Command source port")
    p.add_argument("--server-mac", default="00:11:22:33:44:55")
    p.add_argument("--user-mac", default="66:77:88:99:aa:bb")
    p.add_argument("--img-dir", help="Directory containing PNG frames")
    p.add_argument("--ipi-file", help="DL IPI CSV (FlowSync 'IPI' in seconds, or legacy all_packets.txt)")
    p.add_argument("--ipi-scale", type=float,
                   help="Multiply IPI values by this to get seconds (default: auto, 1 or 1e-5 for legacy)")
    p.add_argument("--keep-other", action="store_true",
                   help="Legacy IPI file: keep rows whose Class is not CG")
    p.add_argument("--max-payload-size", type=int, default=1200)
    p.add_argument("--fps", type=int, help="Frame rate (default: profile's, else 30)")
    p.add_argument("--bitrate", help="Encoder target bitrate, e.g. 3000k "
                                     "(default: profile's encoder_bitrate_kbps, else 5000k)")
    p.add_argument("--profile", help="Network profile from network_profiles.yaml, "
                                     "e.g. Kombat_4Mbit or 4Mbit (default: no network)")
    p.add_argument("--profile-file", help="Alternative profiles YAML")
    p.add_argument("--capture-point", choices=["gamer", "server"], default="gamer",
                   help="Where the PCAP is captured (default: gamer, like the real traces)")
    p.add_argument("--list-profiles", action="store_true", help="List profiles and exit")
    p.add_argument("--burst-fraction", type=float, default=0.5,
                   help="Max share of the frame interval a frame's packet burst may use")
    p.add_argument("--epoch", type=float, default=0.0,
                   help="PCAP time of the first packet (Unix seconds)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", help="Output PCAP path")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    VERBOSE = args.verbose
    if args.list_profiles:
        for name, pr in nt.load_profiles(args.profile_file or nt.PROFILES_FILE).items():
            print(f"{name:16s} {pr.bandwidth_mbps:5g} Mbit/s  enc {pr.encoder_bitrate_kbps} kbps  "
                  f"delay mean {pr.target_mean_delay_ms} ms  ({pr.source})")
        sys.exit(0)

    if args.max_payload_size > MAX_PAYLOAD_SIZE_LIMIT:
        print(f"Warning: max payload {args.max_payload_size} > {MAX_PAYLOAD_SIZE_LIMIT}; using the limit.")
        args.max_payload_size = MAX_PAYLOAD_SIZE_LIMIT
    if not 0 < args.burst_fraction <= 1:
        p.error("--burst-fraction must be in (0, 1]")

    ok = create_rtp_packets(
        codec=args.codec, server_ip=args.server_ip, user_ip=args.user_ip,
        server_port=args.server_port, user_port=args.user_port,
        server_cmd_port=args.server_cmd_port, user_cmd_port=args.user_cmd_port,
        server_mac=args.server_mac, user_mac=args.user_mac,
        img_dir=args.img_dir, ipi_file=args.ipi_file, ipi_scale=args.ipi_scale,
        keep_other=args.keep_other, max_payload_size=args.max_payload_size,
        fps=args.fps, target_bitrate=args.bitrate, game=args.game,
        sync_file=args.sync_file, include_commands=not args.no_commands,
        burst_fraction=args.burst_fraction, epoch0=args.epoch, seed=args.seed,
        output_pcap=args.output, profile=args.profile,
        profile_file=args.profile_file, capture_point=args.capture_point)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
