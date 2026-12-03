# rtp_stream_creation

Build a synthetic cloud-gaming PCAP from PNG frames: H.264/H.265 video over RTP
(downlink) plus the CGReplay commands (uplink), optionally under a network
profile (bandwidth, delay, jitter, queue).

| File | Role |
|---|---|
| `rtp_video_packetizer.py` | Encode frames, RTP-packetize, schedule, write PCAP |
| `netem_timeline.py` | Network conditions: bottleneck + delay + jitter -> arrival times, 1-s stacking |
| `network_profiles.yaml` | Profiles per game x bandwidth, calibrated from the real CGReplay runs |
| `calibrate_profiles.py` | Regenerates `network_profiles.yaml` from `acm_tomm_experiments/reference_vs_real` |
| `rtp_video_extractor.py` | PCAP -> video, to check the payload |

## Timing model

1. **Sender schedule.** Frame *i* starts at `i/fps`; RTP timestamp `i*90000/fps`.
   Inside a frame, packets are spaced by the downlink IPIs from `--ipi-file`
   (FlowSync generated CSV, seconds; or legacy `all_packets.txt`). If a
   frame's burst would exceed `--burst-fraction` of the frame interval, its IPIs
   are scaled down proportionally.
2. **Uplink commands** (`CGReplay/player/syncs/sync_<game>.txt`) get their own
   SSRC/seq/ports and are sent at their frame's start plus a uniform gap within
   one frame interval. This placeholder will be replaced by the fitted UL rules.
3. **Network** (`--profile`), per direction:
   - bottleneck FIFO at `bandwidth_mbps`; tail drop when queueing > `queue_limit_ms`
   - `arrival = depart + fixed_delay_ms + max(0, D_dist + x)`, where
     `fixed_delay_ms` is the constant part and `D_dist + x` the distributed part;
     `x` is AR(1) jitter (std `jitter_ms`, correlation time `jitter_tau_ms`)
   - no reordering (`arrival_j >= arrival_{j-1}`)
   - with `target_mean_delay_ms` / `target_std_delay_ms`, `D_dist` and
     `jitter_ms` are calibrated so the per-frame DL delay (last packet arrival -
     frame send) matches the real runs
4. **Capture point** (`--capture-point`, default `gamer`, like the real traces):
   DL packets are stamped at arrival, UL packets at send. Dropped packets are
   not in the PCAP (they show as RTP seq gaps).
5. **1-second stacking.** `<pcap>.per_second.csv` has, per second: DL Mbps,
   UL kbps, packets, completed frames, DL delay mean/std, drops.

Every run also writes `<pcap>.truth.csv` with send/depart/arrival/queue/drop
per packet.

## Usage

```bash
python3 rtp_video_packetizer.py --list-profiles

# Kombat frames under the real 4 Mbit conditions (encoder bitrate from the profile)
python3 rtp_video_packetizer.py --game Kombat --profile Kombat_4Mbit \
    --img-dir <frames_dir> \
    --ipi-file <FlowSync>/data/generated/Kombat_DL_synthetic_downlink_only.csv \
    --output result_pcaps/Kombat_4Mbit.pcap

# No network (sender-side times), fixed encoder bitrate
python3 rtp_video_packetizer.py --game Forza --img-dir <frames_dir> --bitrate 3000k

# Regenerate the profiles from the real runs (they live on main)
git worktree add ../cgs-main main
python3 calibrate_profiles.py --tomm-dir ../cgs-main/acm_tomm_experiments/reference_vs_real
```

Requirements: `scapy`, `pyyaml`, `ffmpeg` (with libx264/libx265); `pandas` for
`calibrate_profiles.py`.
