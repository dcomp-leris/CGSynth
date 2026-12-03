# rtp_stream_creation

Build synthetic cloud-gaming PCAPs from PNG frames: H.264/H.265 video over RTP
(downlink, DL) plus the uplink (UL: CGReplay commands and the background
classes seen in the real traces), under a network profile.

| File | Role |
|---|---|
| `rtp_video_packetizer.py` | Encode frames, RTP-packetize, schedule DL/UL, apply network, write PCAP |
| `netem_timeline.py` | Network: bottleneck + queue limit, fixed + distributed delay, jitter, 1-s stacking |
| `network_profiles.yaml` | Profiles per game x bandwidth (+ generic `2Mbit`..`10Mbit`), from the real runs |
| `calibrate_profiles.py` | Regenerates `network_profiles.yaml` from `acm_tomm_experiments/reference_vs_real` |
| `ul_rules.py` / `ul_rules.yaml` | Rule-based UL model fitted on the real FlowSync traces |
| `dl_intraframe.py` / `dl_intraframe_templates.npz` | Intra-frame DL spacing from real frames |
| `rtp_video_extractor.py` | `result_pcaps/*.pcap` -> `result_videos/*.mp4` (payload check) |

## Timing model

1. **DL sender schedule.** Frame *i* starts at `i/fps`; RTP timestamp
   `i*90000/fps`. Inside a frame (`--intra-frame-model`):
   - `template` (default): the arrival shape of a real frame of the same game
     with a similar packet count. Real frames arrive as a few trains of
     back-to-back packets (Forza ~7 trains over ~4.2 ms, Kombat ~4 over
     ~0.6 ms, Fortnite ~6 over ~0.1 ms). The GRU IPIs reproduce the sub-us gaps
     inside trains but do not know where frames start and end, so they cannot
     place the train gaps.
   - `ipi`: DL IPIs from `--ipi-file` (FlowSync generated CSV in seconds, or
     legacy `all_packets.txt`), scaled down if a burst exceeds
     `--burst-fraction` of the frame interval.

   Gaps are floored to the sender NIC serialization time (`--sender-link-mbps`, 1000).
2. **DL network** (`--profile`): FIFO bottleneck at `bandwidth_mbps`, tail drop
   above `queue_limit_ms`. `arrival = depart + fixed_delay_ms + max(0, D_dist + x)`,
   where `x` is AR(1) jitter correlated in time, and packets are never reordered.
   `D_dist` and `jitter_ms` are calibrated so the per-frame DL delay matches the
   real run's mean and std.
3. **UL** (`ul_rules.py`, `--ul-model rules`):
   - The real UL is a few independent clocked classes, not a stream:
     - Xbox games (Forza, Kombat): DTLS input channel (99 and 58 /s), heartbeat
       UDP every 50.2 ms, RTCP, STUN.
     - Fortnite: UDP 10200 every 62.5 ms, RTCP, STUN.
     Each class is a renewal process with the real IPI/size distribution.
   - A command of frame *f* is meant for `arrival(frame f) + phase * frame
     interval`. `phase` comes from the real (UL − last DL frame end) distribution,
     which is close to uniform.
   - `--ul-command-mode carry` (default): the command rides the next free
     input-class tick within `--ul-max-wait-ms` (default: one frame interval).
     Otherwise it is sent standalone. This keeps the input clock's rate and
     periodicity.
   - `extra`: commands are standalone, added on top of the background.
4. **UL network**: same profile, separate queue and jitter.
5. **Capture** (`--capture-point gamer`, as in the real traces): DL is stamped at
   arrival, UL at send. Dropped packets are absent (RTP seq gaps).

Every run writes, next to the PCAP:
- `<pcap>.per_second.csv` (1-s stacking): DL Mbps, UL kbps, packets, completed
  frames, DL delay mean/std, drops.
- `<pcap>.truth.csv`: send/depart/arrival/queue/drop per packet, with its class.

## Usage

```bash
# All games x bandwidths (main layout): frames from
# acm_tomm_experiments/reference_vs_synth/<game>/<bw>_<game>/received_frames,
# profile <game>_<bw>, output result_pcaps/<game>_<bw>_rtp_stream.pcap
python3 rtp_video_packetizer.py
python3 rtp_video_packetizer.py --games Kombat --bandwidths 2Mbit 4Mbit
python3 rtp_video_extractor.py            # result_pcaps -> result_videos

# Single run
python3 rtp_video_packetizer.py --game Forza --img-dir <frames> --profile Forza_6Mbit --output out.pcap
python3 rtp_video_packetizer.py --list-profiles

# Refit the models
python3 calibrate_profiles.py                              # network_profiles.yaml
python3 ul_rules.py fit --flowsync-dir <FlowSync>          # ul_rules.yaml
python3 dl_intraframe.py fit --flowsync-dir <FlowSync>     # dl_intraframe_templates.npz
```

Requirements: `scapy`, `pyyaml`, `numpy`, `ffmpeg` (libx264/libx265); `pandas` for the fit scripts.
