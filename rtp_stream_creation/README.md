# CGSynth PCAP generator — quick guide

This folder turns game frames (PNG) into a **synthetic cloud-gaming PCAP**: video
over RTP (downlink) plus the player's uplink, under a network profile. It can
also add **loss and jitter**, and **compare** synthetic PCAPs with the real
CGReplay replays.

All commands below are run from this folder:

```bash
cd CGSynthQoE/rtp_stream_creation
```

---

## 1. Install (once)

```bash
pip install scapy pyyaml numpy pandas
ffmpeg -version          # must exist, with libx264
```

---

## 2. Make the synthetic PCAPs

### All games × all bandwidths (one command)

```bash
python3 rtp_video_packetizer.py --output-dir my_pcaps
```

- **Input frames:** `../acm_tomm_experiments/reference_vs_synth/<Game>/<BW>_<Game>/received_frames/`
- **Network profile:** `<Game>_<BW>` from `network_profiles.yaml`, for example `Kombat_4Mbit`.
- **Output:** `my_pcaps/<Game>_<BW>_rtp_stream.pcap`, 15 files in about 40 s.

Without `--output-dir`, the files go to `result_pcaps/`. That overwrites the
PCAPs stored there in git.

### Only some games or bandwidths

```bash
python3 rtp_video_packetizer.py --games Kombat Forza --bandwidths 2Mbit 10Mbit --output-dir my_pcaps
```

### One run with your own frames

```bash
python3 rtp_video_packetizer.py --game Kombat --img-dir /path/to/frames \
    --profile Kombat_4Mbit --output my_pcaps/kombat_test.pcap
```

To see every available profile:

```bash
python3 rtp_video_packetizer.py --list-profiles
```

### What you get for each PCAP

| File | Content |
|---|---|
| `X.pcap` | The synthetic trace: open it in Wireshark |
| `X.per_second.csv` | Per second: DL Mbps, UL kbps, packets, frames, delay, drops |
| `X.truth.csv` | Per packet: send time, arrival time, queue delay, dropped yes/no |

---

## 3. Add loss and/or jitter

### Option A: while generating

```bash
python3 rtp_video_packetizer.py --games Kombat --bandwidths 4Mbit --output-dir my_pcaps \
    --impair loss:1 loss:2 jitter:5 jitter:10 --impair-seeds 3
```

This writes extra files such as `Kombat_4Mbit_rtp_stream_loss1_seed1.pcap` and
`..._jitter5_seed2.pcap`. Conditions can be combined, for example `loss:1:jitter:5`.

### Option B: on any existing PCAP (real or synthetic)

```bash
python3 impair_pcap.py IN.pcap OUT.pcap --loss 1 --seed 1
python3 impair_pcap.py IN.pcap OUT.pcap --jitter-ms 5 --seed 1
python3 impair_pcap.py IN.pcap OUT.pcap --loss 2 --jitter-ms 10 --seed 3
```

How the impairments work:
- **Loss:** each packet is dropped independently with probability *p* (percent).
- **Jitter:** each packet gets an extra delay `max(0, J + N(0, J))`, like `netem delay J J`.
  Packet order is kept; use `--allow-reorder` to let packets overtake each other.
- **Which packets:** `--apply` chooses `all` (default), `dl`, `ul` or `video`.
- **Same settings and seed = same random draws.** That is what makes the real and
  synthetic results comparable ("matched").
- **Stats:** every output also gets `OUT.pcap.impair.json` with packets lost and
  incomplete frames.

---

## 4. Compare synthetic vs real

The real CGReplay replays are in
`../acm_tomm_experiments/reference_vs_real/<Game>/<BW>_<Game>/output.pcap`.

### Quick check of one pair (no impairment)

```bash
python3 compare_pcaps.py pair \
    ../acm_tomm_experiments/reference_vs_real/Kombat/4Mbit_Kombat/output.pcap \
    my_pcaps/Kombat_4Mbit_rtp_stream.pcap
```

### Robustness table (jitter + loss, 3 seeds), like the TOMM appendix

```bash
# one pair
python3 compare_pcaps.py robustness --game Kombat --bw 4Mbit --synth-dir my_pcaps --out results

# all 15 pairs, plus one summary table over all of them (about 2.5 min)
python3 compare_pcaps.py robustness --all --synth-dir my_pcaps --out results
```

Output:

| File | Content |
|---|---|
| `results/<Game>_<BW>/table.md` | Table for that pair: mean ± std over the seeds |
| `results/<Game>_<BW>/results.csv` | Every condition and seed |
| `results/summary.md` | One table over all pairs (with `--all`) |

The default conditions are baseline, jitter 5 and 10 ms, and loss 0.5, 1 and 2 %.
To choose your own, use `--conditions baseline loss:1 jitter:5 loss:2:jitter:10`.
To also keep every impaired PCAP, add `--keep-pcaps`.

You can compare any two PCAPs, for example the paper's CGReplay-replayed synthetic trace:

```bash
python3 compare_pcaps.py robustness \
    --real  ../acm_tomm_experiments/reference_vs_real/Kombat/4Mbit_Kombat/output.pcap \
    --synth ../acm_tomm_experiments/reference_vs_synth/Kombat/4Mbit_Kombat/output.pcap --out results
```

### What the metrics mean

All metrics use the RTP video flow of each PCAP, which is found automatically.

| Metric | Meaning |
|---|---|
| IPG WD | Wasserstein distance between the real and synthetic inter-packet gaps (ms); lower = more similar |
| Jitter error | \|mean J_real − mean J_synth\|, where J_i = \|IPG_i − IPG_{i−1}\| (ms) |
| IFG WD | Wasserstein distance between the inter-frame gaps; a frame's time = arrival of its last packet (ms) |
| Incomplete frames | % of frames that lost at least one packet, for the real and the synthetic trace |

---

## 5. Useful options (`rtp_video_packetizer.py`)

| Option | Default | What it does |
|---|---|---|
| `--profile NAME` / `none` | `<Game>_<BW>` in batch mode | Network: bandwidth, delay, jitter, encoder bitrate, frame pacing |
| `--frame-clock profile\|fixed` | `profile` | Frame pacing of the real replay (about 16–21 fps), or a fixed `1/fps` |
| `--bitrate 3000k` | from the profile | Encoder bitrate |
| `--max-payload-size 1200` | 1200 (`max_payload_size` in `network_profiles.yaml`) | RTP payload size; the real replays used 1388 |
| `--capture-point gamer\|server` | `gamer` | Where the PCAP is "captured". Gamer: DL at arrival, UL at send, like the real traces |
| `--intra-frame-model template\|ipi` | `template` | Packet spacing inside a frame: from real frames, or from GRU IPIs (`--ipi-file`) |
| `--ul-command-mode extra\|carry` | `extra` | Commands sent at once (lowest latency), or riding the next input-channel packet |
| `--no-ul-background` | off | Uplink with commands only (no input channel, heartbeat, RTCP or STUN) |
| `--no-commands` | off | No command packets |
| `--seed N` | 1 | Change the random draws |

---

## 6. How the trace is built (short version)

1. **Video frames** are encoded with H.264, cut into RTP packets of at most
   1200 B of payload, and sent on the real replay's frame clock.
   Packets inside a frame follow the arrival shape of a real frame of the same game.
2. **Network:** a queue at the profile's bandwidth (drops when it is full), plus a
   fixed delay and a distributed delay with correlated jitter. Packets are never
   reordered. Delay mean and std are calibrated to the real runs.
3. **Uplink:**
   - Background classes fitted on the real traces: input channel, heartbeat
     (50 ms / 62.5 ms), RTCP and STUN.
   - Commands from `CGReplay/player/syncs/sync_<game>.txt`. Each one is sent after
     its frame reaches the player, at a gap drawn from the real "last frame →
     uplink" distribution.
4. **Capture:** downlink packets are stamped when they arrive at the player, uplink
   packets when they are sent.

## 7. Reference result (all 15 pairs, 3 seeds)

Real CGReplay replays vs the new synthetic PCAPs, from
`compare_pcaps.py robustness --all` with default settings:

| Condition | IPG WD (ms) | Jitter error (ms) | IFG WD (ms) | Incomplete frames: real/synthetic (%) |
|---|---|---|---|---|
| Baseline | 1.260 ± 0.910 | 1.171 ± 1.225 | 10.37 ± 1.89 | 0.00 / 0.00 |
| Jitter 5 ms | 0.807 ± 0.675 | 0.998 ± 0.994 | 9.73 ± 2.09 | 0.00 / 0.00 |
| Jitter 10 ms | 0.712 ± 0.583 | 0.942 ± 0.910 | 9.32 ± 2.54 | 0.00 / 0.00 |
| Loss 0.5% | 1.261 ± 0.891 | 1.178 ± 1.206 | 10.37 ± 1.84 | 7.81 / 8.37 |
| Loss 1% | 1.260 ± 0.892 | 1.176 ± 1.213 | 10.37 ± 1.84 | 14.94 / 14.93 |
| Loss 2% | 1.260 ± 0.894 | 1.176 ± 1.221 | 10.36 ± 1.84 | 24.79 / 25.63 |

## 8. What was fixed

The full list, with explanations, is at the top of `rtp_video_packetizer.py`
("FIX LOG"). Each fix is also tagged in the code: `grep -n "FIX F" *.py`.

| ID | Problem before | Now |
|---|---|---|
| F1 | Only SPS/PPS had a PCAP time; the rest had wall-clock time, so throughput was meaningless | Every packet has its PCAP time |
| F2 | Seconds and RTP ticks were mixed for commands | Seconds everywhere; RTP ts derived once |
| F3 | The RTP timestamp was always 0 | RTP ts follows the frame send time |
| F4 | Commands shared the video SSRC and seq, which created fake losses | Own SSRC, seq and ports |
| F5 | IPI file units were unclear and it mixed in "Other" rows | Format auto-detected; non-CG rows dropped |
| F6 | No network was applied | Profiles: bandwidth, delay, jitter and queue, calibrated to the real runs |
| F7 | No frame clock, so the fps drifted | Packets are anchored to frames |
| F8 | Packets were not sorted by time | Sorted by capture time |
| F9 | Missing AUDs could merge every frame into one | `aud=1` in the encoder |
| F10 | Wrong sync-file path, and Kombat only | Path chosen per game |
| F11 | The uplink was learned as a stream, which fails | Rule-based uplink fitted on the real traces |
| F12 | GRU IPIs cannot place the gaps inside a frame | Spacing copied from real frames |
| F13 | 30 fps vs the replays' real 16–21 fps | Real replay frame clock |
| F14 | Packet size | 1200 B by default (YAML) |
| F15 | Background UDP could be mistaken for video RTP | Payload marked as non-RTP |

## 9. Refit the models (only if the data changes)

```bash
python3 calibrate_profiles.py                          # network_profiles.yaml, from acm_tomm_experiments/reference_vs_real
python3 ul_rules.py fit --flowsync-dir /path/to/FlowSync       # ul_rules.yaml
python3 dl_intraframe.py fit --flowsync-dir /path/to/FlowSync  # dl_intraframe_templates.npz
```

## Files

| File | Role |
|---|---|
| `rtp_video_packetizer.py` | Main tool: frames → PCAP |
| `impair_pcap.py` | Adds loss and jitter to any PCAP |
| `compare_pcaps.py` | Real vs synthetic metrics and the robustness table |
| `netem_timeline.py` | Network model (queue, delay, jitter) |
| `network_profiles.yaml`, `calibrate_profiles.py` | Profiles from the real runs |
| `ul_rules.py`, `ul_rules.yaml` | Uplink model |
| `dl_intraframe.py`, `dl_intraframe_templates.npz` | Packet spacing inside a frame |
| `rtp_video_extractor.py` | `result_pcaps/` → `result_videos/` (decodes the video back) |
