# CGSynth — Cloud Gaming Traffic Generation and QoE Comparison

[![ACM TOMM](https://img.shields.io/badge/Paper-ACM%20TOMM-orange)](https://doi.org/10.1145/3860633)
[![CGReplay](https://img.shields.io/badge/CGReplay-Repository-red)](https://github.com/dcomp-leris/CGReplay.git)
[![CGSynth demo](https://img.shields.io/badge/CGSynth%20(SIGCOMM'25)-Repository-blue)](https://github.com/dcomp-leris/CGSynth)
[![FlowSync](https://img.shields.io/badge/FlowSync-Repository-green)](https://github.com/arielgoes/FlowSync)

> **Paper:** Alireza Shirmarz, Ariel Góes de Castro, Victor Hugo Schneider Lopes, Fábio Luciano Verdi,
> Simone Ferlin, Christian Esteve Rothenberg, Marcelo Caggiani Luizelli. *QoE Comparison from Real to
> Synthetic: Cloud Gaming Traffic Generation and QoE Modeling.* ACM TOMM, 2026.
> https://doi.org/10.1145/3860633 (see [Citation](#citation))

## What this repository does

Cloud-gaming traffic is hard to share and reproduce. This repository builds
**synthetic cloud-gaming traffic** and checks how close it is to the real thing,
on two levels:

- **Network.** It turns game frames into a **synthetic PCAP**: H.264 video over RTP
  from server to player, plus the player's uplink. The PCAP follows a network
  profile (bandwidth, delay, jitter, queue) calibrated on real sessions. Loss and
  jitter can be added, and synthetic and real PCAPs can be compared packet by
  packet and frame by frame.
- **Video and QoE.** It builds synthetic video content with AI frame interpolation
  (RIFE), streams it, and compares its quality with the real stream. Objective
  metrics: VMAF, SSIM, PSNR, LPIPS. Subjective: MOS.

The **real** traces come from [CGReplay](https://github.com/dcomp-leris/CGReplay.git), which replays recorded
game sessions (frames + joystick commands) over an emulated network. Ready-made real
runs for three games (Fortnite, Forza, Mortal Kombat) at 2, 4, 6, 8 and 10 Mbit/s are
included in [`acm_tomm_experiments/`](acm_tomm_experiments/README.md).

<img width="772" height="430" alt="cgsynth_pipeline" src="https://github.com/user-attachments/assets/f9066fa4-e171-4d54-a1e7-a6d0bfa3461e" />

## Repository map

| Folder | What it is | Guide |
|---|---|---|
| [`rtp_stream_creation/`](rtp_stream_creation/) | **Synthetic PCAP generator**, loss/jitter tool, real-vs-synthetic comparison | [README](rtp_stream_creation/README.md) |
| [`CGReplay/`](CGReplay/) | Copy of CGReplay (server, player, commands) used for the real replays | [README](CGReplay/README.md) |
| [`frame_gen/`](frame_gen/) | Synthetic frames (RIFE interpolation), degradation, quality-metric tools | [README](frame_gen/README.md) |
| [`acm_tomm_experiments/`](acm_tomm_experiments/) | Paper data: real and synthetic runs, logs, PCAPs, graphs | [README](acm_tomm_experiments/README.md) |
| [`tools/`](tools/) | Mininet experiment runner, PCAP ↔ video ↔ frames, plot scripts | [README](tools/README.md) |
| [`docs/`](docs/) | Full installation, troubleshooting, video-quality analysis | [INSTALL](docs/INSTALL.md) · [TROUBLESHOOTING](docs/TROUBLESHOOTING.md) · [QUALITY](docs/QUALITY_ANALYSIS.md) |
| `ECCV2022-RIFE/` | RIFE (submodule) used by `frame_gen/interpolation` | — |

---

## Quick start: synthetic PCAPs in 10 minutes

This path needs no GPU and no Mininet. It uses the frames and real replays that
are already in the repository.

### 1. Get the code and install

```bash
git clone https://github.com/dcomp-leris/CGSynthQoE.git     # large repo (~6 GB, frames and PCAPs included)
cd CGSynthQoE
pip install -r rtp_stream_creation/requirements.txt          # scapy, pyyaml, numpy, pandas
ffmpeg -version                                              # ffmpeg with libx264 must be installed
```

### 2. Generate the synthetic PCAPs

```bash
cd rtp_stream_creation
python3 rtp_video_packetizer.py --output-dir my_pcaps
```

This makes 15 PCAPs (3 games × 5 bandwidths) in about 40 s:
`my_pcaps/<Game>_<BW>_rtp_stream.pcap`, for example `Kombat_4Mbit_rtp_stream.pcap`.

### 3. (Optional) Add loss and jitter

```bash
python3 rtp_video_packetizer.py --games Kombat --bandwidths 4Mbit --output-dir my_pcaps \
    --impair loss:1 jitter:5 --impair-seeds 3
# or on any existing PCAP, real or synthetic:
python3 impair_pcap.py IN.pcap OUT.pcap --loss 2 --jitter-ms 10 --seed 1
```

### 4. Compare synthetic vs real

```bash
# one pair
python3 compare_pcaps.py pair ../acm_tomm_experiments/reference_vs_real/Kombat/4Mbit_Kombat/output.pcap \
                              my_pcaps/Kombat_4Mbit_rtp_stream.pcap

# robustness table for all 15 pairs: baseline, jitter 5/10 ms, loss 0.5/1/2 %, 3 seeds (~2.5 min)
python3 compare_pcaps.py robustness --all --synth-dir my_pcaps --out results
cat results/summary.md
```

### 5. (Optional) Check the video inside a PCAP

```bash
python3 ../tools/rtp_pcap_to_video_extractor.py my_pcaps/Kombat_4Mbit_rtp_stream.pcap -o kombat_4mbit.mp4
```

All options and details are in [`rtp_stream_creation/README.md`](rtp_stream_creation/README.md).

---

## What you get

| Output | Where | What it is for |
|---|---|---|
| Synthetic PCAP | `my_pcaps/<Game>_<BW>_rtp_stream.pcap` | Open in Wireshark, replay, or use as a dataset |
| Per-second stats | `..._rtp_stream.per_second.csv` | DL Mbps, UL kbps, packets, frames, delay, drops for each second |
| Per-packet ground truth | `..._rtp_stream.truth.csv` | Send/arrival time, queue delay and drop flag of every packet |
| Impaired PCAPs | `..._loss1_seed1.pcap`, `..._jitter5_seed2.pcap` | Same traffic under loss or jitter |
| Comparison tables | `results/<Game>_<BW>/table.md`, `results/summary.md` | IPG WD, jitter error, IFG WD, incomplete frames (real vs synthetic) |
| Video from a PCAP | `*.mp4` | Visual check, or input to VMAF/SSIM |

Reference result over all 15 pairs (lower is better; mean ± std):

| Condition | IPG WD (ms) | Jitter error (ms) | IFG WD (ms) | Incomplete frames real/synth (%) |
|---|---|---|---|---|
| Baseline | 1.26 ± 0.91 | 1.17 ± 1.23 | 10.37 ± 1.89 | 0.00 / 0.00 |
| Loss 2 % | 1.26 ± 0.89 | 1.18 ± 1.22 | 10.36 ± 1.84 | 24.79 / 25.63 |

---

## Full workflow (as in the paper)

| Step | What | How |
|---|---|---|
| 1 | **Real traces:** replay game sessions over Mininet at 2–10 Mbit/s and capture PCAPs and received frames | [CGReplay](https://github.com/dcomp-leris/CGReplay.git) · [`CGReplay/README.md`](CGReplay/README.md) |
| 2 | **Synthetic frames:** interpolate frames with RIFE | [`frame_gen/README.md`](frame_gen/README.md) · [`frame_gen/interpolation/README.md`](frame_gen/interpolation/README.md) |
| 3 | **Synthetic traffic:** frames → synthetic PCAP with the network profile and uplink rules | [`rtp_stream_creation/README.md`](rtp_stream_creation/README.md) |
| 4 | **Network comparison:** real vs synthetic PCAPs, with loss and jitter | `compare_pcaps.py` (above) |
| 5 | **QoE comparison:** VMAF / SSIM / PSNR / LPIPS and MOS | [`docs/QUALITY_ANALYSIS.md`](docs/QUALITY_ANALYSIS.md) · [`frame_gen/tools/README.md`](frame_gen/tools/README.md) |

Steps 1, 2 and 5 need the full setup: GStreamer, OpenCV with GStreamer, Mininet,
PyTorch for RIFE, and ffmpeg with VMAF. See **[docs/INSTALL.md](docs/INSTALL.md)**.
If something breaks, see **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)**.

| Component | Python | Main extra requirements |
|---|---|---|
| Synthetic PCAPs (`rtp_stream_creation/`) | ≥ 3.8 | scapy, pyyaml, numpy, pandas, ffmpeg |
| CGReplay player/server | ≥ 3.10 | GStreamer, OpenCV built with GStreamer, PyGObject, Mininet |
| Frame generation (RIFE) | 3.8 | PyTorch (GPU recommended), `git submodule update --init` |
| Quality metrics | 3.12 | `frame_gen/tools/requirements_tools.txt`, ffmpeg with libvmaf |

---

## Related projects

- **[CGReplay](https://github.com/dcomp-leris/CGReplay.git)** (IEEE NetSoft 2025): synchronized
  replay of player commands and video frames. It produces the real traces here.
- **[CGSynth](https://github.com/dcomp-leris/CGSynth)** (ACM SIGCOMM 2025 demo): the earlier, shorter
  version of this work.
- **[FlowSync](https://github.com/arielgoes/FlowSync)**: GRU-based inter-packet-interval generation
  and the real cloud-gaming traces used to fit the uplink and intra-frame models.

## Citation

```bibtex
@article{shirmarz2026cgsynth,
  author  = {Shirmarz, Alireza and de Castro, Ariel G{\'o}es and Lopes, Victor Hugo Schneider and
             Verdi, F{\'a}bio Luciano and Ferlin, Simone and Rothenberg, Christian Esteve and
             Luizelli, Marcelo Caggiani},
  title   = {QoE Comparison from Real to Synthetic: Cloud Gaming Traffic Generation and QoE Modeling},
  journal = {ACM Transactions on Multimedia Computing, Communications, and Applications},
  year    = {2026},
  doi     = {10.1145/3860633},
  note    = {Just Accepted}
}
```

## Contact

Alireza Shirmarz: ashirmarz@ufscar.br
