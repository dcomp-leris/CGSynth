# tools/

Helper scripts for running experiments, converting between PCAP, video and
frames, and making the paper's plots. Run them from the repository root
unless noted otherwise.

> To **generate synthetic PCAPs**, use [`../rtp_stream_creation/`](../rtp_stream_creation/README.md).
> `tools/rtp_video_packetizer.py` is the older packetizer (no PCAP timing, no network model) and is kept
> only for reference.

## Experiments

| Script | What it does |
|---|---|
| `topology_experiment.py` | Mininet topology (server – switch – player) with a bandwidth limit; runs a CGReplay session. Run from `CGReplay/`: `sudo python3 ../tools/topology_experiment.py --bandwidth 4` |
| `download_kaggle_frames.py` | Downloads the Kaggle game frames used as reference content |

## PCAP, video and frames

| Script | What it does |
|---|---|
| `rtp_pcap_to_video_extractor.py` | RTP PCAP → MP4: `python tools/rtp_pcap_to_video_extractor.py in.pcap -o out.mp4 -c h264` |
| `rtp_frame_extractor.py` | MP4 → frames: `python tools/rtp_frame_extractor.py video.mp4 -o frames/ -f 30` |
| `create_video_from_frames.py` | Frames → MP4: `python tools/create_video_from_frames.py frames/ -o out.mp4 -f 30` |
| `pcap_throughput_analyzer.py` | Average downstream throughput of a PCAP (`--pcap file.pcap`) |
| `watch_pcap.py` | Quick look at a PCAP |
| `rtp_video_packetizer.py` | Older packetizer (superseded, see the note above) |

## Plots for the paper

| Script | What it does |
|---|---|
| `video_quality_plots.py` | Per-frame PSNR / SSIM / LPIPS / VMAF, CSVs and plots |
| `loss_comparison_plots.py` | Compares quality metrics across loss scenarios (`--interactive`) |
| `aligned_loss_comparison.py` | Retransmitted-frame / loss comparison |
| `vmaf_scatter.py` | Per-frame VMAF scatter over bandwidths (`--game Fortnite --bitrates ...`) |
| `generate_graphs.py` | Main TOMM graphs (QoE, VMAF, delay and response time, real vs synthetic) |
| `generate_interaction_throughput_scatter.py` | Input rate vs downstream bitrate per game |
| `generate_game_justification_figure.py` | Figure justifying the game selection |
| `count_lines.py` | Counts lines of an IPI file |

How to reproduce the quality results step by step: [`../docs/QUALITY_ANALYSIS.md`](../docs/QUALITY_ANALYSIS.md).
