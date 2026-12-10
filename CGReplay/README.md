# CGReplay (copy used in this repository)

**CGReplay** replays cloud-gaming sessions in a synchronized action–reaction
loop: a server streams the game frames (H.264 over RTP) and a player sends back
the recorded joystick commands. In this repository it produces the **real
replayed traces** that the synthetic traffic is compared against.

**Full project, documentation and updates:** https://github.com/dcomp-leris/CGReplay.git

## What is in this folder

| Path | Content |
|---|---|
| `server/` | `cg_server1.py` (streams frames), per-game frame folders (`Kombat/`, `Forza/`, `Fortnite/`), sync files, logs |
| `player/` | `cg_gamer1.py` / `run_gamer.py` (receives video, sends commands), `syncs/sync_<game>.txt` (the commands), logs, `output.pcap` |
| `config/config.yaml` | IPs/ports, game, encoder bitrate range, fps, sync window, PCAP capture |
| `capturing/` | Tools to capture new sessions (screen + joystick) and synchronize them |
| `Sources/` | Source material per game |

The command files `player/syncs/sync_<game>.txt` are also used by
[`rtp_stream_creation/`](../rtp_stream_creation/README.md) to build the uplink of the synthetic PCAPs.

## Run a replay over an emulated network (Mininet)

```bash
# install first: see ../docs/INSTALL.md (GStreamer, OpenCV with GStreamer, Mininet, xterm)
cd CGReplay
sudo python3 ../tools/topology_experiment.py --bandwidth 4     # Mbps
```

- Always start it from the `CGReplay/` folder, so relative paths resolve.
- To capture a PCAP, set `capturing_options.enable_pcap: True` and `gamer.pcap_file`
  in `config/config.yaml`. The capture is copied there when the run ends.
- The parameters used in the paper (bitrate range per bandwidth, fps, GOP, sync window) are listed in
  [`../acm_tomm_experiments/README.md`](../acm_tomm_experiments/README.md).

The runs of the paper are stored in `../acm_tomm_experiments/reference_vs_real/<Game>/<BW>_<Game>/`.
Each run folder holds `output.pcap`, logs, `config.yaml` and the received frames.

More notes and fixes: [`../docs/TROUBLESHOOTING.md`](../docs/TROUBLESHOOTING.md).
