# Video quality (QoE) analysis

How to compute and plot the video-quality results (PSNR, SSIM, LPIPS, VMAF) of the paper.

## Quality metrics tools

Located in the `frame_gen/tools` directory, these tools help evaluate and analyze video quality metrics, particularly useful for comparing original and processed/interpolated video frames.

### Setup for Quality Metrics Tools

1. Create a Python virtual environment:
```bash
python3.12.2 -m venv /home/user/venv/cgreplay_metrics
source /home/user/venv/cgreplay_metrics/bin/activate
```

2. Install dependencies:
```bash
pip install -r frame_gen/tools/requirements_tools.txt
```

### Available Quality Metrics Tools

1. **PSNR and SSIM Analysis** (`frame_gen/tools/psnr_and_ssim.py`)
   - Calculates Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM)
   - Generates plots showing metrics over time
   - Usage: `python frame_gen/tools/psnr_and_ssim.py`

2. **Real-time Quality Metrics Dashboard** (`frame_gen/tools/real_time_quality_metrics.py`)
   - Streamlit-based dashboard for real-time visualization
   - Calculates PSNR, SSIM, LPIPS, and tLPIPS
   - Usage: `streamlit run frame_gen/tools/real_time_quality_metrics.py`

3. **Mean Opinion Score (MOS) Evaluation** (`frame_gen/tools/mean_opinion_score_video_pairs.py`)
   - Tool for subjective quality evaluations (QoE - Quality of Experience)
   - Randomizes video pair order
   - Collects ratings and comments
   - For more details on the QoE subjective evaluation methodology and results, refer to [cgreplay_demo](https://github.com/arielgoes/cgreplay_demo)
   - Usage: `python frame_gen/tools/mean_opinion_score_video_pairs.py`

4. **Video Utilities** (`frame_gen/tools/video_utils.py`)
   - Collection of utility functions for video processing
   - Includes functions for reading, writing, resizing, and frame rate modification
   - Can be imported as a Python module

5. **Per-frame VMAF Scatterplot** (`tools/vmaf_scatter.py`)
   - Computes per-frame VMAF between reference server frames and received frames for multiple experiments.
   - Reference frames are read from `CGReplay/server/<Game>/`.
   - Distorted/received frames are read from `acm_tomm_experiments/reference_vs_real/<Game>/<BitrateLabel>/received_frames/`.
   - Plots a scatterplot of VMAF vs. frame index for each experiment, with a light connecting line to make trends easier to see.
   - Skips missing frames (frames present in the reference but not in `received_frames`).
   - Saves the resulting plot into `acm_tomm_experiments/graphs/` and also shows it interactively.
   - Example usage:

     ```bash
     cd ~/git/CGSynth

     python3 tools/vmaf_scatter.py \
       --game Fortnite \
       --bitrates \
         2Mbit_Fortnite \
         4Mbit_Fortnite \
         6Mbit_Fortnite \
         8Mbit_Fortnite \
         10Mbit_Fortnite \
       --labels \
         "BW: 2Mbps" \
         "BW: 4Mbps" \
         "BW: 6Mbps" \
         "BW: 8Mbps" \
         "BW: 10Mbps" \
       --total-frames 120
     ```

For detailed usage instructions of each quality metrics tool, please refer to the README.md in the `frame_gen/tools` directory.


## Reproducing Video Quality Analysis Results

To reproduce the video quality analysis results from network experiments, follow these steps in order:

### Step 1: Extract Video Frames from Network Captures

Use the RTP video extractor to extract video frames from PCAP files:

```bash
python tools/rtp_pcap_to_video_extractor.py input.pcap -o output.mp4 -c h264
```

This will extract the video frames from the network capture and save them for analysis.

### Step 2: Generate Quality Metrics CSV Files

Run the video quality analysis tool to compute detailed metrics and generate CSV files:

```bash
python tools/video_quality_plots.py [options]
```

This script will:
- Compare extracted video frames against reference frames
- Calculate quality metrics (PSNR, SSIM, LPIPS, VMAF)
- Generate detailed CSV files with per-frame metrics
- Create individual quality plots

### Step 3: Generate Comparison Plots

Use the loss comparison plotting tool to create comparative analysis plots:

```bash
# Interactive mode (recommended)
python tools/loss_comparison_plots.py --interactive

# Direct command-line usage
python tools/loss_comparison_plots.py --game Kombat --experiment loss --scenario-group 4Mbit
```

This script will:
- Automatically discover available games, experiments, and scenario groups
- Aggregate metrics from multiple detailed CSV files
- Generate 2x2 subplot comparisons showing all scenarios for each metric
- Save plots with descriptive names (e.g., `Kombat_loss_4Mbit_comparison.png`)

The resulting plots will show PSNR, SSIM, LPIPS, and VMAF comparisons across different network conditions (e.g., 4Mbit, 4Mbit_Loss10, 4Mbit_Loss20, 4Mbit_Loss30) with average values displayed in the legend.

### Step 4: Generate Loss0 vs Loss1 Cross-Game Comparison

For specific analysis of Loss0 vs Loss1 scenarios across multiple games, use the dedicated comparison script:

```bash
python tools/aligned_loss_comparison.py   # (named loss0_loss1_comparison.py in older notes)
```

This specialized script will:
- Automatically explore the evaluation folder structure
- Extract metrics for Loss0 and Loss1 scenarios across all games (Forza, Fortnite, Kombat) at 4Mbit bitrate
- Generate comprehensive plots with 6 lines showing:
  - 4Mbit_Forza_Loss0 (avg ##)
  - 4Mbit_Forza_Loss1 (avg ##) 
  - 4Mbit_Fortnite_Loss0 (avg ##)
  - 4Mbit_Fortnite_Loss1 (avg ##)
  - 4Mbit_Kombat_Loss0 (avg ##)
  - 4Mbit_Kombat_Loss1 (avg ##)
- Display average values for each metric in the legend
- Use consistent styling with the original loss comparison plots
- Save results as `loss0_loss1_comparison.png`

The script generates 2x2 subplot layout showing PSNR, SSIM, LPIPS, and VMAF metrics with color-coded lines for each game (blue for Forza, orange for Fortnite, green for Kombat) and different line styles for Loss0 (solid) vs Loss1 (dashed).


## Practical Usage: ffmpeg with VMAF

VMAF is a video quality metric designed to compare a reference (original) video with a distorted (processed or compressed) video. It does not generate a new video; instead, it outputs a quality score or report.

### Basic Usage: Compare Two Videos

Suppose you have:
- `reference.mp4`: the original, high-quality video
- `distorted.mp4`: the video to evaluate (e.g., after compression)

Run:

```bash
ffmpeg -i reference.mp4 -i distorted.mp4 -lavfi "[0:v][1:v]libvmaf" -f null -
```

This will print VMAF scores to the terminal.

### Save VMAF Results as JSON

To generate a JSON file with detailed VMAF statistics (including per-frame scores and the mean), use:

```bash
ffmpeg -i reference.mp4 -i distorted.mp4 \
  -lavfi "[0:v][1:v]libvmaf=log_path=vmaf.json:log_fmt=json" -f null -
```

This will create a file called `vmaf.json` containing:
- The VMAF score for each frame
- The mean (average) VMAF score and other summary statistics

You can use this JSON file for further analysis or plotting with Python, Excel, or other tools.

### Compare Videos of Different Resolutions

If the videos have different resolutions, scale them to match:

```bash
ffmpeg -i reference.mp4 -i distorted.mp4 \
  -lavfi "[0:v]scale=1920:1080[ref];[1:v]scale=1920:1080[dist];[ref][dist]libvmaf" \
  -f null -
```

### Manually Generate a Video from PNG Frames

If you want to manually generate a video with 30 fps from PNG frames for evaluation, use the following command:

```bash
ffmpeg -framerate 30 -i %04d.png -c:v libx264 -pix_fmt yuv420p output.mp4
```

Make sure to run this command in the correct directory containing your PNG frames, or specify the full path to the frames (e.g., `path/to/frames/%04d.png`). Adjust the frame rate or other parameters if needed for your specific evaluation.

### Tips
- The videos must have the same frame count and be synchronized.
- Use `-an` to ignore audio streams if needed.
- You can add other metrics (e.g., `feature=name=psnr`) to the filter.
- For more options, see:
  - [FFmpeg libvmaf filter documentation](https://ffmpeg.org/ffmpeg-filters.html#libvmaf)
  - [Netflix VMAF GitHub](https://github.com/Netflix/vmaf)
  - The OpenCV in your Python environment must have GStreamer support (see [INSTALL.md](INSTALL.md#opencv-with-gstreamer-support))
