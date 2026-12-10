# Installation (full)

The [root README](../README.md) quick start only needs Python, ffmpeg and four pip packages.
This page covers the **full** setup: CGReplay player/server (GStreamer + OpenCV), RIFE frame generation, VMAF and the quality-metrics tools.

### Requirements at a Glance

| Component                 | Python Version                 | Notes                                           |
|--------------------------|---------------------------------|-------------------------------------------------|
| Frame generation & tools | 3.8                             | Uses deadsnakes PPA                             |
| Player / CGReplay        | 3.10 (venv, system-site-packages) | OpenCV + GStreamer + GI (PyGObject via apt)    |
| Quality metrics tools    | 3.12.2                          | See Quality Metrics Tools Setup                 |

## Submodules
This project uses Git submodules. To properly initialize them, run:
```bash
git submodule update --init
```

## Python Environment Setup

- Frame generation and tooling: Python 3.8 recommended
- Player/CGReplay components (with GStreamer OpenCV): see OpenCV section below
- Quality metrics tools: Python 3.12.2 (see Quality Metrics Tools section)

> Tip: Use per-component virtual environments to avoid dependency conflicts.

### For Frame Generation Component
The frame generation component requires Python 3.8. You can install it using the deadsnakes PPA:

```bash
# Add deadsnakes PPA
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update

# Install Python 3.8 and required packages
sudo apt install python3.8 python3.8-venv python3.8-dev
```

### For CGReplay Player/Server (GI + GStreamer, Python >= 3.10)
On Ubuntu 22.04, the `gi` module (PyGObject) comes from system packages, not from pip. If these libraries are missing, you may see errors like `ModuleNotFoundError: No module named 'gi'` or build failures mentioning `girepository-2.0`.

1. Install the required system GI / PyGObject packages:

```bash
sudo apt update
sudo apt install -y \
    python3-gi python3-gi-cairo \
    gir1.2-gtk-3.0 gir1.2-gdkpixbuf-2.0 \
    libcairo2-dev libgirepository1.0-dev \
    gobject-introspection
```

2. Create a virtual environment for CGSynth using at least Python 3.10 and enable access to system packages (so `gi` is visible inside the venv):

```bash
python3.10 -m venv --system-site-packages ~/venvs/cgsynth
source ~/venvs/cgsynth/bin/activate
```

3. Install the Python dependencies for CGSynth in that venv:

```bash
pip install -r requirements_cgsynth.txt
```

4. Verify that `gi` and OpenCV can be imported from the venv:

```bash
python -c 'import gi, cv2; print("GI and OpenCV OK")'
```

> Note: In bash, `!` inside double quotes triggers history expansion. Prefer single quotes as above, or escape `!` if you use double quotes.

### For Quality Metrics Tools
The quality metrics tools require Python 3.12.2. See the Quality Metrics Tools section for setup instructions.

### GStreamer H.264 encoder plugins (x264enc)
To enable H.264 encoding for GStreamer pipelines used by the CGReplay server/player (e.g., avoid `gst_parse_error: no element "x264enc"`), install the encoder plugins:
```bash
sudo apt update
sudo apt install gstreamer1.0-plugins-ugly gstreamer1.0-plugins-bad gstreamer1.0-libav
```

### libzbar (QR/barcode support)
To enable QR/barcode reading via OpenCV/pyzbar, install the `libzbar` system libraries (Ubuntu/Debian):
```bash
sudo apt update
sudo apt install libzbar0 libzbar-dev
```

### OpenCV with GStreamer Support

<details>
  <summary><strong>Show detailed OpenCV build instructions</strong></summary>

The CGReplay player component requires OpenCV built with GStreamer support to properly handle video streams. Pre-built packages from pip typically lack this support, so you'll need to build OpenCV from source:

1. First, install the necessary dependencies:
```bash
sudo apt-get install -y build-essential cmake git pkg-config \
    libgtk-3-dev libavcodec-dev libavformat-dev libswscale-dev \
    libv4l-dev libxvidcore-dev libx264-dev libjpeg-dev \
    libpng-dev libtiff-dev gfortran openexr \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    python3-dev python3-numpy libatlas-base-dev
```

2. Clone the OpenCV repositories:
```bash
mkdir -p ~/opencv_build && cd ~/opencv_build
git clone https://github.com/opencv/opencv.git
git clone https://github.com/opencv/opencv_contrib.git
```

3. Configure the build with CMake (adjust paths to match your environment):
```bash
mkdir -p ~/opencv_build/build && cd ~/opencv_build/build
cmake -D CMAKE_BUILD_TYPE=RELEASE \
      -D CMAKE_INSTALL_PREFIX=/path/to/your/virtualenv \
      -D INSTALL_PYTHON_EXAMPLES=ON \
      -D INSTALL_C_EXAMPLES=OFF \
      -D OPENCV_ENABLE_NONFREE=ON \
      -D WITH_GSTREAMER=ON \
      -D OPENCV_EXTRA_MODULES_PATH=~/opencv_build/opencv_contrib/modules \
      -D BUILD_EXAMPLES=ON \
      -D PYTHON_EXECUTABLE=/path/to/your/virtualenv/bin/python \
      -D PYTHON_DEFAULT_EXECUTABLE=/path/to/your/virtualenv/bin/python \
      ../opencv
```

4. Build and install (replace `8` with the number of CPU cores you want to use):
```bash
make -j8
make install
```

5. Verify that OpenCV has GStreamer support:
```bash
python -c "import cv2; print(cv2.getBuildInformation())" | grep -i gstreamer
```
   You should see `GStreamer: YES` in the output.

</details>

## Installing FFmpeg with VMAF Support

<details>
  <summary><strong>Show detailed VMAF + FFmpeg build steps</strong></summary>

VMAF (Video Multi-Method Assessment Fusion) is a perceptual video quality metric developed by Netflix. To use VMAF-based quality metrics in this project, you need to build and install both libvmaf and ffmpeg with VMAF support. This section provides step-by-step instructions for Ubuntu 22.04/24.04 (adapt as needed for your system).

### 1. Install Build Dependencies

```bash
sudo apt update
sudo apt install -y git build-essential pkg-config libtool \
    libssl-dev yasm cmake python3-venv meson ninja-build nasm \
    libass-dev libfreetype6-dev libtheora-dev libvorbis-dev \
    libx264-dev libx265-dev libnuma-dev
```

### 2. Clone and Build libvmaf

```bash
git clone https://github.com/Netflix/vmaf.git
cd vmaf
make
sudo make install
sudo ldconfig
cd ..
```

### 3. Clone and Build ffmpeg with VMAF Support

```bash
git clone https://git.ffmpeg.org/ffmpeg.git ffmpeg
cd ffmpeg
./configure --enable-gpl --enable-libx264 --enable-libx265 --enable-libvmaf
make -j$(nproc)
sudo make install
cd ..
```

### 4. Verify VMAF Support in ffmpeg

You can verify that ffmpeg was built with VMAF support by running:

```bash
ffmpeg -filters | grep vmaf
```

You should see output similar to:

```
.. libvmaf           VV->V      Calculate the VMAF between two video streams.
.. vmafmotion        V->V       Calculate the VMAF Motion score.
```

### 5. Example Usage

To compute the VMAF score between two videos:

```bash
ffmpeg -i reference.mp4 -i distorted.mp4 -lavfi "[0:v][1:v]libvmaf" -f null -
```

This will print VMAF scores to the console.

**Tip:** For more advanced usage and options, refer to the official [FFmpeg VMAF documentation](https://ffmpeg.org/ffmpeg-filters.html#libvmaf).

</details>

## Quality Metrics Tools Setup

1. Create a Python virtual environment:
```bash
python3.12.2 -m venv /home/user/venv/cgreplay_metrics
source /home/user/venv/cgreplay_metrics/bin/activate
```

2. Install dependencies:
```bash
pip install -r frame_gen/tools/requirements_tools.txt
```
