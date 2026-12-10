# Troubleshooting and notes

## Notes

- Use Python 3.8 for frame generation and general tooling; use Python 3.12.2 for quality metrics tools
- Some tools (like LPIPS) require CUDA-capable GPU for optimal performance
- Make sure your input videos/frames have matching dimensions when comparing them
- The tools are designed to work with common video formats (MP4) and image formats (PNG)
- For Mininet-based client/server experiments (e.g., `tools/topology_experiment.py`), ensure `xterm` is installed so the server and player terminals can open correctly
 - When enabling automatic PCAP capture for Mininet experiments via `CGReplay/config/config.yaml` (`capturing_options.enable_pcap: True`), set `gamer.pcap_file` to the **final PCAP location under `CGReplay/player/`** (e.g., `./logs/my.pcap`). Internally, Mininet captures into `/tmp/<filename>.pcap` due to permission constraints and the experiment script automatically copies that `/tmp` file into the configured `gamer.pcap_file` path after the experiment finishes.
 - Always run `tools/topology_experiment.py` from the `CGReplay/` directory (e.g., `cd CGSynth/CGReplay && sudo python3 ../tools/topology_experiment.py`). Running it from another working directory can cause the `player/` and `server/` folders and relative paths (like `../config/config.yaml`) to be resolved in the wrong place.

## Troubleshooting

- Ensure FFmpeg is properly installed and available in your PATH
- Check that your PNG images are valid and can be encoded by FFmpeg
- For extraction problems, verify that the PCAP contains valid RTP packets with H.264/H.265 payload
- Malformed or incomplete packets in the PCAP file may result in corrupted video output
- For quality metrics tools, ensure you have the correct Python version and all dependencies installed
- For the CGReplay server and player:
  - When a game is specified in `config.yaml` (under `Running:game`), ensure a folder with the same name exists in the `server/` directory (e.g., if game is set to "Kombat", you need a `server/Kombat/` folder)
  - The game folder must contain frames in sequential order
   - Both `player/` and `server/` directories must have a `logs` folder created in them for proper operation

## Troubleshooting OpenCV + NumPy (cv2 import errors)

**Typical symptoms**

- `ImportError: numpy.core.multiarray failed to import`
- `_ARRAY_API not found` when doing `import cv2`
- `cv2` imports fine in system Python but fails inside the venv.

**Root causes**

1. **OpenCV built against NumPy 1.x, but the venv has NumPy 2.x**
   - OpenCV's Python bindings are compiled against NumPy's C API.
   - NumPy 2.x changes the C ABI; OpenCV built with NumPy 1.x cannot load against NumPy 2.x.

2. **OpenCV built against system Python instead of the venv**
   - If the environment is created with tools like `uv` or misconfigured, CMake may detect `/usr/bin/python3.x` instead of the venv interpreter.
   - The resulting `cv2*.so` may be placed in `~/opencv_build/build/lib/python3/...` instead of `venv/lib/python3.x/site-packages/`, so the venv cannot find it.

**Recommended fix**

1. **Create the venv with `python -m venv`**:

```bash
python3 -m venv ~/venvs/cgsynth
source ~/venvs/cgsynth/bin/activate
```

2. **Install a NumPy 1.x version in that venv before building OpenCV**:

```bash
pip install "numpy<2"
```

3. **Configure OpenCV with the venv Python in CMake** and verify that variables such as:

- `PYTHON_EXECUTABLE` point to `.../venvs/cgsynth/bin/python`
- `PYTHON3_PACKAGES_PATH` points to `.../venvs/cgsynth/lib/python3.10/site-packages/`

4. **Ensure `cv2` ends up inside the venv**:

- After `make install`, check for `cv2*.so` under the venv's `site-packages/`.
- If it was installed into `~/opencv_build/build/lib/python3/...`, copy it manually into the venv `site-packages/`.

Once these conditions are met, running `python -c "import cv2; print(cv2.__version__)"` inside the venv should succeed.


## Troubleshooting VMAF/FFmpeg build

- **Missing `nasm` or build tools:**
  - If you see errors about `nasm` not found, install it with:
    ```bash
    sudo apt install nasm
    ```
  - For `meson`, `ninja`, or `python3-venv` errors, install with:
    ```bash
    sudo apt install meson ninja-build python3-venv
    ```

- **libvmaf build fails with missing dependencies:**
  - Make sure all dependencies listed above are installed.
  - If you get errors related to Python or Meson, try recreating the virtual environment:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install meson ninja
    make clean
    make
    ```

- **libvmaf package not available in your distribution:**
  - Building from source (as shown above) is the recommended approach and ensures you get the latest version.

- **`ninja: error: loading 'build.ninja': No such file or directory`**
  - This means the Meson setup step failed. Try running:
    ```bash
    .venv/bin/meson setup libvmaf/build libvmaf --buildtype release -Denable_float=true
    .venv/bin/meson compile -C libvmaf/build
    sudo .venv/bin/meson install -C libvmaf/build
    ```

- **ffmpeg does not detect libvmaf:**
  - Make sure `sudo ldconfig` was run after installing libvmaf.
  - Ensure `--enable-libvmaf` was passed to `./configure` when building ffmpeg.
  - If you installed ffmpeg before libvmaf, rebuild ffmpeg after installing libvmaf.

- **General advice:**
  - Always check the output of each command for errors.
  - Consult the official documentation for [libvmaf](https://github.com/Netflix/vmaf) and [ffmpeg](https://ffmpeg.org/).
