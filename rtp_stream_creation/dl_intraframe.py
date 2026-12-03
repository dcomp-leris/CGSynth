"""
Intra-frame downlink spacing from real frames ("frame templates").
FIX F12 (see rtp_video_packetizer.py fix log).

Why: in the real captures a video frame arrives as a few trains of
back-to-back packets (gaps < 1 us, capture-side batching) separated by gaps of
~10 us to a few ms (Forza ~7 trains/frame over ~4.2 ms, Kombat ~4 over
~0.6 ms, Fortnite ~6 over ~0.1 ms). The GRU-generated DL IPIs reproduce the
sub-us gaps (96% of Kombat's are ~20 ns) but not where frames start and end,
so they cannot place the train gaps inside a frame. Here each synthetic frame
borrows the arrival shape of a real frame of the same game with a similar
number of packets.

  fit:     python3 dl_intraframe.py fit --flowsync-dir <FlowSync>
           -> dl_intraframe_templates.npz (up to 3000 real frames per game)
  use:     bank = TemplateBank.load(); offs = bank.offsets("Kombat", n, rng)

A real frame with m packets is mapped to n packets by interpolating its
cumulative offsets at positions k*(m-1)/(n-1), so the burst duration and the
train structure are kept.
"""

from pathlib import Path
import argparse
import random

import numpy as np

BANK_FILE = Path(__file__).resolve().parent / "dl_intraframe_templates.npz"
GAMES = ("Forza", "Kombat", "Fortnite")
MAX_FRAMES = 3000


def fit(flowsync_dir, out=BANK_FILE, max_frames=MAX_FRAMES, seed=1):
    import pandas as pd
    rng = np.random.default_rng(seed)
    arrays = {}
    for g in GAMES:
        dl = pd.read_csv(Path(flowsync_dir) / "data" / "extracted_csv" / f"DS_{g}_DL_only.csv")
        dl["ssrc"] = dl.Info.str.extract(r"SSRC=(0x[0-9A-Fa-f]+)")
        dl["ts"] = dl.Info.str.extract(r"Time=(\d+)").astype(float)
        v = dl[dl.ssrc == dl.ssrc.value_counts().index[0]].reset_index(drop=True)
        t = v.Time.values
        new = np.r_[True, np.diff(v.ts.values) != 0]
        starts = np.where(new)[0]
        ends = np.r_[starts[1:], len(v)]
        frames = [(s, e) for s, e in zip(starts, ends) if e - s >= 2]
        if len(frames) > max_frames:
            idx = np.sort(rng.choice(len(frames), max_frames, replace=False))
            frames = [frames[i] for i in idx]
        offs, n = [], []
        for s, e in frames:
            o = (t[s:e] - t[s]) * 1e6  # microseconds
            offs.append(o.astype(np.float32))
            n.append(e - s)
        arrays[f"{g}_offsets_us"] = np.concatenate(offs)
        arrays[f"{g}_n"] = np.array(n, dtype=np.int32)
        burst = np.array([o[-1] for o in offs]) / 1e3
        print(f"{g}: {len(n)} template frames, pkts/frame p50 {int(np.median(n))}, "
              f"burst p50 {np.median(burst):.2f} ms p90 {np.percentile(burst, 90):.2f} ms")
    np.savez_compressed(out, **arrays)
    print(f"Wrote {out} ({Path(out).stat().st_size / 1024:.0f} KiB)")


class TemplateBank:
    def __init__(self, data):
        self.games = {}
        for key in data.files:
            if key.endswith("_n"):
                g = key[:-2]
                n = data[key]
                offs = data[f"{g}_offsets_us"]
                start = np.r_[0, np.cumsum(n)[:-1]]
                self.games[g] = (n, start, offs)

    @classmethod
    def load(cls, path=BANK_FILE):
        path = Path(path)
        if not path.exists():
            return None
        with np.load(path) as d:
            return cls(d)

    def has(self, game):
        return game in self.games

    def offsets(self, game, n_packets, rng: random.Random):
        """Send offsets in seconds (first = 0) for a frame of n_packets."""
        if n_packets <= 1:
            return [0.0] * max(n_packets, 0)
        n, start, offs = self.games[game]
        lo, hi = 0.75 * n_packets, 1.33 * n_packets
        cand = np.where((n >= lo) & (n <= hi))[0]
        if len(cand) == 0:
            d = np.abs(n - n_packets)
            cand = np.where(d == d.min())[0]
        i = cand[rng.randrange(len(cand))]
        o = offs[start[i]:start[i] + n[i]].astype(float)
        m = len(o)
        pos = np.arange(n_packets) * (m - 1) / (n_packets - 1)
        mapped = np.interp(pos, np.arange(m), o)
        return list(mapped * 1e-6)


def main():
    p = argparse.ArgumentParser(description="Build the intra-frame template bank")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--flowsync-dir", required=True)
    f.add_argument("--out", default=str(BANK_FILE))
    f.add_argument("--max-frames", type=int, default=MAX_FRAMES)
    a = p.parse_args()
    fit(a.flowsync_dir, a.out, a.max_frames)


if __name__ == "__main__":
    main()
