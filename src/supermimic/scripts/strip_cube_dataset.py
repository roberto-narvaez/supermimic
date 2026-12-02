"""Copy the columns the cube trainer reads into a small HDF5 file.

The stable-worldmodel export (``cube_expert_2.h5``, ~49 GB) is almost all
pixels; the trainer reads well under 1 GB of it. Stage the stripped copy on a
cluster instead of the original:

  uv run src/supermimic/scripts/strip_cube_dataset.py cube_expert_2.h5 cube_lowdim.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py

from supermimic.cube_dataset import REQUIRED_COLUMNS


def strip(src: Path, dst: Path, chunk_rows: int = 500_000) -> None:
  with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
    fout.attrs.update(fin.attrs)
    columns = [*REQUIRED_COLUMNS, *(["ep_offset"] if "ep_offset" in fin else [])]
    for name in columns:
      data = fin[name]
      out = fout.create_dataset(
        name, shape=data.shape, dtype=data.dtype, compression="lzf", chunks=True
      )
      for lo in range(0, data.shape[0], chunk_rows):
        out[lo : lo + chunk_rows] = data[lo : lo + chunk_rows]
      print(f"[INFO] {name}: {data.shape} {data.dtype}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("src", type=Path)
  parser.add_argument("dst", type=Path)
  args = parser.parse_args()
  if args.dst.resolve() == args.src.resolve():
    parser.error("dst must differ from src")
  strip(args.src.expanduser(), args.dst.expanduser())
  size = args.dst.stat().st_size / 2**20
  print(f"[INFO] Wrote {args.dst} ({size:.0f} MiB)")


if __name__ == "__main__":
  main()
