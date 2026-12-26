"""Download the hPSC spike-time files of Kapucu et al. (2022) from G-Node.

Only the small CSV files are fetched, not the 2.3 TiB of raw recordings.
Files already present are skipped, so the script can be re-run safely.
"""

import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = (
    "https://gin.g-node.org/NeuroGroup_TUNI/Comparative_MEA_dataset/raw/master/Data"
)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"

LONGITUDINAL_DIVS = [
    3, 7, 10, 14, 17, 21, 24, 28, 31, 35, 38, 42, 45, 48, 51, 56, 59, 63, 66,
]
# plate: (remote folder, plating date used in file names, recorded DIVs)
PLATES = {
    "MEA1": ("hPSC_MEA1/hPSC_MEA1_spikes_noise_explogs", "20517", LONGITUDINAL_DIVS),
    "MEA2": ("hPSC_MEA2/hPSC_MEA2_spikes_noise_explogs", "20517", LONGITUDINAL_DIVS),
    "MEA4": (
        "PCA/hPSC_MEA4_PCA/hPSC_MEA4_PCA_spikes_noise_explogs",
        "171017",
        [21, 24, 28],
    ),
}


def remote_files() -> list[str]:
    files = []
    for plate, (folder, date, divs) in PLATES.items():
        prefix = f"{folder}/hPSC_{date}_{plate}"
        files += [f"{prefix}_DIV{div}_spikes.csv" for div in divs]
        files.append(f"{prefix}_DIV{divs[0]}_expLog.csv")
        files.append(f"{folder}/noisy_electrodes_hPSC_{plate}.csv")
    return files


def download(remote: str) -> str:
    target = OUT / Path(remote).name
    if target.exists():
        return f"skip  {target.name}"
    # Write to a temporary name so an interrupted download is never mistaken
    # for a complete file.
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(f"{BASE}/{remote}", timeout=60) as response:
        expected = response.headers.get("Content-Length")
        with partial.open("wb") as fh:
            shutil.copyfileobj(response, fh)
    size = partial.stat().st_size
    if expected is not None and size != int(expected):
        raise OSError(f"{target.name}: got {size} bytes, expected {expected}")
    partial.rename(target)
    return f"ok    {target.name}  {size / 1e6:.1f} MB"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(download, name) for name in remote_files()}
        for name, future in futures.items():
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failures += 1
                print(f"FAIL  {name}: {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
