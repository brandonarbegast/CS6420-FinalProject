#!/usr/bin/env python3
"""Download the GrabCut benchmark photos, ground truth, and two fixed scribble sets."""

import argparse
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tarfile
from tempfile import TemporaryDirectory


SCRIBBLES = "https://github.com/flandrade/dataset-interactive-algorithms"
OXFORD = "https://www.robots.ox.ac.uk/~vgg/data/iseg/data/images.tgz"
FLOWERS = "https://raw.githubusercontent.com/BIDS/BSDS500/master/BSDS500/data/images/train/124084.jpg"
ANNOTATIONS = ("ground-truth", "scribbles-set-1", "scribbles-set-2")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def download(url, path):
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise OSError("curl is required for automatic image downloads.")

    partial = path.with_name(path.name + ".part")
    if partial.is_file():
        print(f"Resuming {partial.name} from {partial.stat().st_size:,} bytes", flush=True)
    else:
        print(f"Downloading {url}", flush=True)

    subprocess.run(
        [curl, "--location", "--fail", "--show-error", "--progress-bar",
         "--connect-timeout", "15", "--max-time", "1800",
         "--speed-limit", "1024", "--speed-time", "60",
         "--continue-at", "-", "--output", str(partial), url],
        check=True,
    )
    partial.replace(path)


def installed_photos(directory):
    return {p.stem for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES}


def copy_oxford_photos(archive, destination, missing):
    with tarfile.open(archive, "r:gz") as photos:
        for member in photos:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.stem not in missing or name.suffix.lower() not in IMAGE_TYPES:
                continue
            with photos.extractfile(member) as source, (destination / name.name).open("wb") as target:
                shutil.copyfileobj(source, target)
            missing.remove(name.stem)


def remove_readonly(remove, path, _error):
    # A Git checkout on Windows may have read-only metadata.
    Path(path).chmod(stat.S_IWRITE)
    remove(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent / "resources" / "grabcut"
    parser.add_argument("--root", type=Path, default=default)
    args = parser.parse_args()
    root = args.root
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        if not all((root / directory).is_dir() for directory in ANNOTATIONS):
            source = tmp / "annotations"
            try:
                print("Downloading fixed scribbles and ground truth.", flush=True)
                subprocess.run(
                    ["git", "clone", "--progress", "--depth", "1", SCRIBBLES, str(source)],
                    check=True,
                    timeout=180,
                )
                for directory in ANNOTATIONS:
                    shutil.copytree(source / directory, root / directory, dirs_exist_ok=True)
            finally:
                if source.exists():
                    shutil.rmtree(source, onerror=remove_readonly)

        expected = {photo.stem for photo in (root / "ground-truth").glob("*.png")}
        if not expected:
            raise ValueError("No ground-truth PNGs were found.")
        missing = expected - installed_photos(images)
        if missing - {"124084"}:
            archive = Path(__file__).resolve().with_name("images.tgz")
            if not archive.is_file():
                archive = root / "images.tgz"
                if not archive.is_file():
                    download(OXFORD, archive)
            print(f"Extracting benchmark photos from {archive}", flush=True)
            copy_oxford_photos(archive, images, missing)
        if "124084" in missing:
            print("Downloading the remaining flower photo from BSDS500.", flush=True)
            flower = tmp / "124084.jpg"
            download(FLOWERS, flower)
            shutil.copyfile(flower, images / flower.name)
            missing.remove("124084")

    if missing:
        raise ValueError("Missing benchmark photos: " + ", ".join(sorted(missing)))
    print(f"{len(expected)} benchmark photos available in {images}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
        raise SystemExit(f"Dataset setup failed: {error}")
