# Interactive Image Segmentation Benchmark

A C++20 batch implementation of seeded graph-cut segmentation based on
[Fahim Mannan's report](https://www.cs.mcgill.ca/~fmanna/ecse626/InteractiveImageSegmentation_Report.pdf)
and [Boykov and Jolly's method](https://cs.uwaterloo.ca/~yboykov/Abstracts/iccv01-abs.html).
The C++ code builds the pixel graph and implements both Dinic and Edmonds–Karp.
OpenCV handles image I/O, filtering, and morphology.

## Run on Windows

Run **RunBenchmark.cmd** from the extracted folder.
The launcher expects Visual Studio 2026 with C++ tools, CMake, Git, Python 3,
and OpenCV installed through vcpkg. It uses `C:\vcpkg` by default.

The first run downloads the benchmark photos, fixed scribbles, and ground-truth
masks, and fetches Catch2. It builds in `build-benchmark/`, runs both test
programs, benchmarks both scribble sets, and opens the first local image gallery.

## Read the results

| File | Contents |
| --- | --- |
| `results/set-1/index.html` | Strokes, extracted object, ground truth, and pixel-error map for each photo |
| `results/set-2/index.html` | The same gallery for the second scribble set |
| `results/set-1/metrics.csv` and `results/set-2/metrics.csv` | Per-image error, IoU, and timings |
| `results/solver-scaling.txt` | Dinic and Edmonds–Karp on identical synthetic graphs at increasing resolutions |

Defaults use native image dimensions, grayscale, lambda 10, sigma 30, and
no input blur or mask cleanup. The controlled solver experiment uses the same
graph settings and synthetic data for both solvers. Its timeout entries are
reported as timeouts.



- [Andrade and Carrera's benchmark annotations](https://github.com/flandrade/dataset-interactive-algorithms)
- [Oxford VGG image archive](https://www.robots.ox.ac.uk/~vgg/data/iseg/)
- [BSDS500](https://github.com/BIDS/BSDS500)
