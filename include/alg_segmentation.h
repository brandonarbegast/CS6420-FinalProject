/******************************************************************************
 *  File: alg_segmentation.h
 *
 *  Interactive image segmentation by graph cuts (Boykov & Jolly, ICCV 2001),
 *  following Fahim Mannan's ECSE-626 implementation.
 *
 *  The user paints a few "object" and "background" strokes (seeds). The image
 *  becomes a graph with one node per pixel plus an object terminal S and a
 *  background terminal T, and the best labelling is the MINIMUM CUT, found
 *  with max-flow (alg_maxflow.h). The energy being minimised is
 *
 *        E(A) = lambda * R(A) + B(A)
 *
 *    R  regional term   R_p("obj") = -ln P(I_p | object seeds)
 *                       R_p("bkg") = -ln P(I_p | background seeds)
 *                       (intensity histograms of the seed pixels)
 *    B  boundary term   B{p,q} = exp(-(I_p - I_q)^2 / (2 sigma^2)) / dist(p, q)
 *                       (large between similar neighbours, small across edges)
 *
 *  Pipeline, as image-processing steps:
 *    1. box-filter the image            (optional smoothing)
 *    2. build histograms of the seeds   (smoothed with a 1-D box filter)
 *    3. regional costs by look-up       R = -ln P
 *    4. neighbour differences           boundary weights (an edge-strength map)
 *    5. graph + max-flow / min-cut      (Dinic or Edmonds-Karp)
 *    6. opening + closing of the mask   (optional clean-up)
 *    7. compare with the ground truth   (percent misclassified, IoU)
 ******************************************************************************/

#ifndef _ADV_ALG_SEGMENTATION_H_
#define _ADV_ALG_SEGMENTATION_H_

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "alg_maxflow.h"

namespace seg
{
    // Values in a seed image (CV_8UC1).
    constexpr uchar SEED_NONE = 0;
    constexpr uchar SEED_OBJECT = 1;
    constexpr uchar SEED_BACKGROUND = 2;

    // Values in a ground-truth image (CV_8UC1); UNKNOWN pixels are not counted.
    constexpr uchar GT_BACKGROUND = 0;
    constexpr uchar GT_UNKNOWN = 128;
    constexpr uchar GT_OBJECT = 255;

    enum class FlowAlgorithm
    {
        Dinic,
        EdmondsKarp
    };

    enum class FeatureMode
    {
        Gray, // one intensity histogram, as in the paper
        Color // one histogram per B, G, R channel (treated as independent)
    };

    struct Params
    {
        double lambda = 10.0;            // weight of the regional term (0 = boundary only)
        double sigma = 30.0;             // boundary term: tolerated intensity difference
        int neighborhood = 8;            // 4 or 8 neighbours per pixel
        FeatureMode feature = FeatureMode::Gray;
        int prefilter_ksize = 0;         // box-filter size before segmenting (0 = off)
        int histogram_smoothing = 5;     // box-filter width on each histogram (<= 1 = off)
        int cleanup_radius = 0;          // radius of the opening/closing kernel (0 = off)
        FlowAlgorithm algorithm = FlowAlgorithm::Dinic;
        double time_limit_seconds = 0.0; // Edmonds-Karp only (0 = no limit)
    };

    // Seconds spent in each step.
    struct Timings
    {
        double prefilter = 0, histograms = 0, nlinks = 0, tlinks = 0, maxflow = 0, cleanup = 0, total = 0;
    };

    struct Result
    {
        cv::Mat mask;                // CV_8UC1: 255 = object, 0 = background
        bool completed = true;       // false if Edmonds-Karp hit its time limit (mask is empty)
        FlowNetwork::Stats flow;     // work done by the max-flow algorithm
        Timings seconds;
        int nodes = 0;               // graph size: pixels + 2 terminals
        std::size_t arcs = 0;
    };

    // Segments `image` (CV_8UC3 BGR, or CV_8UC1) using the seeds (CV_8UC1 with
    // SEED_* values, same size). Seed pixels are hard constraints.
    // Throws std::invalid_argument for bad input, including a missing object or
    // background seed.
    Result segment(const cv::Mat& image, const cv::Mat& seeds, const Params& params);

    // ---- the individual image-processing steps (public so they can be tested) ----

    // Step 1: box filter (a mean filter of size ksize x ksize).
    cv::Mat box_filter(const cv::Mat& image, int ksize);

    // Step 2: P(intensity | seed class) as 256 probabilities that sum to 1, from
    // the pixels of `channel` marked `which`, smoothed with a box filter of
    // width `smoothing`. Every entry is strictly positive so -ln P is finite.
    std::vector<double> seed_histogram(const cv::Mat& channel, const cv::Mat& seeds, uchar which, int smoothing);

    // Edge detection (Sobel): gradient magnitude scaled to 0..255. The boundary
    // weights of the graph are a pairwise version of this edge-strength map.
    cv::Mat sobel_edge_map(const cv::Mat& image);

    // Step 6: morphological opening (removes specks) then closing (fills holes).
    cv::Mat clean_mask(const cv::Mat& mask, int radius);

    // The image with the object boundary (green), tint, and the seeds drawn on it
    // (object seeds red, background seeds blue).
    cv::Mat draw_overlay(const cv::Mat& image, const cv::Mat& mask, const cv::Mat& seeds);

    // Step 7: compare a mask with a ground truth (pixels marked GT_UNKNOWN skipped).
    struct Error
    {
        double misclassified_percent = 0; // wrong pixels / counted pixels * 100 (as in the paper)
        double iou = 0;                   // intersection over union of the object
        double dice = 0;
        long long counted = 0;
    };
    Error evaluate(const cv::Mat& mask, const cv::Mat& ground_truth);

    // ---- input and test data ----

    // Reads a dataset scribble image (light = object stroke, red = background
    // stroke, black = nothing) into SEED_* values. Throws if the file is missing.
    cv::Mat load_seeds(const std::string& path);

    // Writes seeds in the same format load_seeds() reads (pale yellow = object,
    // red = background, black = nothing), so strokes painted in prog2 can be
    // replayed later by prog1. Use a lossless format such as .png.
    void save_seeds(const std::string& path, const cv::Mat& seeds);

    // Reads a ground-truth image into GT_* values (dark -> 0, light -> 255, grey -> 128).
    cv::Mat load_ground_truth(const std::string& path);

    // A noisy picture of a bright ellipse on a darker background, its exact
    // ground truth, and simple seeds (a dot inside the ellipse, a frame around
    // the border). Deterministic for a given `seed`.
    struct Synthetic
    {
        cv::Mat image;        // CV_8UC3
        cv::Mat ground_truth; // 0 / 255
        cv::Mat seeds;
    };
    Synthetic make_synthetic(int width, int height, double noise_sigma, unsigned seed);
}

#endif