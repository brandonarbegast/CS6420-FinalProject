/******************************************************************************
 *  File: alg_segmentation.cpp
 *
 *  Implementation of the interactive graph-cut segmentation pipeline.
 *  OpenCV is used only for basic image operations (reading files, box filter,
 *  Sobel, morphology); the histograms, the graph construction, and the
 *  max-flow / min-cut are written here and in alg_maxflow.cpp.
 ******************************************************************************/

#include "alg_segmentation.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace seg
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        double since(Clock::time_point start)
        {
            return std::chrono::duration<double>(Clock::now() - start).count();
        }

        // Capacities are integers; real-valued weights are scaled by this first.
        constexpr double SCALE = 1000.0;
        constexpr double PROB_FLOOR = 1e-6;
    }

    /*---------------------------------------------------------------------
     * Step 1: box filter
     *-------------------------------------------------------------------*/
    cv::Mat box_filter(const cv::Mat& image, int ksize)
    {
        if (ksize <= 1)
            return image.clone();
        cv::Mat out;
        cv::blur(image, out, cv::Size(ksize, ksize));
        return out;
    }

    /*---------------------------------------------------------------------
     * Step 2: histogram of the seed pixels, smoothed with a 1-D box filter
     *-------------------------------------------------------------------*/
    std::vector<double> seed_histogram(const cv::Mat& channel, const cv::Mat& seeds, uchar which, int smoothing)
    {
        CV_Assert(channel.type() == CV_8UC1 && seeds.type() == CV_8UC1 && channel.size() == seeds.size());

        std::vector<double> count(256, 0.0);
        long long total = 0;
        for (int y = 0; y < channel.rows; y++)
        {
            const uchar* c = channel.ptr<uchar>(y);
            const uchar* s = seeds.ptr<uchar>(y);
            for (int x = 0; x < channel.cols; x++)
                if (s[x] == which)
                {
                    count[c[x]] += 1.0;
                    ++total;
                }
        }
        if (total == 0)
            throw std::invalid_argument("seed_histogram: no seed pixels of this kind");

        // Box filter over the bins: each bin becomes the mean of its neighbours.
        std::vector<double> smooth = count;
        if (smoothing > 1)
        {
            const int r = smoothing / 2;
            for (int i = 0; i < 256; i++)
            {
                int lo = std::max(0, i - r), hi = std::min(255, i + r);
                double sum = 0;
                for (int j = lo; j <= hi; j++)
                    sum += count[(std::size_t)j];
                smooth[(std::size_t)i] = sum / (hi - lo + 1);
            }
        }

        double sum = 0;
        for (double v : smooth)
            sum += v;
        for (double& v : smooth)
            v = (v / sum + PROB_FLOOR) / (1.0 + 256.0 * PROB_FLOOR); // normalised, never zero
        return smooth;
    }

    /*---------------------------------------------------------------------
     * Edge detection: Sobel gradient magnitude
     *-------------------------------------------------------------------*/
    cv::Mat sobel_edge_map(const cv::Mat& image)
    {
        cv::Mat gray = image;
        if (image.channels() == 3)
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

        cv::Mat gx, gy, magnitude, out;
        cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
        cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
        cv::magnitude(gx, gy, magnitude);
        cv::normalize(magnitude, out, 0, 255, cv::NORM_MINMAX, CV_8U);
        return out;
    }

    /*---------------------------------------------------------------------
     * Step 6: morphological opening then closing
     *-------------------------------------------------------------------*/
    cv::Mat clean_mask(const cv::Mat& mask, int radius)
    {
        if (radius <= 0)
            return mask.clone();
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * radius + 1, 2 * radius + 1));
        cv::Mat out;
        cv::morphologyEx(mask, out, cv::MORPH_OPEN, kernel);  // erosion then dilation: removes specks
        cv::morphologyEx(out, out, cv::MORPH_CLOSE, kernel);  // dilation then erosion: fills holes
        return out;
    }

    /*---------------------------------------------------------------------
     * The segmentation itself
     *-------------------------------------------------------------------*/
    Result segment(const cv::Mat& image, const cv::Mat& seeds, const Params& params)
    {
        if (image.empty() || (image.type() != CV_8UC3 && image.type() != CV_8UC1))
            throw std::invalid_argument("segment: the image must be 8-bit, 1 or 3 channels");
        if (seeds.type() != CV_8UC1 || seeds.size() != image.size())
            throw std::invalid_argument("segment: the seed image must be CV_8UC1 and the same size as the image");
        if (params.sigma <= 0.0 || params.lambda < 0.0)
            throw std::invalid_argument("segment: sigma must be > 0 and lambda >= 0");
        if (params.neighborhood != 4 && params.neighborhood != 8)
            throw std::invalid_argument("segment: the neighborhood must be 4 or 8");

        long long n_obj = cv::countNonZero(seeds == SEED_OBJECT);
        long long n_bkg = cv::countNonZero(seeds == SEED_BACKGROUND);
        if (n_obj == 0 || n_bkg == 0)
            throw std::invalid_argument("segment: at least one object seed and one background seed are needed");

        Result result;
        const auto total_start = Clock::now();

        // ---- Step 1: box filter ----
        auto t0 = Clock::now();
        cv::Mat img = box_filter(image, params.prefilter_ksize);
        result.seconds.prefilter = since(t0);

        // ---- Step 2: histograms of the seeds -> regional costs ----
        t0 = Clock::now();
        const bool color = (params.feature == FeatureMode::Color && img.channels() == 3);
        std::vector<cv::Mat> planes;
        if (color)
            cv::split(img, planes);
        else if (img.channels() == 3)
        {
            cv::Mat gray;
            cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
            planes.push_back(gray);
        }
        else
            planes.push_back(img);
        const int C = (int)planes.size();

        // cost_obj[c][v] = -ln P(v | object), cost_bkg likewise. With colour, the
        // three channels are treated as independent, so their costs add.
        std::vector<std::array<double, 256>> cost_obj((std::size_t)C), cost_bkg((std::size_t)C);
        for (int c = 0; c < C; c++)
        {
            std::vector<double> ho = seed_histogram(planes[(std::size_t)c], seeds, SEED_OBJECT, params.histogram_smoothing);
            std::vector<double> hb = seed_histogram(planes[(std::size_t)c], seeds, SEED_BACKGROUND, params.histogram_smoothing);
            for (int v = 0; v < 256; v++)
            {
                cost_obj[(std::size_t)c][(std::size_t)v] = -std::log(ho[(std::size_t)v]);
                cost_bkg[(std::size_t)c][(std::size_t)v] = -std::log(hb[(std::size_t)v]);
            }
        }
        result.seconds.histograms = since(t0);

        const int H = img.rows, W = img.cols;
        const int N = H * W, S = N, T = N + 1; // S = object terminal, T = background terminal

        // Pixel features in one contiguous array: feat[p * C + c].
        std::vector<uchar> feat((std::size_t)N * C);
        for (int c = 0; c < C; c++)
            for (int y = 0; y < H; y++)
            {
                const uchar* row = planes[(std::size_t)c].ptr<uchar>(y);
                for (int x = 0; x < W; x++)
                    feat[((std::size_t)y * W + x) * C + c] = row[x];
            }

        FlowNetwork net(N + 2);
        const int nb = params.neighborhood == 4 ? 2 : 4;
        net.reserve_arcs((std::size_t)N * (2 * nb + 4));

        // ---- Steps 3-4: n-links. B{p,q} = exp(-d^2 / (2 sigma^2)) / dist(p,q) ----
        t0 = Clock::now();
        // Look-up tables over the (integer) squared feature difference d2.
        const int MAXD2 = 255 * 255;
        std::vector<FlowNetwork::Cap> w_axis((std::size_t)MAXD2 + 1), w_diag((std::size_t)MAXD2 + 1);
        for (int d2 = 0; d2 <= MAXD2; d2++)
        {
            double b = std::exp(-(double)d2 / (2.0 * params.sigma * params.sigma));
            w_axis[(std::size_t)d2] = (FlowNetwork::Cap)std::llround(b * SCALE);
            w_diag[(std::size_t)d2] = (FlowNetwork::Cap)std::llround(b / std::sqrt(2.0) * SCALE);
        }

        static const int dx[4] = { 1, 0, 1, -1 };
        static const int dy[4] = { 0, 1, 1, 1 };
        std::vector<FlowNetwork::Cap> nsum((std::size_t)N, 0); // sum of n-link weights at each pixel
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                const int p = y * W + x;
                for (int k = 0; k < nb; k++)
                {
                    const int nx = x + dx[k], ny = y + dy[k];
                    if (nx < 0 || nx >= W || ny >= H)
                        continue;
                    const int q = ny * W + nx;

                    int d2 = 0;
                    for (int c = 0; c < C; c++)
                    {
                        int d = (int)feat[(std::size_t)p * C + c] - (int)feat[(std::size_t)q * C + c];
                        d2 += d * d;
                    }
                    d2 /= C; // mean squared difference over the channels

                    FlowNetwork::Cap w = (k < 2) ? w_axis[(std::size_t)d2] : w_diag[(std::size_t)d2];
                    if (w > 0)
                    {
                        net.add_edge(p, q, w, w); // undirected: the same weight both ways
                        nsum[(std::size_t)p] += w;
                        nsum[(std::size_t)q] += w;
                    }
                }
            }
        result.seconds.nlinks = since(t0);

        // ---- t-links: regional terms and the hard seed constraints ----
        t0 = Clock::now();
        // K is larger than any possible sum of n-links, so a seed's terminal link
        // can never be the cheapest thing to cut: seeds keep their label.
        const FlowNetwork::Cap K = 1 + *std::max_element(nsum.begin(), nsum.end());
        for (int y = 0; y < H; y++)
        {
            const uchar* srow = seeds.ptr<uchar>(y);
            for (int x = 0; x < W; x++)
            {
                const int p = y * W + x;
                if (srow[x] == SEED_OBJECT)
                    net.add_edge(S, p, K);
                else if (srow[x] == SEED_BACKGROUND)
                    net.add_edge(p, T, K);
                else
                {
                    double r_obj = 0, r_bkg = 0;
                    for (int c = 0; c < C; c++)
                    {
                        const int v = feat[(std::size_t)p * C + c];
                        r_obj += cost_obj[(std::size_t)c][(std::size_t)v];
                        r_bkg += cost_bkg[(std::size_t)c][(std::size_t)v];
                    }
                    // {p,S} costs lambda * R_p("bkg") (paid if p ends up labelled background),
                    // {p,T} costs lambda * R_p("obj") (paid if p ends up labelled object).
                    FlowNetwork::Cap to_s = (FlowNetwork::Cap)std::llround(params.lambda * r_bkg * SCALE);
                    FlowNetwork::Cap to_t = (FlowNetwork::Cap)std::llround(params.lambda * r_obj * SCALE);
                    if (to_s > 0)
                        net.add_edge(S, p, to_s);
                    if (to_t > 0)
                        net.add_edge(p, T, to_t);
                }
            }
        }
        result.seconds.tlinks = since(t0);
        result.nodes = N + 2;
        result.arcs = net.num_arcs();

        // ---- Step 5: max-flow / min-cut ----
        t0 = Clock::now();
        if (params.algorithm == FlowAlgorithm::Dinic)
            result.flow = net.dinic(S, T);
        else
            result.flow = net.edmonds_karp(S, T, params.time_limit_seconds);
        result.seconds.maxflow = since(t0);
        result.completed = result.flow.completed;

        result.mask = cv::Mat::zeros(H, W, CV_8UC1);
        if (result.completed)
        {
            // Pixels still reachable from S in the residual graph are on the object side of the cut.
            std::vector<char> side = net.source_side(S);
            for (int y = 0; y < H; y++)
            {
                uchar* m = result.mask.ptr<uchar>(y);
                for (int x = 0; x < W; x++)
                    m[x] = side[(std::size_t)y * W + x] ? 255 : 0;
            }

            // ---- Step 6: optional clean-up (the seeds stay fixed) ----
            t0 = Clock::now();
            if (params.cleanup_radius > 0)
            {
                result.mask = clean_mask(result.mask, params.cleanup_radius);
                result.mask.setTo(255, seeds == SEED_OBJECT);
                result.mask.setTo(0, seeds == SEED_BACKGROUND);
            }
            result.seconds.cleanup = since(t0);
        }

        result.seconds.total = since(total_start);
        return result;
    }

    /*---------------------------------------------------------------------
     * Display
     *-------------------------------------------------------------------*/
    cv::Mat draw_overlay(const cv::Mat& image, const cv::Mat& mask, const cv::Mat& seeds)
    {
        cv::Mat out;
        if (image.channels() == 1)
            cv::cvtColor(image, out, cv::COLOR_GRAY2BGR);
        else
            out = image.clone();

        if (!mask.empty())
        {
            cv::Mat tint = out.clone();
            tint.setTo(cv::Scalar(0, 200, 255), mask > 0);
            cv::addWeighted(out, 0.75, tint, 0.25, 0, out);

            cv::Mat eroded, boundary;
            cv::erode(mask, eroded, cv::Mat()); // 3x3
            cv::subtract(mask, eroded, boundary); // morphological gradient: the object's edge
            out.setTo(cv::Scalar(0, 255, 0), boundary > 0);
        }
        if (!seeds.empty())
        {
            out.setTo(cv::Scalar(0, 0, 255), seeds == SEED_OBJECT);
            out.setTo(cv::Scalar(255, 0, 0), seeds == SEED_BACKGROUND);
        }
        return out;
    }

    /*---------------------------------------------------------------------
     * Evaluation
     *-------------------------------------------------------------------*/
    Error evaluate(const cv::Mat& mask, const cv::Mat& ground_truth)
    {
        if (mask.type() != CV_8UC1 || ground_truth.type() != CV_8UC1 || mask.size() != ground_truth.size())
            throw std::invalid_argument("evaluate: mask and ground truth must be CV_8UC1 and the same size");

        long long tp = 0, fp = 0, fn = 0, tn = 0;
        for (int y = 0; y < mask.rows; y++)
        {
            const uchar* m = mask.ptr<uchar>(y);
            const uchar* g = ground_truth.ptr<uchar>(y);
            for (int x = 0; x < mask.cols; x++)
            {
                if (g[x] == GT_UNKNOWN)
                    continue;
                const bool predicted = m[x] > 127, truth = g[x] == GT_OBJECT;
                if (predicted && truth) ++tp;
                else if (predicted && !truth) ++fp;
                else if (!predicted && truth) ++fn;
                else ++tn;
            }
        }

        Error e;
        e.counted = tp + fp + fn + tn;
        if (e.counted > 0)
            e.misclassified_percent = 100.0 * (double)(fp + fn) / (double)e.counted;
        e.iou = (tp + fp + fn) > 0 ? (double)tp / (double)(tp + fp + fn) : 1.0;
        e.dice = (2 * tp + fp + fn) > 0 ? 2.0 * (double)tp / (double)(2 * tp + fp + fn) : 1.0;
        return e;
    }

    /*---------------------------------------------------------------------
     * Input
     *-------------------------------------------------------------------*/
    cv::Mat load_seeds(const std::string& path)
    {
        cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
        if (bgr.empty())
            throw std::runtime_error("could not read the seed image " + path);

        cv::Mat seeds = cv::Mat::zeros(bgr.size(), CV_8UC1);
        for (int y = 0; y < bgr.rows; y++)
            for (int x = 0; x < bgr.cols; x++)
            {
                cv::Vec3b px = bgr.at<cv::Vec3b>(y, x); // B, G, R
                if (px[0] < 80 && px[1] < 80 && px[2] > 150)
                    seeds.at<uchar>(y, x) = SEED_BACKGROUND; // red stroke
                else if (px[1] > 150 && px[2] > 150)
                    seeds.at<uchar>(y, x) = SEED_OBJECT;     // light (pale yellow) stroke
            }
        return seeds;
    }

    void save_seeds(const std::string& path, const cv::Mat& seeds)
    {
        if (seeds.type() != CV_8UC1)
            throw std::invalid_argument("save_seeds: the seed image must be CV_8UC1");
        cv::Mat bgr = cv::Mat::zeros(seeds.size(), CV_8UC3);
        bgr.setTo(cv::Scalar(207, 255, 255), seeds == SEED_OBJECT);    // pale yellow (BGR)
        bgr.setTo(cv::Scalar(0, 0, 219), seeds == SEED_BACKGROUND);    // red (BGR)
        if (!cv::imwrite(path, bgr))
            throw std::runtime_error("could not write the seed image " + path);
    }

    cv::Mat load_ground_truth(const std::string& path)
    {
        cv::Mat gray = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (gray.empty())
            throw std::runtime_error("could not read the ground-truth image " + path);

        cv::Mat gt(gray.size(), CV_8UC1, cv::Scalar(GT_UNKNOWN));
        gt.setTo(GT_OBJECT, gray > 200);
        gt.setTo(GT_BACKGROUND, gray < 50);
        return gt;
    }

    Synthetic make_synthetic(int width, int height, double noise_sigma, unsigned seed)
    {
        if (width < 8 || height < 8)
            throw std::invalid_argument("make_synthetic: the image must be at least 8 x 8");

        Synthetic s;
        const cv::Point centre(width / 2, height / 2);
        s.ground_truth = cv::Mat::zeros(height, width, CV_8UC1);
        cv::ellipse(s.ground_truth, centre, cv::Size((int)(0.30 * width), (int)(0.30 * height)), 0, 0, 360,
            cv::Scalar(GT_OBJECT), -1);

        // Bright object (170) on a darker background (90), plus Gaussian noise.
        cv::Mat base(height, width, CV_32FC1, cv::Scalar(90));
        base.setTo(170, s.ground_truth == GT_OBJECT);
        cv::Mat noise(height, width, CV_32FC1);
        cv::RNG rng(seed);
        rng.fill(noise, cv::RNG::NORMAL, 0.0, noise_sigma);
        base += noise;

        // Slightly different gains per channel so the colour mode has something to use.
        std::vector<cv::Mat> channels(3);
        const double gain[3] = { 0.85, 1.0, 1.1 };
        for (int c = 0; c < 3; c++)
            base.convertTo(channels[(std::size_t)c], CV_8UC1, gain[c]); // saturates to 0..255
        cv::merge(channels, s.image);

        // Seeds: a dot inside the ellipse, a frame around the border.
        s.seeds = cv::Mat::zeros(height, width, CV_8UC1);
        const int dot = std::max(2, std::min(width, height) / 12);
        cv::circle(s.seeds, centre, dot, cv::Scalar(SEED_OBJECT), -1);
        const int frame = std::max(2, std::min(width, height) / 50);
        cv::rectangle(s.seeds, cv::Point(0, 0), cv::Point(width - 1, height - 1), cv::Scalar(SEED_BACKGROUND), 2 * frame);
        return s;
    }
}