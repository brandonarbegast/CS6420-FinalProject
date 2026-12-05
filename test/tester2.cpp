#define CATCH_CONFIG_MAIN // Tells Catch2 to provide a main() function
#include <catch2/catch_all.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <filesystem>

#include "alg_segmentation.h"

using namespace seg;

// ---------------------------------------------------------------------
// The complete pipeline on a picture with a known answer
// ---------------------------------------------------------------------

TEST_CASE("Graph-cut segmentation recovers a noisy ellipse", "[segment][accuracy]")
{
    Synthetic s = make_synthetic(120, 90, 12.0, 1);
    Result r = segment(s.image, s.seeds, Params{});

    REQUIRE(r.completed);
    Error e = evaluate(r.mask, s.ground_truth);
    INFO("misclassified: " << e.misclassified_percent << "%  IoU: " << e.iou);
    CHECK(e.misclassified_percent < 3.0);
    CHECK(e.iou > 0.95);
}

TEST_CASE("The seeds are hard constraints", "[segment][seeds]")
{
    Synthetic s = make_synthetic(80, 60, 25.0, 2); // noisy on purpose

    for (double lambda : {0.0, 1.0, 10.0, 100.0})
    {
        Params p;
        p.lambda = lambda;
        Result r = segment(s.image, s.seeds, p);
        INFO("lambda = " << lambda);
        // Every object seed is labelled object, every background seed background.
        CHECK(cv::countNonZero((s.seeds == SEED_OBJECT) & (r.mask == 0)) == 0);
        CHECK(cv::countNonZero((s.seeds == SEED_BACKGROUND) & (r.mask != 0)) == 0);
    }
}

TEST_CASE("Dinic and Edmonds-Karp give the identical segmentation", "[segment][maxflow]")
{
    Synthetic s = make_synthetic(40, 30, 15.0, 3);

    Params dinic, ek;
    dinic.algorithm = FlowAlgorithm::Dinic;
    ek.algorithm = FlowAlgorithm::EdmondsKarp;

    Result a = segment(s.image, s.seeds, dinic);
    Result b = segment(s.image, s.seeds, ek);

    REQUIRE(a.completed);
    REQUIRE(b.completed);
    CHECK(a.flow.flow == b.flow.flow);                      // same minimum cut value
    CHECK(cv::countNonZero(a.mask != b.mask) == 0);          // same labelling
}

TEST_CASE("Both neighbourhoods and colour mode work", "[segment][options]")
{
    Synthetic s = make_synthetic(100, 80, 12.0, 4);

    SECTION("4 neighbours")
    {
        Params p;
        p.neighborhood = 4;
        Error e = evaluate(segment(s.image, s.seeds, p).mask, s.ground_truth);
        CHECK(e.misclassified_percent < 5.0);
    }

    SECTION("8 neighbours")
    {
        Params p;
        p.neighborhood = 8;
        Error e = evaluate(segment(s.image, s.seeds, p).mask, s.ground_truth);
        CHECK(e.misclassified_percent < 5.0);
    }

    SECTION("colour histograms")
    {
        Params p;
        p.feature = FeatureMode::Color;
        Error e = evaluate(segment(s.image, s.seeds, p).mask, s.ground_truth);
        CHECK(e.misclassified_percent < 3.0);
    }

    SECTION("box-filter pre-processing and morphological clean-up")
    {
        Params p;
        p.prefilter_ksize = 3;
        p.cleanup_radius = 2;
        Result r = segment(s.image, s.seeds, p);
        CHECK(evaluate(r.mask, s.ground_truth).misclassified_percent < 5.0);
        CHECK(cv::countNonZero((s.seeds == SEED_OBJECT) & (r.mask == 0)) == 0); // seeds survive clean-up
    }

    SECTION("a grey-scale input image")
    {
        cv::Mat gray;
        cv::cvtColor(s.image, gray, cv::COLOR_BGR2GRAY);
        Error e = evaluate(segment(gray, s.seeds, Params{}).mask, s.ground_truth);
        CHECK(e.misclassified_percent < 5.0);
    }
}

TEST_CASE("Statistics describe the graph that was cut", "[segment][stats]")
{
    Synthetic s = make_synthetic(60, 40, 10.0, 5);
    Result r = segment(s.image, s.seeds, Params{});

    CHECK(r.nodes == 60 * 40 + 2);       // one node per pixel plus two terminals
    CHECK(r.arcs > (std::size_t)(60 * 40));
    CHECK(r.flow.flow > 0);
    CHECK(r.seconds.total >= r.seconds.maxflow);
}

// ---------------------------------------------------------------------
// The individual image-processing steps
// ---------------------------------------------------------------------

TEST_CASE("Seed histograms are proper probability tables", "[steps][histogram]")
{
    cv::Mat channel(10, 10, CV_8UC1, cv::Scalar(30));
    channel.colRange(0, 5).setTo(100);
    cv::Mat seeds = cv::Mat::zeros(10, 10, CV_8UC1);
    seeds.colRange(0, 5).setTo(SEED_OBJECT); // the seeds all sit on intensity 100

    SECTION("sums to one and is never zero")
    {
        std::vector<double> h = seed_histogram(channel, seeds, SEED_OBJECT, 5);
        REQUIRE(h.size() == 256);
        double sum = 0;
        for (double v : h)
        {
            CHECK(v > 0.0); // so -ln(P) is always finite
            sum += v;
        }
        CHECK(sum == Catch::Approx(1.0).margin(1e-9));
    }

    SECTION("peaks where the seeds are")
    {
        std::vector<double> h = seed_histogram(channel, seeds, SEED_OBJECT, 0);
        CHECK(h[100] > 0.99);
        CHECK(h[30] < 0.001);
    }

    SECTION("the box filter spreads the peak to nearby intensities")
    {
        std::vector<double> sharp = seed_histogram(channel, seeds, SEED_OBJECT, 0);
        std::vector<double> smooth = seed_histogram(channel, seeds, SEED_OBJECT, 9);
        CHECK(smooth[102] > sharp[102]);
        CHECK(smooth[100] < sharp[100]);
    }

    SECTION("no seeds of a kind is an error")
    {
        CHECK_THROWS_AS(seed_histogram(channel, seeds, SEED_BACKGROUND, 5), std::invalid_argument);
    }
}

TEST_CASE("The box filter smooths noise", "[steps][filter]")
{
    cv::Mat noisy(60, 60, CV_8UC1);
    cv::RNG rng(1);
    rng.fill(noisy, cv::RNG::NORMAL, 128, 30);

    cv::Mat smooth = box_filter(noisy, 5);
    cv::Scalar m1, s1, m2, s2;
    cv::meanStdDev(noisy, m1, s1);
    cv::meanStdDev(smooth, m2, s2);

    CHECK(s2[0] < 0.5 * s1[0]);                          // much less noise
    CHECK(m2[0] == Catch::Approx(m1[0]).margin(3.0));    // same average brightness
    CHECK(cv::countNonZero(box_filter(noisy, 1) != noisy) == 0); // size 1: unchanged
}

TEST_CASE("Sobel finds the edge and nothing else", "[steps][edge]")
{
    cv::Mat step(40, 40, CV_8UC1, cv::Scalar(20));
    step.colRange(20, 40).setTo(220); // a vertical edge between columns 19 and 20

    cv::Mat edges = sobel_edge_map(step);
    CHECK(edges.at<uchar>(20, 19) > 200);
    CHECK(edges.at<uchar>(20, 20) > 200);
    CHECK(edges.at<uchar>(20, 5) == 0);
    CHECK(edges.at<uchar>(20, 35) == 0);
}

TEST_CASE("Opening removes specks and closing fills holes", "[steps][morphology]")
{
    cv::Mat mask = cv::Mat::zeros(40, 40, CV_8UC1);
    mask(cv::Rect(10, 10, 20, 20)).setTo(255); // the object
    mask.at<uchar>(2, 2) = 255;                // an isolated speck
    mask.at<uchar>(20, 20) = 0;                // a one-pixel hole

    cv::Mat clean = clean_mask(mask, 2);
    CHECK(clean.at<uchar>(2, 2) == 0);         // speck gone
    CHECK(clean.at<uchar>(20, 20) == 255);     // hole filled
    CHECK(clean.at<uchar>(15, 15) == 255);     // object intact
    CHECK(cv::countNonZero(clean_mask(mask, 0) != mask) == 0); // radius 0: unchanged
}

// ---------------------------------------------------------------------
// Evaluation and input
// ---------------------------------------------------------------------

TEST_CASE("evaluate() counts errors the way the paper does", "[evaluate]")
{
    const uchar gt_data[8] = { 255, 255, 0, 0, 255, 128, 0, 0 };   // 128 = ignored
    const uchar mk_data[8] = { 255, 0, 0, 0, 255, 255, 255, 0 };
    cv::Mat gt(2, 4, CV_8UC1, (void*)gt_data), mask(2, 4, CV_8UC1, (void*)mk_data);

    Error e = evaluate(mask, gt);
    CHECK(e.counted == 7);                                         // the 128 pixel is skipped
    CHECK(e.misclassified_percent == Catch::Approx(100.0 * 2 / 7)); // 1 missed + 1 extra
    CHECK(e.iou == Catch::Approx(2.0 / 4.0));                      // TP=2, FP=1, FN=1
    CHECK(e.dice == Catch::Approx(4.0 / 6.0));

    CHECK(evaluate(gt, gt).misclassified_percent == Catch::Approx(0.0));
    CHECK_THROWS_AS(evaluate(mask, cv::Mat::zeros(3, 3, CV_8UC1)), std::invalid_argument);
}

TEST_CASE("Dataset scribbles and ground truth are read correctly", "[input]")
{
    namespace fs = std::filesystem;
    const std::string seed_path = (fs::temp_directory_path() / "seg_test_scribble.png").string();
    const std::string gt_path = (fs::temp_directory_path() / "seg_test_gt.png").string();

    // The dataset uses black = nothing, pale yellow = object, red = background.
    cv::Mat scribble(3, 3, CV_8UC3, cv::Scalar(0, 0, 0));
    scribble.at<cv::Vec3b>(0, 0) = cv::Vec3b(207, 255, 255); // pale yellow (BGR)
    scribble.at<cv::Vec3b>(2, 2) = cv::Vec3b(0, 0, 219);     // red (BGR)
    REQUIRE(cv::imwrite(seed_path, scribble));

    cv::Mat gt_in(1, 3, CV_8UC1);
    gt_in.at<uchar>(0, 0) = 0;
    gt_in.at<uchar>(0, 1) = 128;
    gt_in.at<uchar>(0, 2) = 255;
    REQUIRE(cv::imwrite(gt_path, gt_in));

    cv::Mat seeds = load_seeds(seed_path);
    CHECK(seeds.at<uchar>(0, 0) == SEED_OBJECT);
    CHECK(seeds.at<uchar>(2, 2) == SEED_BACKGROUND);
    CHECK(seeds.at<uchar>(1, 1) == SEED_NONE);

    cv::Mat gt = load_ground_truth(gt_path);
    CHECK(gt.at<uchar>(0, 0) == GT_BACKGROUND);
    CHECK(gt.at<uchar>(0, 1) == GT_UNKNOWN);
    CHECK(gt.at<uchar>(0, 2) == GT_OBJECT);

    CHECK_THROWS_AS(load_seeds("this_file_does_not_exist.png"), std::runtime_error);
    std::remove(seed_path.c_str());
    std::remove(gt_path.c_str());
}

// ---------------------------------------------------------------------
// Bad input
// ---------------------------------------------------------------------

TEST_CASE("Invalid input is rejected", "[segment][errors]")
{
    Synthetic s = make_synthetic(40, 30, 10.0, 6);

    SECTION("missing seeds")
    {
        cv::Mat no_object = s.seeds.clone();
        no_object.setTo(SEED_NONE, no_object == SEED_OBJECT);
        CHECK_THROWS_AS(segment(s.image, no_object, Params{}), std::invalid_argument);

        cv::Mat no_background = s.seeds.clone();
        no_background.setTo(SEED_NONE, no_background == SEED_BACKGROUND);
        CHECK_THROWS_AS(segment(s.image, no_background, Params{}), std::invalid_argument);
    }

    SECTION("bad parameters")
    {
        Params p;
        p.sigma = 0;
        CHECK_THROWS_AS(segment(s.image, s.seeds, p), std::invalid_argument);
        p = Params{};
        p.lambda = -1;
        CHECK_THROWS_AS(segment(s.image, s.seeds, p), std::invalid_argument);
        p = Params{};
        p.neighborhood = 6;
        CHECK_THROWS_AS(segment(s.image, s.seeds, p), std::invalid_argument);
    }

    SECTION("mismatched or empty images")
    {
        CHECK_THROWS_AS(segment(s.image, cv::Mat::zeros(10, 10, CV_8UC1), Params{}), std::invalid_argument);
        CHECK_THROWS_AS(segment(cv::Mat(), s.seeds, Params{}), std::invalid_argument);
    }

    SECTION("a flow algorithm that runs out of time reports it")
    {
        Synthetic big = make_synthetic(60, 45, 15.0, 7);
        Params p;
        p.algorithm = FlowAlgorithm::EdmondsKarp;
        p.time_limit_seconds = 1e-12;
        Result r = segment(big.image, big.seeds, p);
        CHECK(!r.completed);
        CHECK(cv::countNonZero(r.mask) == 0);
    }
}

TEST_CASE("Saved seeds can be loaded back unchanged", "[input][seeds]")
{
    namespace fs = std::filesystem;
    const std::string path = (fs::temp_directory_path() / "seg_test_roundtrip_seeds.png").string();

    Synthetic s = make_synthetic(50, 40, 10.0, 8);
    save_seeds(path, s.seeds);
    cv::Mat back = load_seeds(path);

    CHECK(back.size() == s.seeds.size());
    CHECK(cv::countNonZero(back != s.seeds) == 0);
    CHECK_THROWS_AS(save_seeds(path, cv::Mat::zeros(3, 3, CV_8UC3)), std::invalid_argument);
    std::remove(path.c_str());
}