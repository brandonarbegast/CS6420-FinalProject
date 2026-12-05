#pragma once

#include "alg_segmentation.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>

class BenchmarkReport
{
public:
    BenchmarkReport(const std::filesystem::path& folder, int set, std::size_t found,
        std::size_t expected, const seg::Params& params, int max_dim, bool has_reference)
        : folder_(folder)
    {
        std::filesystem::create_directories(folder_ / "images");
        intro_ << "<p>Scribble set " << set << " | " << found << " of " << expected << " photos | "
            << (params.algorithm == seg::FlowAlgorithm::Dinic ? "Dinic" : "Edmonds-Karp")
            << " | " << (params.feature == seg::FeatureMode::Gray ? "Grayscale" : "BGR")
            << " | Lambda " << params.lambda << " | Sigma " << params.sigma
            << " | Blur " << params.prefilter_ksize << " | Cleanup " << params.cleanup_radius;
        if (max_dim == 0)
            intro_ << " | Native size";
        else
            intro_ << " | Longest side capped at " << max_dim;
        intro_ << "</p><p>Orange shows false foreground, blue shows missed foreground, "
            << "and gray shows unlabeled pixels excluded from scoring.</p>";
        if (has_reference)
            intro_ << "<p>Published errors are listed for matching photos. The paper's original "
                << "scribbles and per-photo settings were unavailable. "
                << "<a href='https://www.cs.mcgill.ca/~fmanna/ecse626/"
                << "InteractiveImageSegmentation_Report.pdf'>Mannan, Figure 2</a></p>";
        csv_ << "image,width,height,error_percent,iou,published_error_percent,difference_pp,"
            << "max_flow_ms,total_ms,status\n";
    }

    void add(const std::string& name, const cv::Mat& photo, const cv::Mat& seeds,
        const cv::Mat& truth, const seg::Result& result, const seg::Error& accuracy,
        const double* reference)
    {
        cases_ << "<section><h2>" << escape(name) << "</h2>";
        csv_ << '"';
        for (char c : name)
            csv_ << (c == '"' ? "\"\"" : std::string(1, c));
        csv_ << "\"," << photo.cols << ',' << photo.rows << ',';

        if (!result.completed)
        {
            cases_ << "<p>Stopped at the solver time limit.</p></section>";
            csv_ << ",,,,,,timeout\n";
            return;
        }

        const std::string prefix = "images/" + std::to_string(++completed_);
        error_sum_ += accuracy.misclassified_percent;
        iou_sum_ += accuracy.iou;

        cv::Mat foreground = cv::Mat::zeros(photo.size(), photo.type());
        photo.copyTo(foreground, result.mask);
        cv::Mat errors(photo.size(), CV_8UC3, cv::Scalar(24, 26, 29));
        errors.setTo(cv::Scalar(0, 133, 255), (result.mask > 127) & (truth == seg::GT_BACKGROUND));
        errors.setTo(cv::Scalar(255, 165, 66), (result.mask <= 127) & (truth == seg::GT_OBJECT));
        errors.setTo(cv::Scalar(118, 118, 118), truth == seg::GT_UNKNOWN);

        const std::string mask_path = prefix + "-mask.png";
        write_image(mask_path, result.mask);
        cases_ << std::fixed << std::setprecision(2) << "<p><b>" << accuracy.misclassified_percent
            << "% pixel error</b> | IoU " << std::setprecision(3) << accuracy.iou
            << " | " << photo.cols << " &times; " << photo.rows
            << " | " << std::setprecision(1) << result.seconds.total * 1000 << " ms";
        csv_ << std::fixed << std::setprecision(6) << accuracy.misclassified_percent
            << ',' << accuracy.iou << ',';
        if (reference)
        {
            const double difference = accuracy.misclassified_percent - *reference;
            cases_ << std::setprecision(2) << " | Published " << *reference << "% | "
                << std::showpos << difference << std::noshowpos << " percentage points";
            csv_ << *reference << ',' << difference;
        }
        else
            csv_ << ',';
        csv_ << ',' << result.seconds.maxflow * 1000 << ',' << result.seconds.total * 1000
            << ",complete\n";
        cases_ << " | <a href='" << mask_path << "'>Binary mask</a></p><div class='images'>";
        panel("Input and strokes", prefix + "-seeds.png", seg::draw_overlay(photo, {}, seeds));
        panel("Extracted foreground", prefix + "-result.png", foreground);
        panel("Ground truth", prefix + "-truth.png", truth);
        panel("Pixel errors", prefix + "-errors.png", errors);
        cases_ << "</div></section>\n";
    }

    void finish()
    {
        if (completed_)
            intro_ << std::fixed << std::setprecision(2) << "<p><b>Mean pixel error "
                << error_sum_ / completed_ << "%</b> | Mean IoU " << std::setprecision(3)
                << iou_sum_ / completed_ << " | " << completed_ << " completed</p>";
        write_text("metrics.csv", csv_.str());
        write_text("index.html", R"(<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Graph-cut benchmark</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;color:#19282e;background:#f3f6f7;
     max-width:1180px;margin:24px auto;padding:0 16px}
section{background:white;border:1px solid #ced7db;padding:16px;margin:18px 0}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:12px}
figure{margin:0}img{display:block;width:100%;height:220px;object-fit:contain;background:#191c1f}
figcaption{margin-top:4px}h2{margin:0}a{color:#104b79}
</style><main><h1>Graph-cut benchmark</h1>)" + intro_.str()
            + "<p><a href='metrics.csv'>Download metrics CSV</a></p>"
            + cases_.str() + "</main></html>");
    }

private:
    static std::string escape(const std::string& value)
    {
        std::string result;
        for (char c : value)
        {
            if (c == '&') result += "&amp;";
            else if (c == '<') result += "&lt;";
            else if (c == '>') result += "&gt;";
            else result += c;
        }
        return result;
    }

    void write_image(const std::string& name, const cv::Mat& image) const
    {
        const auto path = folder_ / name;
        if (!cv::imwrite(path.string(), image))
            throw std::runtime_error("Could not write " + path.string());
    }

    void write_text(const std::string& name, const std::string& text) const
    {
        std::ofstream out(folder_ / name, std::ios::binary);
        if (!(out << text) || !(out.flush()))
            throw std::runtime_error("Could not write " + (folder_ / name).string());
    }

    void panel(const char* caption, const std::string& path, const cv::Mat& image)
    {
        write_image(path, image);
        cases_ << "<figure><a href='" << path << "'><img loading='lazy' src='" << path
            << "' alt='" << caption << "'></a><figcaption>" << caption << "</figcaption></figure>";
    }

    std::filesystem::path folder_;
    std::ostringstream intro_, cases_, csv_;
    std::size_t completed_ = 0;
    double error_sum_ = 0, iou_sum_ = 0;
};
