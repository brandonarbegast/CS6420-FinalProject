/******************************************************************************
 *  File: part1.cpp  (prog1)
 *
 *  Batch experiments for the interactive graph-cut segmentation project.
 *
 *    prog1 dataset [--set 1|2] ...        the GrabCut benchmark and visual report
 *    prog1 image <photo> --seeds <png> [--gt <png>] ...   ONE image of your own
 *    prog1 folder <dir> ...               every image in a folder (see below)
 *    prog1 sweep ...                      mean error for a grid of lambda and sigma
 *    prog1 scaling ...                    Dinic vs Edmonds-Karp on synthetic images
 *
 *  Options shared by the segmentation modes:
 *    --lambda L  --sigma S  --algo dinic|ek  --color  --filter K  --cleanup R
 *    --hist-smooth W   width of the box filter applied to the seed histograms
 *    --max-dim D   shrink images so the longer side is at most D pixels
 *    --save        write the overlay and mask of every image
 *    --out DIR     output directory (dataset mode defaults to results/set-N)
 *    --reference F a CSV of "name,error_percent" (e.g. numbers read from the
 *                  paper); adds "paper %" and "diff" columns to the table
 *
 *  "folder" mode looks for  name.jpg  (or .png/.bmp)  together with
 *      name_seeds.png   the strokes (required)
 *      name_gt.png      the ground-truth mask: white = object (optional)
 ******************************************************************************/

#include "alg_segmentation.h"
#include "benchmark_report.h"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace seg;

namespace
{
    struct Options
    {
        std::string mode;
        std::string positional; // the photo (image mode) or the folder (folder mode)
        fs::path root, images, out;
        std::string seeds_path, gt_path, reference_path;
        int set = 1;
        Params params;
        int max_dim = 0;
        bool save = false;
        double ek_limit = 20.0;
        int max_width = 512;
    };

    fs::path find_existing_dir(const std::vector<fs::path>& candidates)
    {
        for (const fs::path& c : candidates)
            if (fs::is_directory(c))
                return c;
        return candidates.front();
    }

    Options parse(int argc, char* argv[])
    {
        Options o;
        o.mode = argc > 1 ? argv[1] : "dataset";
        o.root = find_existing_dir({ "../resources/grabcut", "resources/grabcut", "../../resources/grabcut", "../../../resources/grabcut" });

        for (int i = 2; i < argc; i++)
        {
            std::string a = argv[i];
            auto value = [&]() -> std::string
                {
                    if (i + 1 >= argc)
                        throw std::invalid_argument("missing value after " + a);
                    return argv[++i];
                };
            if (a.rfind("--", 0) != 0)
            {
                if (!o.positional.empty())
                    throw std::invalid_argument("unexpected argument " + a);
                o.positional = a;
            }
            else if (a == "--root") o.root = value();
            else if (a == "--images") o.images = value();
            else if (a == "--set") o.set = std::stoi(value());
            else if (a == "--lambda") o.params.lambda = std::stod(value());
            else if (a == "--sigma") o.params.sigma = std::stod(value());
            else if (a == "--algo") o.params.algorithm = (value() == "ek") ? FlowAlgorithm::EdmondsKarp : FlowAlgorithm::Dinic;
            else if (a == "--color") o.params.feature = FeatureMode::Color;
            else if (a == "--filter") o.params.prefilter_ksize = std::stoi(value());
            else if (a == "--cleanup") o.params.cleanup_radius = std::stoi(value());
            else if (a == "--hist-smooth") o.params.histogram_smoothing = std::stoi(value());
            else if (a == "--max-dim") o.max_dim = std::stoi(value());
            else if (a == "--save") o.save = true;
            else if (a == "--out") o.out = value();
            else if (a == "--seeds") o.seeds_path = value();
            else if (a == "--gt") o.gt_path = value();
            else if (a == "--reference") o.reference_path = value();
            else if (a == "--ek-limit") o.ek_limit = std::stod(value());
            else if (a == "--max-width") o.max_width = std::stoi(value());
            else throw std::invalid_argument("unknown option " + a);
        }
        if (o.set != 1 && o.set != 2)
            throw std::invalid_argument("--set must be 1 or 2");
        if (o.ek_limit < 0)
            throw std::invalid_argument("--ek-limit must be nonnegative");
        o.params.time_limit_seconds = o.ek_limit;
        if (o.images.empty())
            o.images = o.root / "images";
        return o;
    }

    // ---------------------------------------------------------------- shared reporting

    // "name,error_percent" lines (a header line, blank lines and # comments are ignored).
    using Reference = std::map<std::string, double>;

    std::string trim(std::string s)
    {
        const char* space = " \t\r\n";
        s.erase(0, s.find_first_not_of(space));
        s.erase(s.find_last_not_of(space) + 1);
        return s;
    }

    Reference read_reference(const std::string& path)
    {
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("could not open the reference file " + path);
        Reference ref;
        std::string line;
        while (std::getline(in, line))
        {
            line = trim(line);
            if (line.empty() || line[0] == '#')
                continue;
            std::size_t comma = line.find(',');
            if (comma == std::string::npos)
                continue;
            try
            {
                ref[trim(line.substr(0, comma))] = std::stod(trim(line.substr(comma + 1)));
            }
            catch (const std::exception&)
            {
                // a header line such as "name,error": skip it
            }
        }
        return ref;
    }

    struct Summary
    {
        std::vector<double> errors, ious, diffs;
        double seconds = 0;
        int stopped = 0;
    };

    void print_header(bool with_reference)
    {
        std::cout << std::left << std::setw(10) << "image" << std::setw(11) << "size" << std::right
            << std::setw(10) << "error %" << std::setw(8) << "IoU"
            << std::setw(11) << "n-links" << std::setw(11) << "t-links" << std::setw(11) << "max-flow";
        if (with_reference)
            std::cout << std::setw(10) << "paper %" << std::setw(9) << "diff";
        std::cout << "   (times in ms)\n";
    }

    // Segments one image, prints one table row, and saves the overlay if asked.
    // `gt` may be empty (no ground truth): the row then shows n/a for the error.
    void report_case(const std::string& name, const cv::Mat& image, const cv::Mat& seeds, const cv::Mat& gt,
        const Params& params, const Reference& ref, const fs::path& save_dir, Summary& summary,
        BenchmarkReport* report = nullptr)
    {
        Result r = segment(image, seeds, params);

        std::ostringstream size;
        size << image.cols << "x" << image.rows;
        std::cout << std::left << std::setw(10) << name << std::setw(11) << size.str() << std::right;

        if (!r.completed)
        {
            if (report)
                report->add(name, image, seeds, gt, r, {}, nullptr);
            ++summary.stopped;
            std::cout << "  stopped by the time limit\n";
            return;
        }

        summary.seconds += r.seconds.total;
        std::cout << std::fixed;
        if (!gt.empty())
        {
            Error e = evaluate(r.mask, gt);
            summary.errors.push_back(e.misclassified_percent);
            summary.ious.push_back(e.iou);
            std::cout << std::setprecision(2) << std::setw(10) << e.misclassified_percent << std::setprecision(3) << std::setw(8) << e.iou;

            auto it = ref.find(name);
            if (report)
                report->add(name, image, seeds, gt, r, e, it == ref.end() ? nullptr : &it->second);
            std::cout << std::setprecision(1) << std::setw(11) << r.seconds.nlinks * 1e3 << std::setw(11) << r.seconds.tlinks * 1e3
                << std::setw(11) << r.seconds.maxflow * 1e3;
            if (!ref.empty())
            {
                if (it != ref.end())
                {
                    summary.diffs.push_back(e.misclassified_percent - it->second);
                    std::cout << std::setprecision(2) << std::setw(10) << it->second << std::setw(9) << std::showpos
                        << e.misclassified_percent - it->second << std::noshowpos;
                }
            }
            std::cout << "\n";
        }
        else
        {
            std::cout << std::setw(10) << "n/a" << std::setw(8) << "n/a" << std::setprecision(1) << std::setw(11)
                << r.seconds.nlinks * 1e3 << std::setw(11) << r.seconds.tlinks * 1e3 << std::setw(11) << r.seconds.maxflow * 1e3 << "\n";
        }

        if (!save_dir.empty())
        {
            fs::create_directories(save_dir);
            cv::imwrite((save_dir / (name + ".png")).string(), draw_overlay(image, r.mask, seeds));
            cv::imwrite((save_dir / (name + "_mask.png")).string(), r.mask);
        }
    }

    void print_summary(const Summary& s, const fs::path& save_dir)
    {
        if (!s.errors.empty())
        {
            std::vector<double> sorted = s.errors;
            std::sort(sorted.begin(), sorted.end());
            double mean = std::accumulate(s.errors.begin(), s.errors.end(), 0.0) / s.errors.size();
            double mean_iou = std::accumulate(s.ious.begin(), s.ious.end(), 0.0) / s.ious.size();
            std::cout << std::fixed << std::setprecision(2) << "\n" << s.errors.size() << " images:  mean error " << mean
                << "%   median " << sorted[sorted.size() / 2] << "%   mean IoU " << std::setprecision(3) << mean_iou
                << "   total time " << std::setprecision(1) << s.seconds << " s\n";
        }
        if (!s.diffs.empty())
        {
            double mean_diff = std::accumulate(s.diffs.begin(), s.diffs.end(), 0.0) / s.diffs.size();
            std::cout << std::fixed << std::setprecision(2) << "compared with the paper on " << s.diffs.size()
                << " images: mean difference " << std::showpos << mean_diff << std::noshowpos
                << " percentage points (positive = this program has more error)\n";
        }
        if (s.stopped > 0)
            std::cout << s.stopped << " image(s) were stopped by the Edmonds-Karp time limit\n";
        if (!save_dir.empty())
            std::cout << "overlays and masks written to " << save_dir.string() << "\n";
    }

    // ---------------------------------------------------------------- loading

    struct Case
    {
        std::string name;
        cv::Mat image, gt, seeds;
    };

    // Shrinks a case so its longer side is at most max_dim. Thin strokes are
    // shrunk by area so they do not vanish.
    void shrink(Case& c, int max_dim)
    {
        double scale = (double)max_dim / std::max(c.image.cols, c.image.rows);
        if (max_dim <= 0 || scale >= 1.0)
            return;
        cv::Size size((int)std::lround(c.image.cols * scale), (int)std::lround(c.image.rows * scale));
        cv::resize(c.image, c.image, size, 0, 0, cv::INTER_AREA);
        if (!c.gt.empty())
            cv::resize(c.gt, c.gt, size, 0, 0, cv::INTER_NEAREST);

        cv::Mat shrunk = cv::Mat::zeros(size, CV_8UC1);
        for (uchar kind : {SEED_BACKGROUND, SEED_OBJECT})
        {
            cv::Mat part, small;
            cv::compare(c.seeds, kind, part, cv::CMP_EQ);
            cv::resize(part, small, size, 0, 0, cv::INTER_AREA);
            shrunk.setTo(kind, small > 0);
        }
        c.seeds = shrunk;
    }

    // Loads a photo with its seeds and (optionally) its ground truth, checking the sizes agree.
    Case load_case(const std::string& name, const fs::path& photo, const fs::path& seeds_file, const fs::path& gt_file, int max_dim)
    {
        Case c;
        c.name = name;
        c.image = cv::imread(photo.string(), cv::IMREAD_COLOR);
        if (c.image.empty())
            throw std::runtime_error("could not read the photo " + photo.string());
        c.seeds = load_seeds(seeds_file.string());
        if (c.seeds.size() != c.image.size())
            throw std::runtime_error("the strokes in " + seeds_file.string() + " are " + std::to_string(c.seeds.cols) + "x" +
                std::to_string(c.seeds.rows) + " but the photo is " + std::to_string(c.image.cols) + "x" +
                std::to_string(c.image.rows));
        if (!gt_file.empty())
        {
            c.gt = load_ground_truth(gt_file.string());
            if (c.gt.size() != c.image.size())
                throw std::runtime_error("the ground truth " + gt_file.string() + " must be the same size as the photo");
        }
        shrink(c, max_dim);
        return c;
    }

    fs::path find_photo(const fs::path& dir, const std::string& name)
    {
        for (const char* ext : { ".jpg", ".jpeg", ".png", ".bmp", ".JPG" })
            if (fs::exists(dir / (name + ext)))
                return dir / (name + ext);
        return {};
    }

    fs::path default_save_dir(const Options& o, const fs::path& fallback)
    {
        if (!o.save)
            return {};
        return o.out.empty() ? fallback : o.out;
    }

    // ---------------------------------------------------------------- dataset

    int run_dataset(const Options& o)
    {
        fs::path gt_dir = o.root / "ground-truth";
        fs::path seed_dir = o.root / ("scribbles-set-" + std::to_string(o.set));
        if (!fs::is_directory(gt_dir) || !fs::is_directory(seed_dir))
            throw std::runtime_error("dataset not found in " + o.root.string() +
                " (expected ground-truth/ and scribbles-set-" + std::to_string(o.set) + "/)");

        std::vector<std::string> names;
        for (const auto& entry : fs::directory_iterator(gt_dir))
            if (entry.path().extension() == ".png")
                names.push_back(entry.path().stem().string());
        std::sort(names.begin(), names.end());

        std::vector<Case> cases;
        int missing = 0;
        for (const std::string& name : names)
        {
            fs::path photo = find_photo(o.images, name);
            if (photo.empty())
            {
                ++missing;
                continue;
            }
            cases.push_back(load_case(name, photo, seed_dir / (name + "-anno.png"), gt_dir / (name + ".png"), o.max_dim));
        }
        if (missing > 0)
            std::cerr << "note: " << missing << " of " << names.size() << " photos were not found in " << o.images.string()
            << " and were skipped\n";
        if (cases.empty())
            throw std::runtime_error("no photos found in " + o.images.string() + " (run GetImages.py)");

        fs::path ref_path = o.reference_path;
        if (ref_path.empty())
        {
            ref_path = find_existing_dir({"resources", "../resources", "../../resources"}) / "mannan_fig2.csv";
            if (!fs::is_regular_file(ref_path))
                ref_path.clear();
        }
        Reference ref = ref_path.empty() ? Reference() : read_reference(ref_path.string());
        fs::path report_dir = o.out.empty()
            ? fs::path("results") / ("set-" + std::to_string(o.set)) : o.out;
        std::stable_partition(cases.begin(), cases.end(),
            [&](const Case& c) { return ref.find(c.name) != ref.end(); });

        std::cout << "Graph-cut segmentation, scribble set " << o.set << ", lambda=" << o.params.lambda
            << " sigma=" << o.params.sigma << ", "
            << (o.params.algorithm == FlowAlgorithm::Dinic ? "Dinic" : "Edmonds-Karp")
            << (o.params.feature == FeatureMode::Color ? ", colour" : ", grey-scale") << "\n\n";
        print_header(!ref.empty());

        BenchmarkReport report(report_dir, o.set, cases.size(), names.size(), o.params, o.max_dim, !ref.empty());
        Summary summary;
        for (const Case& c : cases)
            report_case(c.name, c.image, c.seeds, c.gt, o.params, ref, {}, summary, &report);
        report.finish();
        print_summary(summary, {});
        std::cout << "Visual report: " << fs::absolute(report_dir / "index.html") << "\n"
            << "Metrics CSV:   " << fs::absolute(report_dir / "metrics.csv") << "\n";
        return summary.stopped == static_cast<int>(cases.size()) ? 1 : 0;
    }

    // ---------------------------------------------------------------- one image of your own

    int run_image(const Options& o)
    {
        if (o.positional.empty() || o.seeds_path.empty())
            throw std::invalid_argument("usage: image <photo> --seeds <strokes.png> [--gt <mask.png>]");

        fs::path photo = o.positional;
        Case c = load_case(photo.stem().string(), photo, o.seeds_path, o.gt_path, o.max_dim);

        Reference ref = o.reference_path.empty() ? Reference() : read_reference(o.reference_path);
        fs::path save_dir = default_save_dir(o, photo.parent_path() / "results");

        print_header(!ref.empty());
        Summary summary;
        report_case(c.name, c.image, c.seeds, c.gt, o.params, ref, save_dir, summary);
        if (!save_dir.empty())
            std::cout << "\noverlay and mask written to " << save_dir.string() << "\n";
        if (o.gt_path.empty())
            std::cout << "(no --gt given, so no error is reported)\n";
        return 0;
    }

    // ---------------------------------------------------------------- a folder of your own images

    int run_folder(const Options& o)
    {
        fs::path dir = o.positional;
        if (!fs::is_directory(dir))
            throw std::invalid_argument("usage: folder <directory>  (not a directory: " + o.positional + ")");

        auto ends_with = [](const std::string& s, const std::string& suffix)
            { return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0; };

        std::vector<fs::path> photos;
        for (const auto& entry : fs::directory_iterator(dir))
        {
            std::string ext = entry.path().extension().string(), stem = entry.path().stem().string();
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".bmp" && ext != ".JPG")
                continue;
            if (ends_with(stem, "_seeds") || ends_with(stem, "_gt") || ends_with(stem, "_mask") || ends_with(stem, "_overlay"))
                continue;
            photos.push_back(entry.path());
        }
        std::sort(photos.begin(), photos.end());

        Reference ref = o.reference_path.empty() ? Reference() : read_reference(o.reference_path);
        fs::path save_dir = default_save_dir(o, dir / "results");

        print_header(!ref.empty());
        Summary summary;
        int skipped = 0;
        for (const fs::path& photo : photos)
        {
            std::string name = photo.stem().string();
            fs::path seeds_file = dir / (name + "_seeds.png"), gt_file = dir / (name + "_gt.png");
            if (!fs::exists(seeds_file))
            {
                ++skipped;
                std::cerr << "skipped " << photo.filename().string() << ": no " << seeds_file.filename().string() << "\n";
                continue;
            }
            Case c = load_case(name, photo, seeds_file, fs::exists(gt_file) ? gt_file : fs::path(), o.max_dim);
            report_case(c.name, c.image, c.seeds, c.gt, o.params, ref, save_dir, summary);
        }
        if (photos.empty() || skipped == (int)photos.size())
            throw std::runtime_error("no images with a matching _seeds.png found in " + dir.string());
        print_summary(summary, save_dir);
        return 0;
    }

    // ------------------------------------------------------------------ sweep

    int run_sweep(Options o)
    {
        if (o.max_dim == 0)
            o.max_dim = 240; // keeps the grid fast; pass --max-dim to change

        fs::path gt_dir = o.root / "ground-truth";
        fs::path seed_dir = o.root / ("scribbles-set-" + std::to_string(o.set));
        std::vector<Case> cases;
        if (fs::is_directory(gt_dir) && fs::is_directory(seed_dir))
        {
            std::vector<std::string> names;
            for (const auto& entry : fs::directory_iterator(gt_dir))
                if (entry.path().extension() == ".png")
                    names.push_back(entry.path().stem().string());
            std::sort(names.begin(), names.end());
            for (const std::string& name : names)
            {
                fs::path photo = find_photo(o.images, name);
                if (!photo.empty())
                    cases.push_back(load_case(name, photo, seed_dir / (name + "-anno.png"), gt_dir / (name + ".png"), o.max_dim));
            }
        }
        if (cases.empty())
            throw std::runtime_error("no benchmark photos found (run GetImages.py)");

        const std::vector<double> lambdas = { 0, 0.1, 0.5, 1, 2, 5, 10, 20 };
        const std::vector<double> sigmas = { 0.1, 1, 5, 10, 30, 100 };

        std::cout << "Mean error (%) over " << cases.size() << " images, scribble set " << o.set
            << ", images shrunk to at most " << o.max_dim << " px\n\n"
            << std::setw(10) << "lambda \\ sigma";
        for (double s : sigmas)
            std::cout << std::setw(9) << s;
        std::cout << "\n";

        for (double lambda : lambdas)
        {
            std::cout << std::setw(10) << lambda << std::setw(4) << "";
            for (double sigma : sigmas)
            {
                Params p = o.params;
                p.lambda = lambda;
                p.sigma = sigma;
                double sum = 0;
                for (const Case& c : cases)
                    sum += evaluate(segment(c.image, c.seeds, p).mask, c.gt).misclassified_percent;
                std::cout << std::fixed << std::setprecision(2) << std::setw(9) << sum / cases.size() << std::flush;
            }
            std::cout << "\n";
        }
        return 0;
    }

    // ---------------------------------------------------------------- scaling

    int run_scaling(const Options& o)
    {
        std::cout << "Dinic vs Edmonds-Karp on the pixel graph of a synthetic image (4:3, 8 neighbours).\n"
            << "Edmonds-Karp is stopped after " << o.ek_limit << " s per image.\n\n"
            << std::right << std::setw(9) << "size" << std::setw(9) << "nodes" << std::setw(10) << "arcs"
            << " |" << std::setw(11) << "build ms" << " |" << std::setw(11) << "Dinic ms" << std::setw(8) << "phases"
            << std::setw(9) << "paths" << std::setw(13) << "arc scans"
            << " |" << std::setw(12) << "EK ms" << std::setw(10) << "paths" << std::setw(14) << "arc scans"
            << " |" << std::setw(9) << "EK/Dinic" << std::setw(8) << "same?" << "\n";

        bool ek_gave_up = false;
        for (int width : {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024})
        {
            if (width > o.max_width)
                break;
            const int height = width * 3 / 4;
            Synthetic s = make_synthetic(width, height, 12.0, 1);

            Params dinic_params = o.params;
            dinic_params.algorithm = FlowAlgorithm::Dinic;
            Result d = segment(s.image, s.seeds, dinic_params);

            std::ostringstream size;
            size << width << "x" << height;
            std::cout << std::fixed << std::setprecision(1) << std::setw(9) << size.str() << std::setw(9) << d.nodes
                << std::setw(10) << d.arcs << " |" << std::setw(11) << (d.seconds.nlinks + d.seconds.tlinks) * 1e3
                << " |" << std::setw(11) << d.seconds.maxflow * 1e3 << std::setw(8) << d.flow.phases
                << std::setw(9) << d.flow.augmentations << std::setw(13) << d.flow.edge_scans << " |" << std::flush;

            if (ek_gave_up)
            {
                std::cout << std::setw(12) << "skipped" << "\n";
                continue;
            }

            Params ek_params = o.params;
            ek_params.algorithm = FlowAlgorithm::EdmondsKarp;
            ek_params.time_limit_seconds = o.ek_limit;
            Result e = segment(s.image, s.seeds, ek_params);

            if (!e.completed)
            {
                ek_gave_up = true;
                std::cout << std::setw(11) << (">" + std::to_string((int)o.ek_limit) + " s") << std::setw(10) << e.flow.augmentations
                    << std::setw(14) << e.flow.edge_scans << " |" << std::setw(9) << "-" << std::setw(8) << "-" << "\n";
                continue;
            }

            bool same = e.flow.flow == d.flow.flow && cv::countNonZero(e.mask != d.mask) == 0;
            std::cout << std::setw(12) << e.seconds.maxflow * 1e3 << std::setw(10) << e.flow.augmentations
                << std::setw(14) << e.flow.edge_scans << " |" << std::setprecision(1) << std::setw(8)
                << e.seconds.maxflow / std::max(d.seconds.maxflow, 1e-9) << "x" << std::setw(8) << (same ? "yes" : "NO") << "\n";
        }
        return 0;
    }

    void usage(const char* program)
    {
        std::cerr << "Usage:\n"
            << "  " << program << " dataset [--set 1|2] [--root DIR] [--images DIR] [options]\n"
            << "  " << program << " image <photo> --seeds <strokes.png> [--gt <mask.png>] [options]\n"
            << "  " << program << " folder <directory> [options]      (name.jpg + name_seeds.png [+ name_gt.png])\n"
            << "  " << program << " sweep [--set 1|2] [options]\n"
            << "  " << program << " scaling [--max-width N] [--ek-limit SECONDS]\n"
            << "Options: --lambda L --sigma S --algo dinic|ek --color --filter K --cleanup R --hist-smooth W --max-dim D\n"
            << "         --save --out DIR --reference paper_errors.csv\n";
    }
}

int main(int argc, char* argv[])
{
    try
    {
        Options o = parse(argc, argv);
        if (o.mode == "scaling") return run_scaling(o);
        if (o.mode == "dataset") return run_dataset(o);
        if (o.mode == "image") return run_image(o);
        if (o.mode == "folder") return run_folder(o);
        if (o.mode == "sweep") return run_sweep(o);
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    usage(argv[0]);
    return 1;
}