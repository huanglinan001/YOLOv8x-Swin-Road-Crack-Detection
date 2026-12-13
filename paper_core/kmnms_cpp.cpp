#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define KM_API __declspec(dllexport)
#else
#define KM_API __attribute__((visibility("default")))
#endif

namespace {
using Ids = std::vector<int>;
using Point = std::array<float, 2>;
struct Result {
    std::array<float, 4> box;
    float score;
    std::int64_t category;
};

float distance2(const Point& a, const Point& b) {
    const float dx = a[0] - b[0], dy = a[1] - b[1];
    return dx * dx + dy * dy;
}

Ids kmeans(const float* boxes, const float* scores, const Ids& ids,
           int requested_k, int max_iter) {
    const int n = static_cast<int>(ids.size());
    const int k = std::min(requested_k, n);
    std::vector<Point> points(n);
    int first = 0;
    for (int i = 0; i < n; ++i) {
        const float* b = boxes + 4 * ids[i];
        points[i] = {(b[0] + b[2]) * 0.5f, (b[1] + b[3]) * 0.5f};
        if (scores[ids[i]] > scores[ids[first]]) first = i;
    }
    // 首个中心取最高分框的中心，其余中心按最远点法选取。
    Ids chosen{first};
    std::vector<bool> used(n, false);
    used[first] = true;
    while (static_cast<int>(chosen.size()) < k) {
        int farthest = -1;
        float largest = -1.0f;
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            float nearest = std::numeric_limits<float>::infinity();
            for (int c : chosen)
                nearest = std::min(nearest, distance2(points[i], points[c]));
            if (farthest < 0 || nearest > largest) {
                farthest = i;
                largest = nearest;
            }
        }
        chosen.push_back(farthest);
        used[farthest] = true;
    }
    std::vector<Point> means;
    for (int c : chosen) means.push_back(points[c]);
    Ids labels(n, -1);
    for (int iteration = 0; iteration < max_iter; ++iteration) {
        Ids next(n);
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            int best = 0;
            float nearest = distance2(points[i], means[0]);
            for (int c = 1; c < k; ++c) {
                const float d = distance2(points[i], means[c]);
                if (d < nearest) { nearest = d; best = c; }
            }
            next[i] = best;
            changed = changed || best != labels[i];
        }
        if (!changed) break;
        labels.swap(next);
        std::vector<Point> sums(k, Point{0.0f, 0.0f});
        Ids counts(k, 0);
        for (int i = 0; i < n; ++i) {
            const int c = labels[i];
            sums[c][0] += points[i][0]; sums[c][1] += points[i][1];
            ++counts[c];
        }
        for (int c = 0; c < k; ++c)
            if (counts[c])
                means[c] = {sums[c][0] / counts[c], sums[c][1] / counts[c]};
    }
    return labels;
}

float overlap(const float* a, const float* b) {
    const float w = std::max(0.0f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.0f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float intersection = w * h;
    const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    return intersection / std::max(1e-12f, area_a + area_b - intersection);
}
}  // 匿名命名空间

extern "C" KM_API int kmnms_run(
    const float* boxes, const float* scores, const std::int64_t* classes,
    int n, int num_clusters, float iou_threshold, int max_iter,
    float* out_boxes, float* out_scores, std::int64_t* out_classes,
    int* out_count, char* error, int error_capacity) noexcept {
    try {
        if (!out_count) throw std::invalid_argument("out_count is null");
        *out_count = 0;
        if (n < 0 || num_clusters < 1 || max_iter < 1 ||
            !(iou_threshold >= 0.0f && iou_threshold <= 1.0f))
            throw std::invalid_argument("invalid count, K, iteration limit or threshold");
        if (!n) return 0;
        if (!boxes || !scores || !classes || !out_boxes || !out_scores || !out_classes)
            throw std::invalid_argument("a data pointer is null");
        std::map<std::int64_t, Ids> categories;
        for (int i = 0; i < n; ++i) {
            const float* b = boxes + 4 * i;
            for (int j = 0; j < 4; ++j)
                if (!std::isfinite(b[j])) throw std::invalid_argument("nonfinite box");
            if (!std::isfinite(scores[i]) || scores[i] < 0 || b[2] < b[0] || b[3] < b[1])
                throw std::invalid_argument("invalid score or box coordinates");
            categories[classes[i]].push_back(i);
        }
        std::vector<Result> results;
        results.reserve(n);
        for (const auto& category : categories) {
            const Ids& ids = category.second;
            const Ids labels = kmeans(boxes, scores, ids, num_clusters, max_iter);
            std::map<int, Ids> clusters;
            for (std::size_t j = 0; j < ids.size(); ++j)
                clusters[labels[j]].push_back(ids[j]);
            // 每个簇独立处理，只融合与当前最高分框满足 IoU 阈值的候选框。
            for (const auto& cluster : clusters) {
                Ids active = cluster.second;
                while (!active.empty()) {
                    int seed = active.front();
                    for (int id : active) if (scores[id] > scores[seed]) seed = id;
                    Ids group, remaining;
                    for (int id : active) {
                        if (id == seed || overlap(boxes + 4 * seed, boxes + 4 * id) >= iou_threshold)
                            group.push_back(id);
                        else remaining.push_back(id);
                    }
                    float total = 0.0f;
                    for (int id : group) total += scores[id];
                    const bool uniform = total <= 0.0f;
                    if (uniform) total = static_cast<float>(group.size());
                    Result result{{0, 0, 0, 0}, scores[seed], category.first};
                    for (int id : group) {
                        const float weight = uniform ? 1.0f : scores[id];
                        for (int j = 0; j < 4; ++j)
                            result.box[j] += boxes[4 * id + j] * weight;
                    }
                    for (float& value : result.box) value /= total;
                    results.push_back(result);
                    active.swap(remaining);
                }
            }
        }
        std::stable_sort(results.begin(), results.end(),
                         [](const Result& a, const Result& b) { return a.score > b.score; });
        for (std::size_t i = 0; i < results.size(); ++i) {
            for (int j = 0; j < 4; ++j) out_boxes[4 * i + j] = results[i].box[j];
            out_scores[i] = results[i].score;
            out_classes[i] = results[i].category;
        }
        *out_count = static_cast<int>(results.size());
        return 0;
    } catch (const std::exception& e) {
        if (error && error_capacity > 0) std::snprintf(error, error_capacity, "%s", e.what());
        return -1;
    } catch (...) {
        if (error && error_capacity > 0) std::snprintf(error, error_capacity, "unknown C++ error");
        return -2;
    }
}
