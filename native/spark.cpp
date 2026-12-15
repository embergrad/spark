#include "spark.h"
#include <cupti.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr auto custom = CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0;
constexpr auto step_kind = CUPTI_EXTERNAL_CORRELATION_KIND_CUSTOM1;
constexpr CUpti_ActivityKind kinds[] = {
    CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION, CUPTI_ACTIVITY_KIND_DRIVER,
    CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL};
struct Kernel {
    uint64_t start, end, node;
    uint32_t corr, device, stream, graph;
    std::string name;
};
std::mutex lock;
std::vector<Kernel> kernels;
std::unordered_map<uint32_t, uint64_t> ids, steps;
std::unordered_map<uint64_t, std::string> names;
std::ofstream out;
std::atomic<bool> failed{false};
size_t dropped = 0;
bool started = false, active = false;
thread_local unsigned depth = 0;
thread_local bool in_step = false;

int check(CUptiResult rc, const char* call) {
    if (rc == CUPTI_SUCCESS) return 0;
    const char* text = nullptr;
    cuptiGetResultString(rc, &text);
    std::fprintf(stderr, "spark: %s: %s (%d)\n", call, text ? text : "unknown", rc);
    failed = true;
    return -1;
}

void CUPTIAPI allocate(uint8_t** buffer, size_t* size, size_t* records) {
    *records = 0;
    *size = 2 << 20;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) {
        failed = true;
        *size = 0;
    }
}

void CUPTIAPI collect(CUcontext context, uint32_t stream, uint8_t* buffer,
                      size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock);
    CUpti_Activity* record = nullptr;
    while (valid) {
        auto rc = cuptiActivityGetNextRecord(buffer, valid, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED || check(rc, "GetNextRecord")) break;
        if (record->kind == CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION) {
            auto* e = reinterpret_cast<CUpti_ActivityExternalCorrelation*>(record);
            if (e->externalKind == step_kind) steps[e->correlationId] = e->externalId;
            if (e->externalKind == custom) ids[e->correlationId] = e->externalId;
        } else if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k = reinterpret_cast<CUpti_ActivityKernel12*>(record);
            kernels.push_back({k->start, k->end, k->graphNodeId, k->correlationId,
                               k->deviceId, k->streamId, k->graphId, k->name ? k->name : ""});
        }
    }
    size_t lost = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &lost), "DroppedRecords");
    dropped += lost;
    std::free(buffer);
}

std::string quote(const std::string& value) {
    std::string s = "\"";
    for (unsigned char c : value) {
        if (c < 32 || c >= 127) {
            char escaped[7];
            std::snprintf(escaped, sizeof escaped, "\\u%04x", unsigned(c));
            s += escaped;
        } else {
            if (c == '"' || c == '\\') s += '\\';
            s += c;
        }
    }
    return s + '"';
}
} // namespace

int32_t spark_start() {
    if (started) return -1;
    started = true;
    const char* path = std::getenv("SPARK_TRACE");
    out.open(path ? path : "spark.jsonl");
    if (!out) return -1;
    if (auto* env = std::getenv("SPARK_NAMES")) {
        std::istringstream input(env);
        std::string item;
        while (std::getline(input, item, ',')) {
            char* end = nullptr;
            auto id = std::strtoull(item.c_str(), &end, 10);
            if (!id || *end != '=' || !end[1]) return -1;
            names[id] = end + 1;
        }
    } else {
        names = {{1, "matmul_into"}, {2, "relu_"}, {3, "graph_replay"}, {5, "backward"}, {6, "mse"}, {7, "sgd"},
                 {8, "conv2d"}, {9, "conv2d_backward"},
                 {10, "max_pool2d"}, {11, "max_pool2d_backward"}};
    }
    if (check(cuptiActivityRegisterCallbacks(allocate, collect), "RegisterCallbacks"))
        return -1;
    for (auto k : kinds)
        if (check(cuptiActivityEnable(k), "ActivityEnable")) return -1;
    active = true;
    return 0;
}

int32_t spark_push(uint64_t id) {
    if (!active) return 0;
    if (!id || check(cuptiActivityPushExternalCorrelationId(custom, id), "Push"))
        return -1;
    ++depth;
    return 0;
}

int32_t spark_pop() {
    uint64_t id;
    if (!active) return 0;
    if (!depth || check(cuptiActivityPopExternalCorrelationId(custom, &id), "Pop"))
        return -1;
    --depth;
    return 0;
}

int32_t spark_step_push(uint64_t step) {
    if (!active || in_step || depth || !step) return -1;
    if (check(cuptiActivityPushExternalCorrelationId(step_kind, step), "StepPush"))
        return -1;
    in_step = true;
    return 0;
}

int32_t spark_step_pop() {
    uint64_t step;
    if (!active || !in_step || depth) return -1;
    if (check(cuptiActivityPopExternalCorrelationId(step_kind, &step), "StepPop"))
        return -1;
    in_step = false;
    return 0;
}

int32_t spark_stop() {
    if (!active || depth || in_step) return -1;
    active = false;
    check(cuptiActivityFlushAll(0), "FlushAll");
    for (auto k : kinds) check(cuptiActivityDisable(k), "ActivityDisable");
    std::lock_guard<std::mutex> guard(lock);
    std::sort(kernels.begin(), kernels.end(), [](const Kernel& a, const Kernel& b) {
        return a.start < b.start;
    });
    size_t correlated = 0, assigned = 0;
    for (const auto& k : kernels) {
        const auto id = ids.count(k.corr) ? ids.at(k.corr) : 0;
        const auto step = steps.count(k.corr) ? steps.at(k.corr) : 0;
        assigned += step != 0;
        correlated += id != 0;
        auto label = names.find(id);
        if (!k.start || k.end <= k.start) failed = true;
        out << "{\"kind\":\"kernel\",\"name\":" << quote(k.name)
            << ",\"start_ns\":" << k.start << ",\"end_ns\":" << k.end
            << ",\"duration_ns\":" << (k.end > k.start ? k.end - k.start : 0)
            << ",\"correlation_id\":" << k.corr << ",\"external_id\":" << id
            << ",\"step_id\":" << step << ",\"operation\":" << (label == names.end() ? "null" : quote(label->second))
            << ",\"device\":" << k.device << ",\"stream\":" << k.stream
            << ",\"graph_id\":" << k.graph << ",\"graph_node_id\":" << k.node << "}\n";
    }
    out << "{\"kind\":\"summary\",\"kernels\":" << kernels.size()
        << ",\"step_kernels\":" << assigned << ",\"correlated\":" << correlated << ",\"dropped\":" << dropped
        << ",\"failed\":" << (failed ? "true" : "false") << "}\n";
    out.close();
    return failed || dropped || !out ? -1 : 0;
}
