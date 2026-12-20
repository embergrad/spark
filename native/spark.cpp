#include "spark.h"
#include <cupti.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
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
struct Copy {
    uint64_t start, end, node, bytes;
    uint32_t corr, runtime, device, stream, graph;
    uint8_t kind, src, dst;
};

const char* direction(uint8_t kind) {
    switch (kind) {
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOD: return "H2D";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOH: return "D2H";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOD: return "D2D";
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOA: return "H2A";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOH: return "A2H";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOA: return "A2A";
        case CUPTI_ACTIVITY_MEMCPY_KIND_ATOD: return "A2D";
        case CUPTI_ACTIVITY_MEMCPY_KIND_DTOA: return "D2A";
        case CUPTI_ACTIVITY_MEMCPY_KIND_HTOH: return "H2H";
        case CUPTI_ACTIVITY_MEMCPY_KIND_PTOP: return "P2P";
        default: return "unknown";
    }
}

std::vector<Copy> copies;
std::ofstream copy_out;
std::mutex lock;
std::vector<Kernel> kernels;
std::unordered_map<uint32_t, uint64_t> ids, steps;
using Names = std::unordered_map<uint64_t, std::string>;
Names names, configured;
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
        } else if (record->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto* c = reinterpret_cast<CUpti_ActivityMemcpy6*>(record);
            copies.push_back({c->start, c->end, c->graphNodeId, c->bytes,
                              c->correlationId, c->runtimeCorrelationId, c->deviceId,
                              c->streamId, c->graphId, c->copyKind, c->srcKind, c->dstKind});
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

bool read_names(Names& names) {
    if (auto* env = std::getenv("SPARK_NAMES")) {
        std::istringstream input(env);
        std::string item;
        while (std::getline(input, item, ',')) {
            char* end = nullptr;
            auto id = std::strtoull(item.c_str(), &end, 10);
            if (!id || *end != '=' || !end[1]) return false;
            names[id] = end + 1;
        }
    } else {
        names = {{1, "matmul_into"}, {2, "relu_"}, {3, "graph_replay"}, {5, "backward"}, {6, "mse"}, {7, "sgd"},
                 {8, "conv2d"}, {9, "conv2d_backward"},
                 {10, "max_pool2d"}, {11, "max_pool2d_backward"},
                 {12, "clip_grad_norm_"}, {13, "clip_grad_value_"},
                 {14, "adam"}, {15, "rmsprop"}, {16, "adagrad"},
                 {17, "lr_scheduler"}};
    }
    return true;
}

bool configure_names() {
    std::lock_guard<std::mutex> guard(lock);
    if (!read_names(configured)) return false;
    for (const auto& entry : configured) {
        if (!names.emplace(entry).second) {
            std::fprintf(stderr, "spark: SPARK_NAMES changed and conflicts with a registered label\n");
            return false;
        }
    }
    return true;
}

// Reject truncated, overlong, surrogate and out-of-range UTF-8 sequences.
bool utf8(const std::string& value) {
    for (size_t i = 0; i < value.size();) {
        unsigned char c = value[i++];
        if (c < 0x80) continue;
        if (c < 0xc2 || c > 0xf4) return false;
        unsigned n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (i + n > value.size()) return false;
        unsigned char d = value[i];
        if ((c == 0xe0 && d < 0xa0) || (c == 0xed && d > 0x9f) ||
            (c == 0xf0 && d < 0x90) || (c == 0xf4 && d > 0x8f)) return false;
        while (n--) if ((value[i++] & 0xc0) != 0x80) return false;
    }
    return true;
}

std::string quote(const std::string& value) {
    std::string s = "\"";
    const bool valid = utf8(value);
    for (unsigned char c : value) {
        if (c < 32 || (!valid && c >= 127)) {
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
    const std::filesystem::path trace(path ? path : "spark.jsonl");
    if (auto* env = std::getenv("SPARK_MEMCPY"); env && std::string(env) == "1") {
        const auto sidecar = trace.parent_path() / "memcpy.jsonl";
        std::error_code error;
        if (trace == sidecar || std::filesystem::equivalent(trace, sidecar, error))
            return -1;
        copy_out.open(sidecar);
        if (!copy_out) return -1;
    }
    out.open(trace);
    if (!out) return -1;
    if (!configure_names()) return -1;
    if (check(cuptiActivityRegisterCallbacks(allocate, collect), "RegisterCallbacks"))
        return -1;
    for (auto k : kinds)
        if (check(cuptiActivityEnable(k), "ActivityEnable")) return -1;
    if (copy_out.is_open() && check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY), "MemcpyEnable"))
        return -1;
    active = true;
    return 0;
}

uint64_t spark_register_name(const char* label, uint64_t length) {
    if (!label || !length || length > 1024) return 0;
    try {
        const std::string value(label, length);
        if (!utf8(value)) return 0;
        // FNV-1a, restricted to positive 31-bit IDs. Reserve explicit names
        // before capture too, when compiled modules are typically loaded.
        uint32_t hash = 2166136261u;
        for (unsigned char c : value) hash = (hash ^ c) * 16777619u;
        constexpr uint32_t base = 1u << 30;
        std::lock_guard<std::mutex> guard(lock);
        Names pending;
        if (!started && !read_names(pending)) return 0;
        const auto& reserved = started ? configured : pending;
        for (uint32_t i = 0; i < base; ++i) {
            uint64_t id = base | ((hash + i) & (base - 1));
            if (reserved.count(id)) continue;
            auto found = names.find(id);
            if (found == names.end()) {
                names.emplace(id, value);
                return id;
            }
            if (found->second == value) return id;
        }
    } catch (...) {
        // Do not let allocation errors cross the C ABI.
    }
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
    if (copy_out.is_open()) check(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY), "MemcpyDisable");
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
    if (copy_out.is_open()) {
        std::sort(copies.begin(), copies.end(), [](const Copy& a, const Copy& b) {
            return a.start < b.start;
        });
        size_t scoped = 0;
        for (const auto& c : copies) {
            auto step = steps.find(c.corr);
            if (step == steps.end() && c.runtime) step = steps.find(c.runtime);
            const auto sid = step == steps.end() ? 0 : step->second;
            scoped += sid != 0;
            if (!c.start || c.end <= c.start) failed = true;
            copy_out << "{\"kind\":\"memcpy\",\"direction\":\"" << direction(c.kind)
                << "\",\"bytes\":" << c.bytes << ",\"src_kind\":" << unsigned(c.src)
                << ",\"dst_kind\":" << unsigned(c.dst)
                << ",\"start_ns\":" << c.start << ",\"end_ns\":" << c.end
                << ",\"duration_ns\":" << (c.end > c.start ? c.end - c.start : 0)
                << ",\"correlation_id\":" << c.corr << ",\"runtime_correlation_id\":" << c.runtime
                << ",\"step_id\":" << sid << ",\"device\":" << c.device
                << ",\"stream\":" << c.stream << ",\"graph_id\":" << c.graph
                << ",\"graph_node_id\":" << c.node << "}\n";
        }
        copy_out << "{\"kind\":\"summary\",\"copies\":" << copies.size()
            << ",\"step_copies\":" << scoped << ",\"dropped\":" << dropped
            << ",\"failed\":" << (failed ? "true" : "false") << "}\n";
        copy_out.close();
        if (!copy_out) failed = true;
    }
    out << "{\"kind\":\"summary\",\"kernels\":" << kernels.size()
        << ",\"step_kernels\":" << assigned << ",\"correlated\":" << correlated << ",\"dropped\":" << dropped
        << ",\"failed\":" << (failed ? "true" : "false") << "}\n";
    out.close();
    return failed || dropped || !out ? -1 : 0;
}
