#pragma once

#include "nano.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include <chrono>

namespace basalt::models::nemochonk {

struct Exchange {
    uint8_t* vram;
    uint8_t* ram;
};
void exchange_experts(const Exchange* pairs, int n, cudaStream_t stream);

struct Placement {
    static constexpr int total = moe_layers*expert_count;
    static constexpr int limit = 512;

    const uint8_t** table = nullptr;
    uint32_t* counts = nullptr;
    Exchange* changes = nullptr;
    int slots = 0;
    bool frozen = false;
    std::vector<uint8_t> homes;
    std::vector<const uint8_t*> addresses;
    model::ModelSession::ExpertCounts stats;

    void init(int requested, const core::FileRange& profile);
    void observe(int rows, bool end, cudaStream_t stream);
    void refresh(cudaStream_t stream);
    void enable_save(const std::string& path, double minutes);
    void save(bool final) noexcept;
    void map(int64_t& size, std::vector<uint8_t>& cells, std::vector<uint32_t>& hits);

private:
    int pending_ = 0;
    bool dirty_ = false;
    std::vector<double> heat_;
    std::vector<uint32_t> routed_, last_, since_map_;
    std::string destination_;
    std::vector<std::pair<int32_t,int32_t>> prior_;
    std::chrono::steady_clock::time_point saved_at_;
    double interval_ = 0;
    bool changed_ = false;
};
}  // namespace basalt::models::nemochonk
