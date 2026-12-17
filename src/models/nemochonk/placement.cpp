#include "placement.hpp"
#include "experts.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::models::nemochonk {
namespace {
constexpr auto device = uint8_t(core::ExpertHome::Vram);
constexpr auto host = uint8_t(core::ExpertHome::Ram);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("expert placement: ")+cudaGetErrorString(e));
}
}  // namespace

void Placement::init(int requested, const core::FileRange& profile) {
    slots = requested;
    homes.assign(total,host);
    addresses.resize(total);
    heat_.resize(total);
    last_.resize(2*total);
    routed_.resize(2*total);
    since_map_.resize(total);
    int left = slots;
    if (!profile.empty()) {
        std::string err;
        int64_t count;
        if (!core::read_expert_profile(profile,moe_layers,expert_count,prior_,count,err))
            throw std::runtime_error(err);
        log::info("basalt nemochonk", "loaded %zu expert ranks from %s%s",prior_.size(),
                  profile.path.c_str(),profile.whole() ? "" : " (embedded)");
        for (auto [l,e] : prior_) {
            if (!left) break;
            homes[l*expert_count+e] = device;
            order_.push_back(l*expert_count+e);
            --left;
        }
    }
    // Distribute any slots without a prior evenly across the routed layers.
    for (int e = 0; e < expert_count && left; ++e)
        for (int l = 0; l < moe_layers && left; ++l)
            if (auto& h = homes[l*expert_count+e]; h == host) {
                h = device;
                order_.push_back(l*expert_count+e);
                --left;
            }
    check(cudaMemset(counts,0,2*total*sizeof(uint32_t)));
}

Placement::BlockStorage::~BlockStorage() {
    if (gpu) cudaFree(gpu);
    if (ram.data()) core::unpin_ram(ram.data(),pin);
}

std::vector<int> Placement::allocate(uint64_t budget) {
    budget_ = budget;
    initial_ = slots;
    std::vector<int> runs(total,1);
    const int permanent = int(std::min<uint64_t>(slots,(budget-pool.pool.budget())/kExpertBytes));
    // Keep the bulk load contiguous. Only the lowest ranks needed for KV
    // growth split into smaller, independently releasable allocations.
    for (int first = 0; first < slots;) {
        const int n = first < permanent ? permanent : std::min(16,slots-first);
        auto& b = *blocks_.emplace_back(std::make_unique<BlockStorage>());
        b.count = n;
        check(cudaMalloc(reinterpret_cast<void**>(&b.gpu),size_t(n)*kExpertBytes));
        std::sort(order_.begin()+first,order_.begin()+first+n);
        for (int i = n-1; i >= 0; --i) {
            const int id = order_[first+i];
            addresses[id] = b.gpu+size_t(i)*kExpertBytes;
            if (i+1 < n && order_[first+i+1] == id+1) runs[id] += runs[id+1];
        }
        first += n;
    }
    resident_ = blocks_.size();
    return runs;
}

uint64_t Placement::wanted(uint64_t growth) const {
    const uint64_t demand = uint64_t(initial_)*kExpertBytes + std::max(floor_bytes,pool.pool.taken()+growth);
    return demand > budget_ ? demand-budget_ : 0;
}

bool Placement::move_block(BlockStorage& b, bool promote, cudaStream_t stream) {
    const size_t bytes = size_t(b.count)*kExpertBytes;
    if (promote) {
        if (cudaMalloc(reinterpret_cast<void**>(&b.gpu),bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        check(cudaMemcpyAsync(b.gpu,b.ram.data(),bytes,cudaMemcpyHostToDevice,stream));
    } else {
        if (!b.ram.allocate(bytes)) return false;
        b.pin = core::pin_ram(b.ram,{},true,&b.alias);
        if (!b.alias || b.pin.registered_bytes < bytes) {
            core::unpin_ram(b.ram.data(),b.pin);
            b.ram.reset();
            return false;
        }
        check(cudaMemcpyAsync(b.ram.data(),b.gpu,bytes,cudaMemcpyDeviceToHost,stream));
    }
    // Swaps can change the owner of any physical slot. Resolve the current
    // owners by address before freeing the old mapping, including on return.
    const auto* src = promote ? b.alias : b.gpu;
    const auto* dst = promote ? b.gpu : b.alias;
    int moved = 0;
    for (int i = 0; i < total; ++i) {
        const auto offset = uintptr_t(addresses[i])-uintptr_t(src);
        if (offset >= bytes) continue;
        addresses[i] = dst+offset;
        homes[i] = promote ? device : host;
        ++moved;
    }
    check(cudaMemcpyAsync(table,addresses.data(),total*sizeof(uint8_t*),cudaMemcpyHostToDevice,stream));
    check(cudaStreamSynchronize(stream));
    if (moved != b.count) throw std::runtime_error("inconsistent expert addresses during KV resize");
    if (promote) {
        core::unpin_ram(b.ram.data(),b.pin);
        b.ram.reset();
        b.alias = nullptr;
    } else {
        check(cudaFree(b.gpu));
        b.gpu = nullptr;
    }
    slots += promote ? moved : -moved;
    return true;
}

bool Placement::lend(uint64_t growth, cudaStream_t stream) {
    if (growth > pool.pool.free()) return false;
    const uint64_t need = std::max(floor_bytes,pool.pool.taken()+growth);
    if (uint64_t(slots)*kExpertBytes + need <= budget_) return true;
    refresh(stream);
    while (uint64_t(slots)*kExpertBytes + need > budget_) {
        if (!resident_ || !move_block(*blocks_[resident_-1],false,stream)) return false;
        --resident_;
    }
    return true;
}

void Placement::reclaim(cudaStream_t stream) {
    const uint64_t used = std::max(floor_bytes,pool.pool.taken());
    while (resident_ < blocks_.size()) {
        auto& b = *blocks_[resident_];
        if (uint64_t(slots+b.count)*kExpertBytes + used > budget_) break;
        refresh(stream);
        if (!move_block(b,true,stream)) break;
        ++resident_;
    }
}

void Placement::refresh(cudaStream_t stream) {
    if (!dirty_) return;
    check(cudaMemcpyAsync(routed_.data(),counts,2*total*sizeof(uint32_t),cudaMemcpyDeviceToHost,stream));
    check(cudaStreamSynchronize(stream));
    // The console reports decode only. Mapped experts are cache misses,
    // computed in place by the same kernel as device-resident experts.
    for (int i = 0; i < total; ++i) {
        const uint32_t delta = routed_[total+i]-last_[total+i];
        last_[total+i] = routed_[total+i];
        since_map_[i] += delta;
        stats.lookups += delta;
        if (homes[i] == device) stats.hits += delta;
    }
    dirty_ = false;
}

void Placement::observe(int rows, bool end, cudaStream_t stream) {
    pending_ += rows;
    changed_ |= rows > 0;
    dirty_ |= rows > 0;
    if (pending_ < (end ? 16 : 128)) return;
    refresh(stream);
    // A decayed count per (layer, expert). Only move complete blobs between
    // passes, so an already captured graph always reads a coherent table.
    const double retain = std::exp2(-double(pending_)/1024.);
    std::vector<int> cold, hot;
    for (int i = 0; i < total; ++i) {
        const uint32_t delta = routed_[i]-last_[i];
        last_[i] = routed_[i];
        heat_[i] = heat_[i]*retain + delta;
        (homes[i] == device ? hot : cold).push_back(i);
    }
    const int cap = std::min({limit,2*pending_,slots,total-slots});
    pending_ = 0;
    if (frozen || cap == 0) return;
    std::partial_sort(cold.begin(),cold.begin()+cap,cold.end(),[&](int a, int b) {
        return heat_[a] == heat_[b] ? a < b : heat_[a] > heat_[b];
    });
    std::partial_sort(hot.begin(),hot.begin()+cap,hot.end(),[&](int a, int b) {
        return heat_[a] == heat_[b] ? a < b : heat_[a] < heat_[b];
    });
    std::vector<Exchange> pairs;
    pairs.reserve(cap);
    for (int i = 0; i < cap; ++i) {
        const int promote = cold[i], evict = hot[i];
        if (heat_[promote] < 2 || heat_[promote] <= 1.15*heat_[evict]) break;
        pairs.push_back({const_cast<uint8_t*>(addresses[evict]),const_cast<uint8_t*>(addresses[promote])});
        std::swap(addresses[evict],addresses[promote]);
        std::swap(homes[evict],homes[promote]);
    }
    if (pairs.empty()) return;
    check(cudaMemcpyAsync(changes,pairs.data(),pairs.size()*sizeof(Exchange),cudaMemcpyHostToDevice,stream));
    exchange_experts(changes,int(pairs.size()),stream);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(table,addresses.data(),total*sizeof(uint8_t*),cudaMemcpyHostToDevice,stream));
    check(cudaStreamSynchronize(stream));
}

void Placement::enable_save(const std::string& path, double minutes) {
    destination_ = path;
    interval_ = minutes;
    saved_at_ = std::chrono::steady_clock::now();
}

void Placement::save(bool final) noexcept {
    if (destination_.empty() || !changed_) return;
    using Minutes = std::chrono::duration<double,std::ratio<60>>;
    if (!final && (interval_ <= 0 || std::chrono::steady_clock::now()-saved_at_ < Minutes(interval_))) return;
    try {
        // All prompt and decode visits since startup. The profile is usable at
        // different VRAM budgets, independent of which slots started resident.
        refresh(nullptr);
        std::vector<double> visits(routed_.begin(),routed_.begin()+total);
        const auto ranked = core::rank_learned_profile(moe_layers,expert_count,{},visits,prior_);
        std::string err;
        saved_at_ = std::chrono::steady_clock::now();
        if (!core::write_expert_profile(destination_,moe_layers,expert_count,ranked,err))
            throw std::runtime_error(err);
        log::info("basalt nemochonk","expert profile saved to %s",destination_.c_str());
        changed_ = false;
    } catch (const std::exception& e) {
        log::warn("basalt nemochonk","expert profile save failed: %s",e.what());
    }
}

void Placement::map(int64_t& size, std::vector<uint8_t>& cells, std::vector<uint32_t>& hits) {
    size = total;
    core::expert_map_build(homes,since_map_,cells,hits);
    std::fill(since_map_.begin(),since_map_.end(),0);
}
}  // namespace basalt::models::nemochonk
