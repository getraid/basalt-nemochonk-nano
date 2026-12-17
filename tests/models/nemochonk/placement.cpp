#include "models/nemochonk/placement.hpp"
#include "models/nemochonk/experts.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::nemochonk;
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok) {
    if (!ok) throw std::runtime_error("expert placement mismatch");
}

void run() {
    Placement p;
    constexpr int n = Placement::total;
    constexpr int chosen = n-1;
    constexpr int bytes = kExpertBytes;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaMalloc(&p.table,n*sizeof(uint8_t*)));
    check(cudaMalloc(&p.counts,2*n*sizeof(uint32_t)));
    check(cudaMalloc(&p.changes,Placement::limit*sizeof(Exchange)));
    p.init(1,{});
    uint8_t *gpu, *ram, *alias;
    check(cudaMalloc(&gpu,bytes));
    check(cudaHostAlloc(&ram,bytes,cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&alias,ram,0));
    std::vector<uint8_t> a(bytes), b(bytes), got(bytes);
    std::mt19937 rng(55);
    for (int i = 0; i < bytes; ++i) { a[i] = uint8_t(rng()); b[i] = uint8_t(rng()); }
    std::copy(b.begin(),b.end(),ram);
    check(cudaMemcpy(gpu,a.data(),bytes,cudaMemcpyHostToDevice));
    p.addresses[0] = gpu;
    p.addresses[chosen] = alias;
    std::vector<uint32_t> counts(2*n);
    auto step = [&]() {
        check(cudaMemcpyAsync(p.counts,counts.data(),2*n*sizeof(uint32_t),cudaMemcpyHostToDevice,stream));
        p.observe(128,false,stream);
    };
    auto verify = [&](int id, const auto& on_device, const auto& mapped) {
        const uint8_t* installed = nullptr;
        check(cudaMemcpy(&installed,p.table+id,sizeof(installed),cudaMemcpyDeviceToHost));
        require(installed == gpu && p.addresses[id] == gpu && p.homes[id] == 0);
        check(cudaMemcpy(got.data(),gpu,bytes,cudaMemcpyDeviceToHost));
        require(on_device == got && std::equal(mapped.begin(),mapped.end(),ram));
    };
    counts[chosen] = 45;
    counts[n+chosen] = 5;
    step();
    verify(chosen,b,a);
    require(p.stats.lookups == 5 && p.stats.hits == 0);
    counts[n+chosen] += 3;
    counts[chosen] += 3;
    counts[0] = 100;
    p.frozen = true;
    step();
    verify(chosen,b,a);
    require(p.stats.lookups == 8 && p.stats.hits == 3);
    p.frozen = false;
    step();
    verify(0,a,b);
    int64_t size;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    p.map(size,homes,routed);
    require(size == n && std::accumulate(routed.begin(),routed.end(),0) == 8);
    p.map(size,homes,routed);
    require(std::accumulate(routed.begin(),routed.end(),0) == 0);
    // The exported order uses visit counts, even when swaps were frozen.
    // At a smaller budget the new top expert must displace the initial resident.
    const auto path = std::filesystem::temp_directory_path() /
                      ("nano-experts-" + std::to_string(basalt::platform::process_id()) + ".prof");
    require(!std::filesystem::exists(path));
    p.enable_save(path.string(),0);
    p.frozen = true;
    counts[chosen] = 999;
    step();
    p.save(false);
    require(!std::filesystem::exists(path));
    p.save(true);
    verify(0,a,b);
    Placement reloaded;
    reloaded.counts = p.counts;
    reloaded.init(1,basalt::core::FileRange(path.string()));
    require(reloaded.homes[chosen] == 0 && reloaded.homes[0] != 0);
    require(std::count(reloaded.homes.begin(),reloaded.homes.end(),0) == 1);
    // Exercise a bounded pack section, with unrelated data on both sides.
    std::ifstream input(path,std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(input)),{});
    input.close();
    std::ofstream(path,std::ios::binary) << "prefix" << raw << "tail";
    Placement embedded;
    embedded.counts = p.counts;
    embedded.init(1,basalt::core::FileRange(path.string(),6,raw.size()));
    require(embedded.homes == reloaded.homes);
    require(std::filesystem::remove(path));
    {
        Placement elastic;
        elastic.counts = p.counts;
        elastic.table = p.table;
        elastic.changes = p.changes;
        elastic.init(17,{});
        elastic.pool.pool.set_budget(16ull*bytes);
        elastic.allocate(17ull*bytes);
        require(elastic.slots == 17 && !elastic.lend(17ull*bytes,stream));
        const int last = 16*expert_count;
        check(cudaMemcpy(const_cast<uint8_t*>(elastic.addresses[last]),a.data(),bytes,cudaMemcpyHostToDevice));
        require(elastic.lend(bytes,stream));
        require(elastic.slots == 1 && elastic.homes[last] != 0 && elastic.homes[0] == 0);
        // Simulate adaptive reassignment of a borrowed slot before it comes back.
        std::swap(elastic.addresses[last],elastic.addresses[chosen]);
        elastic.reclaim(stream);
        require(elastic.slots == 17 && elastic.homes[chosen] == 0 && elastic.homes[last] != 0);
        const uint8_t* current = nullptr;
        check(cudaMemcpy(&current,p.table+chosen,sizeof(current),cudaMemcpyDeviceToHost));
        require(current == elastic.addresses[chosen]);
        check(cudaMemcpy(got.data(),current,bytes,cudaMemcpyDeviceToHost));
        require(got == a);
    }
    check(cudaFree(gpu));
    check(cudaFreeHost(ram));
    check(cudaFree(p.table));
    check(cudaFree(p.counts));
    check(cudaFree(p.changes));
    check(cudaStreamDestroy(stream));
}
}  // namespace

int main() try {
    run();
    std::puts("PASS: MXFP4 promotion, freeze, eviction, address table, statistics and map");
    return 0;
} catch (const std::exception& e) {
    std::printf("FAIL: %s\n",e.what());
    return 1;
}
