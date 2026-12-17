// NoPE MQA. Before the sparse boundary the indexer only writes its key.
#include "attention.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::nemochonk {
namespace {

namespace bk = basalt::kernels::fp8_tma;
using BF = __nv_bfloat16;
constexpr int heads = 16, dim = 256, index_heads = 4, index_dim = 128;
constexpr int row = 2 * dim + index_dim;
constexpr int top = 2048, tile = 64, parts = top / tile;
constexpr int query_tile = 16;

struct Piece {
    float peak, denominator;
    float numerator[dim];
};
constexpr size_t pieces_bytes = heads * parts * sizeof(Piece);
static_assert(pieces_bytes % 256 == 0);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk attention: ") + cudaGetErrorString(e));
}

__device__ __forceinline__ void store_stage(int i, int pos, const float* k, const float* v, const float* ik, BF* cache) {
    BF* r = cache + pos * row;
    r[i] = __float2bfloat16_rn(k[i]);
    r[dim + i] = __float2bfloat16_rn(v[i]);
    if (i < index_dim) r[2 * dim + i] = __float2bfloat16_rn(ik[i]);
}

__global__ void store_kernel(const int* pos, const float* k, const float* v, const float* ik, BF* cache) {
    const int r = blockIdx.x;
    store_stage(threadIdx.x, pos[r], k+r*dim, v+r*dim, ik+r*index_dim, cache);
}

// One scale per 128 contiguous channels. The sparse index key follows
// the four groups of the sparse MQA row so both travel in one checkpoint.
struct Fp8Row {
    __nv_fp8x4_e4m3 k[dim / 4];
    __nv_fp8_e4m3 v[dim];
    float scales[4];
    __nv_fp8x4_e4m3 ik[index_dim / 4];
    float index_scale;
};
static_assert(sizeof(Fp8Row) == fp8_row_bytes && alignof(Fp8Row) == 4);
static_assert(offsetof(Fp8Row,scales) == 512 && offsetof(Fp8Row,ik) == 528);

// Each lane quantizes four values. Round max(abs(x))/448 up to a power of
// two, with zero scale and reciprocal for an all-zero group.
__device__ __forceinline__ __nv_fp8x4_e4m3 quantize4(const float* x, float& scale) {
    const float4 v = {x[0],x[1],x[2],x[3]};
    const float a = fmaxf(fabsf(v.x),fabsf(v.y)), b = fmaxf(fabsf(v.z),fabsf(v.w));
    const float m = bk::warp_max(fmaxf(a,b));
    scale = __uint_as_float((__float_as_uint(__fdiv_rn(m,448.f)) + 0x007fffffu) & 0x7f800000u);
    const float inv = scale == 0.f ? 0.f : __frcp_rn(scale);
    return __nv_fp8x4_e4m3(make_float4(v.x*inv,v.y*inv,v.z*inv,v.w*inv));
}

__device__ __forceinline__ void store_fp8_stage(int lane, int group, const float* k, const float* v,
                                                const float* ik, Fp8Row& dst) {
    const float* input = group < 2 ? k : group < 4 ? v : ik;
    const int first = (group & 1)*128 + 4*lane;
    float scale;
    const auto packed = quantize4(input + first,scale);
    if (group < 2) dst.k[first / 4] = packed;
    else if (group < 4) bk::store_vec(dst.v + first,packed.__x);
    else dst.ik[lane] = packed;
    if (lane == 0) {
        if (group < 4) dst.scales[group] = scale;
        else dst.index_scale = scale;
    }
}

__global__ void store_fp8_kernel(const int* pos, const float* k, const float* v, const float* ik, Fp8Row* cache) {
    const int r = blockIdx.x;
    store_fp8_stage(threadIdx.x % 32,threadIdx.x / 32,k+r*dim,v+r*dim,ik+r*index_dim,cache[pos[r]]);
}

// Quantize each index query once, then fold the scale into its head weight.
// The main attention query remains in FP32.
__device__ __forceinline__ void index_query_stage(int lane, int head, const float* iq, const float* iw,
                                                 float* query, float* weights) {
    const int i = head*index_dim + 4*lane;
    float scale;
    const auto packed = quantize4(iq + i,scale);
    bk::store_vec(query + i,static_cast<float4>(packed));
    if (lane == 0) weights[head] = iw[head]*scale;
}

__global__ void index_query_kernel(const float* iq, const float* iw, float* query, float* weights) {
    index_query_stage(threadIdx.x,blockIdx.x,iq,iw,query,weights);
}

__device__ __forceinline__ float4 index_key(const BF* cache, int j, int lane) {
    const auto* key = reinterpret_cast<const __nv_bfloat162*>(cache + j*row + 2*dim);
    const float2 a = __bfloat1622float2(key[2*lane]), b = __bfloat1622float2(key[2*lane+1]);
    return make_float4(a.x,a.y,b.x,b.y);
}

__device__ __forceinline__ float4 index_key(const Fp8Row* cache, int j, int lane) {
    const auto v = static_cast<float4>(cache[j].ik[lane]);
    const float s = cache[j].index_scale;
    return make_float4(v.x*s,v.y*s,v.z*s,v.w*s);
}

// Ordered IEEE bits, with signed zero sharing a rank. The caller only visits
// the causal prefix, so masked positions cannot win even in an all-tie row.
__device__ __forceinline__ uint32_t score_key(float f) {
    const uint32_t bits = f == 0.f ? 0u : __float_as_uint(f);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

constexpr int select_threads = 512;
constexpr int per_thread = top / select_threads;
constexpr int warps = select_threads / 32;
using Scan = cub::BlockScan<int,select_threads>;
using Sort = cub::BlockRadixSort<uint32_t,select_threads,per_thread,int>;

struct Selection {
    union {
        struct {
            int hist[2048];
            typename Scan::TempStorage scan;
            int gt[warps], eq[warps];
        } radix;
        typename Sort::TempStorage sort;
    };
    uint32_t prefix;
    int need;
    int ids[top];
};

// Find the Kth score by refining just its bin. A warp aggregates repeated
// digits before touching the histogram (in particular the indexer's zeros).
__device__ __forceinline__ void choose(int tid, const uint32_t* keys, int n, int* out, Selection& s) {
    if (n <= top) return;
    auto& a = s.radix;
    if (tid == 0) { s.prefix = 0; s.need = top; }
    const int lane = tid % 32, warp = tid / 32;
    uint32_t mask = 0;
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int bins = pass == 2 ? 1024 : 2048;
        for (int i = tid; i < bins; i += select_threads) a.hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s.prefix;
        const int need = s.need;
        for (int j = tid; j < n; j += select_threads) {
            const uint32_t key = keys[j];
            if ((key & mask) == prefix) {
                const int digit = (key >> shift) & (bins-1);
                const unsigned group = __match_any_sync(__activemask(),digit);
                if (lane == __ffs(group)-1) atomicAdd(a.hist+digit,__popc(group));
            }
        }
        __syncthreads();
        int counts[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bin = bins-1-(4*tid+i);
            counts[i] = bin >= 0 ? a.hist[bin] : 0;
        }
        int above[4];
        Scan(a.scan).ExclusiveSum(counts,above);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (above[i] < need && above[i]+counts[i] >= need) {
                const uint32_t bin = bins-1-(4*tid+i);
                s.prefix = prefix | (bin << shift);
                s.need = need-above[i];
            }
        }
        mask = ~0u << shift;
        __syncthreads();
    }
    // Compact in increasing position order. Each warp has a contiguous range
    // and independent offsets for strict winners and the first boundary ties.
    const uint32_t cut = s.prefix;
    const int span = ((n+select_threads-1)/select_threads)*32;
    const int begin = warp*span, end = min(begin+span,n);
    int gt = 0, eq = 0;
    for (int j = begin; j < end; j += 32) {
        const uint32_t key = j+lane < end ? keys[j+lane] : 0;
        gt += __popc(__ballot_sync(0xffffffffu,key > cut));
        eq += __popc(__ballot_sync(0xffffffffu,j+lane < end && key == cut));
    }
    if (lane == 0) { a.gt[warp] = gt; a.eq[warp] = eq; }
    __syncthreads();
    gt = 0;
    eq = top-s.need;
#pragma unroll
    for (int w = 0; w < warps; ++w) {
        if (w < warp) { gt += a.gt[w]; eq += a.eq[w]; }
    }
    const unsigned lower = (1u << lane)-1;
    for (int j = begin; j < end; j += 32) {
        const uint32_t key = j+lane < end ? keys[j+lane] : 0;
        const auto g = __ballot_sync(0xffffffffu,key > cut);
        const auto e = __ballot_sync(0xffffffffu,j+lane < end && key == cut);
        if (key > cut) s.ids[gt+__popc(g & lower)] = j+lane;
        const int p = eq+__popc(e & lower);
        if (j+lane < end && key == cut && p < top) s.ids[p] = j+lane;
        gt += __popc(g);
        eq += __popc(e);
    }
    __syncthreads();
    // Only the winners are sorted. Preserve the old score and tie order so
    // that the 64-key softmax reductions have exactly the same operands.
    uint32_t k[per_thread];
    int ids[per_thread];
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
        ids[i] = s.ids[tid*per_thread+i];
        k[i] = keys[ids[i]];
    }
    Sort(s.sort).SortDescendingBlockedToStriped(k,ids);
#pragma unroll
    for (int i = 0; i < per_thread; ++i) out[tid+i*select_threads] = ids[i];
}

__global__ void select_kernel(const int* pos, const uint32_t* keys, int stride, int* out) {
    __shared__ Selection s;
    const int r = blockIdx.x;
    choose(threadIdx.x,keys+r*stride,pos[r]+1,out+r*top,s);
}

// Each lane owns four key channels. The same index key is shared by all
// four index queries. The signed head weights apply after the positive part.
template<class T>
__device__ __forceinline__ void index_stage(int j, int lane, int pos, int bucket, const float* iq, const float* iw,
                                           const T* cache, uint32_t* scores) {
    if (j >= bucket || j > pos || pos < top) return;
    float score = 0.f;
    const float4 key = index_key(cache,j,lane);
#pragma unroll
    for (int h = 0; h < index_heads; ++h) {
        const auto* q = reinterpret_cast<const float4*>(iq + h * index_dim);
        const float4 v = q[lane];
        const float dot = bk::warp_reduce_sum((v.x * key.x + v.y * key.y) + (v.z * key.z + v.w * key.w));
        score = fmaf(iw[h] * rsqrtf(float(index_dim * index_heads)), fmaxf(dot, 0.f), score);
    }
    if (lane == 0) scores[j] = score_key(score);
}

template<class T>
__global__ void index_kernel(const int* pos, int bucket, const float* iq, const float* iw,
                             const T* cache, uint32_t* scores) {
    const int r = blockIdx.y;
    index_stage(blockIdx.x * 8 + threadIdx.x / 32, threadIdx.x % 32, pos[r], bucket,
                iq+r*index_heads*index_dim,iw+r*index_heads,cache,scores+r*bucket);
}

struct Tile {
    int rows[tile];
    float weight[tile];
};

__device__ __forceinline__ float dot_key(const BF* cache, int j, int lane, const float (&q)[8]) {
    const BF* key = cache + j*row;
    float dot = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) dot = fmaf(q[d],__bfloat162float(key[lane + 32*d]),dot);
    return dot;
}

__device__ __forceinline__ float dot_key(const Fp8Row* cache, int j, int lane, const float (&q)[8]) {
    float dot = 0.f;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const float4 k = static_cast<float4>(cache[j].k[g*32 + lane]);
        const float d = (q[4*g]*k.x + q[4*g+1]*k.y) + (q[4*g+2]*k.z + q[4*g+3]*k.w);
        dot = fmaf(d,cache[j].scales[g],dot);
    }
    return dot;
}

__device__ __forceinline__ float get_value(const BF* cache, int j, int i) {
    return __bfloat162float(cache[j*row + dim + i]);
}

__device__ __forceinline__ float get_value(const Fp8Row* cache, int j, int i) {
    return static_cast<float>(cache[j].v[i]) * cache[j].scales[2 + i/128];
}

// Each warp forms a query-key dot at a time. Then all channels apply the
// local, max-shifted exponentials to the same set of values.
template<class T>
__device__ __forceinline__ void tile_stage(int head, int part, int tid, int pos, const float* q, const int* ids,
                                          const T* cache, Tile& t, Piece* pieces) {
    const int first = part * tile;
    const int n = min(tile, pos + 1 - first);
    if (n <= 0) return;
    const int lane = tid % 32;
    auto& p = pieces[head * parts + part];
    const float* query = q + head * dim;
    float qv[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        if constexpr (std::is_same_v<T,Fp8Row>) qv[d] = query[4*lane + (d/4)*128 + d%4];
        else qv[d] = query[lane + 32*d];
    }
    for (int i = tid / 32; i < n; i += 8) {
        const int j = pos < top ? first + i : ids[first + i];
        const float dot = bk::warp_reduce_sum(dot_key(cache,j,lane,qv));
        if (lane == 0) {
            t.rows[i] = j;
            t.weight[i] = dot * (1.f / 16.f);
        }
    }
    __syncthreads();
    if (tid < 32) {
        const float a = tid < n ? t.weight[tid] : -CUDART_INF_F;
        const float b = tid + 32 < n ? t.weight[tid + 32] : -CUDART_INF_F;
        const float peak = bk::warp_max(fmaxf(a, b));
        const float u = expf(a - peak), v = expf(b - peak);
        const float denom = bk::warp_reduce_sum(u + v);
        t.weight[tid] = u;
        t.weight[tid + 32] = v;
        if (tid == 0) {
            p.peak = peak;
            p.denominator = denom;
        }
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll 8
    for (int i = 0; i < n; ++i)
        sum = fmaf(t.weight[i],get_value(cache,t.rows[i],tid),sum);
    p.numerator[tid] = sum;
}

template<class T>
__global__ void tile_kernel(const int* pos, const float* q, const int* ids, const T* cache, Piece* pieces) {
    __shared__ Tile t;
    const int r = blockIdx.z;
    tile_stage(blockIdx.y, blockIdx.x, threadIdx.x, pos[r], q+r*heads*dim, ids ? ids+r*top : nullptr, cache, t, pieces+r*heads*parts);
}

__device__ __forceinline__ void merge_stage(int head, int tid, int pos, const Piece* pieces, float* coeff, float* out) {
    const int n = min(pos / tile + 1, parts);
    const auto* p = pieces + head * parts;
    if (tid < 32) {
        const float m = tid < n ? p[tid].peak : -CUDART_INF_F;
        const float scale = expf(m - bk::warp_max(m));
        const float denom = bk::warp_sum(tid < n ? scale * p[tid].denominator : 0.f);
        coeff[tid] = scale / denom;
    }
    __syncthreads();
    float v = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) v = fmaf(coeff[i], p[i].numerator[tid], v);
    out[head * dim + tid] = v;
}

__global__ void merge_kernel(const int* pos, const Piece* pieces, float* out) {
    __shared__ float coeff[parts];
    const int r = blockIdx.y;
    merge_stage(blockIdx.x, threadIdx.x, pos[r], pieces+r*heads*parts, coeff, out+r*heads*dim);
}

// Limit simultaneous index rows to 8 MiB of scores even at one million positions.
constexpr int max_scores = 2 << 20;
}  // namespace

void select_positions(const int* pos, const uint32_t* keys, int stride, int* out, int rows, cudaStream_t stream) {
    select_kernel<<<rows,select_threads,0,stream>>>(pos,keys,stride,out);
}

size_t attention_scratch_bytes(int capacity) {
    return query_tile*pieces_bytes + (capacity > top ?
           size_t(std::min(max_scores,query_tile*capacity)+query_tile*top)*sizeof(uint32_t) : 0);
}

void attention_store(const int* pos, const float* k, const float* v, const float* ik, uint16_t* cache,
                     int n, cudaStream_t stream) {
    store_kernel<<<n, dim, 0, stream>>>(pos, k, v, ik, reinterpret_cast<BF*>(cache));
    check(cudaGetLastError());
}

namespace {
template<class T>
void attend(const int* pos, int bucket, const float* q, const float* iq, const float* iw, const T* kv,
            void* scratch, float* out, cudaStream_t stream, int n) {
    auto* pieces = static_cast<Piece*>(scratch);
    if (bucket <= top) {
        const int chunks = (bucket+tile-1)/tile;
        for (int r = 0; r < n; r += query_tile) {
            const int count = std::min(n-r,query_tile);
            tile_kernel<<<dim3(chunks,heads,count),dim,0,stream>>>(pos+r,q+r*heads*dim,nullptr,kv,pieces);
            merge_kernel<<<dim3(heads,count),dim,0,stream>>>(pos+r,pieces,out+r*heads*dim);
        }
        check(cudaGetLastError());
        return;
    }
    const int step = std::min(query_tile,max_scores/bucket);
    auto* scores = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch)+query_tile*pieces_bytes);
    auto* selected = reinterpret_cast<int*>(scores+step*bucket);
    for (int r = 0; r < n; r += step) {
        const int count = std::min(n-r,step);
        const float* query = iq + r*index_dim*index_heads;
        const float* weights = iw + r*index_heads;
        if constexpr (std::is_same_v<T,Fp8Row>) {
            // Indexing is complete before the softmax writes its pieces.
            static_assert((index_dim+1)*index_heads*sizeof(float) <= pieces_bytes);
            auto* rounded = static_cast<float*>(scratch);
            auto* scaled = rounded + count*index_dim*index_heads;
            index_query_kernel<<<count*index_heads,32,0,stream>>>(query,weights,rounded,scaled);
            query = rounded;
            weights = scaled;
        }
        index_kernel<<<dim3((bucket+7)/8,count),256,0,stream>>>(pos+r,bucket,query,weights,kv,scores);
        select_positions(pos+r,scores,bucket,selected,count,stream);
        tile_kernel<<<dim3(parts,heads,count),dim,0,stream>>>(pos+r,q+r*heads*dim,selected,kv,pieces);
        merge_kernel<<<dim3(heads,count),dim,0,stream>>>(pos+r,pieces,out+r*heads*dim);
    }
    check(cudaGetLastError());
}
}  // namespace

void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n, bool fp8) {
    if (n < 1 || bucket < 1 || bucket > capacity || (bucket > top && (!iq || !iw)))
        throw std::invalid_argument("nemochonk attention: invalid bucket or missing indexer");
    // Each query is bounded by its own absolute position even though the
    // whole block of keys is already present before attention starts.
    if (fp8) {
        auto* kv = reinterpret_cast<Fp8Row*>(cache);
        store_fp8_kernel<<<n,160,0,stream>>>(pos,k,v,ik,kv);
        check(cudaGetLastError());
        attend(pos,bucket,q,iq,iw,kv,scratch,out,stream,n);
    } else {
        attention_store(pos,k,v,ik,cache,n,stream);
        attend(pos,bucket,q,iq,iw,reinterpret_cast<const BF*>(cache),scratch,out,stream,n);
    }
}

}  // namespace basalt::models::nemochonk
