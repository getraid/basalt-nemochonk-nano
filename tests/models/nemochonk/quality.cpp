// Feed multiple independent token streams through the production single-row
// decoder. Emit every FP32 logit to a flat file in prompt and position order.
#include "models/nemochonk/nano.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace basalt::models::nemochonk {
std::unique_ptr<model::ModelAdapter> make_adapter();
}

int main(int argc, char** argv) try {
    using namespace basalt;
    using namespace basalt::models::nemochonk;
    if (argc != 6) throw std::invalid_argument("usage: PACK TOKEN_ROWS OUTPUT_F32 bf16|fp8 PROFILE_OR_DASH");
    const std::string kv = argv[4];
    if (kv != "bf16" && kv != "fp8") throw std::invalid_argument("unknown cache type");
    if (std::filesystem::exists(argv[3])) throw std::invalid_argument("output already exists");
    std::ifstream input(argv[2]);
    std::vector<std::vector<int32_t>> prompts;
    std::string line, err;
    int64_t length = 0;
    while (std::getline(input,line)) {
        auto& row = prompts.emplace_back();
        std::istringstream parser(line);
        int32_t token;
        while (parser >> token) {
            if (token < 0 || token >= vocab) throw std::invalid_argument("token out of range");
            row.push_back(token);
        }
        if (!parser.eof() || row.empty()) throw std::invalid_argument("invalid row");
        length = std::max(length,static_cast<int64_t>(row.size()));
    }
    if (!length || length > max_context) throw std::invalid_argument("invalid prompt length");
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("CUDA device unavailable");
    core::ModelFile file;
    if (!file.open(argv[1],err,true) || !file.load_meta(err) || !file.register_gguf_view(err))
        throw std::runtime_error(err);
    auto adapter = make_adapter();
    const GgufFile view(argv[1]);
    err = adapter->validate(view);
    if (!err.empty()) throw std::runtime_error(err);
    model::LoadRequest load;
    load.paths = {argv[1]};
    load.max_context = std::max<int64_t>(128,length);
    load.kv = kv;
    if (std::string(argv[5]) != "-") load.expert_profile = argv[5];
    model::Started engine;
    auto result = adapter->start(load,engine);
    if (!result.ok()) throw std::runtime_error(result.message);
    auto& session = *engine.sessions.at(0);
    if (auto r = session.prepare(); !r.ok()) throw std::runtime_error(r.message);
    std::ofstream out(argv[3],std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<float> logits(vocab);
    for (const auto& prompt : prompts) {
        for (size_t t = 0; t < prompt.size(); ++t) {
            model::DecodeRequest r;
            r.pos = t;
            r.tokens = &prompt[t];
            r.n_tokens = 1;
            r.logits = logits.data();
            if (auto s = session.decode_window(r); !s.ok()) throw std::runtime_error(s.message);
            out.write(reinterpret_cast<const char*>(logits.data()),vocab*sizeof(float));
        }
        session.between_requests();
        std::cout << "Scored " << prompt.size() << " rows\n" << std::flush;
    }
    out.close();
    return 0;
} catch (const std::exception& e) {
    std::cout << "quality failed: " << e.what() << '\n';
    return 1;
}
