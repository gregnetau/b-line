#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "xenithium/arch/inkling2/config.hpp"
#include "xenithium/core/batch_engine.hpp"
#include "xenithium/server/server.hpp"

#include <sycl/sycl.hpp>

namespace xenithium::engram_graft {
class GraftLayer;
}

namespace xenithium::arch::inkling2 {

struct ModelOptions {
  std::string model_dir;
  std::string drafter_file;       // optional path to mtp/dflare.safetensors (auto-resolved if empty & drafter != 0)
  std::string qsa_model;          // optional path to inkling2_kvqsa_global.safetensors (--qsa-model)
  int qsa_topk = 512;             // selected 4-token blocks per global visit (64..2048)
  std::string selfspec_lora;      // optional path to 1-Loop Self-Speculative LoRA dir/file (--selfspec-lora)
  int context = 32768;
  int slots = 1;
  int prefill_chunk = 512;
  int kv_mode = 0;                // 0 = int8, 1 = int4 (WHT64)
  int drafter = -1;               // -1 auto, 0 off, 1 on
  int drafter_depth = 7;          // 1..7 (DFlare block_size - 1)
  bool drafter_int4 = false;      // --drafter-int4 1
  bool copy_lookup = false;       // --copy-lookup 1
  bool graphs = true;             // --graphs 1
  int card = 0;
  double reserve_gib = 0.5;
};

class Model final : public core::StepModel {
 public:
  explicit Model(const ModelOptions &opt);
  ~Model() override;

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  const Config &config() const;
  std::vector<server::Device> devices() const;
  std::string drafter_name() const;
  int64_t vocab() const override;
  sycl::queue &queue();
  void set_engram_graft(engram_graft::GraftLayer *graft);

  // StepModel overrides
  int slots() const override;
  int64_t capacity() const override;
  int max_rows() const override;
  int prefill_chunk() const override;
  int lookup_seg_rows_max() const override;
  bool verifies_trees(std::span<const int> slots, std::span<const int> rows) const override;
  int draft_depth(int sequences) const override;
  std::vector<int32_t> first_drafts(int slot, int32_t first, int depth, int sequences) override;
  void verify(const std::vector<SpecSeg> &segments) override;
  std::vector<std::vector<int32_t>> accept(const std::vector<SpecAccept> &accepted) override;

  void begin(int slot) override;
  void prefill(int slot, const int32_t *tokens, int n, int32_t next) override;
  bool prompt_logprobs() const override { return true; }
  void prefill_rows(int slot, const int32_t *tokens, int n, int32_t next, const RowsFn &on_rows) override;
  int32_t prefill_pick() override;
  void prefill_logits(std::vector<float> &row) override;
  void step(const std::vector<int> &slots, const int32_t *tokens) override;
  void picks(int n, int32_t *out) override;
  void logits(int n, std::vector<float> &out) override;
  bool device_sample() const override;
  bool sample_gpu(int rows, const GpuSampleReq *reqs, int32_t *out) override;
  bool prefill_sample_gpu(const GpuSampleReq &req, int32_t &out) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_;
};

}  // namespace xenithium::arch::inkling2
