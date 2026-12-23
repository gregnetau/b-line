#include "xenithium/arch/inkling2/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/arch/inkling2/config.hpp"
#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::inkling2 {
namespace {

void check_options(const serve::Options &o) {
  if (o.tp != 1) throw serve::OptionError("inkling2 currently runs single-card (--tp 1)");
  if (o.kv != "int8" && o.kv != "int4" && o.kv != "bf16")
    throw serve::OptionError("inkling2 supports --kv int8 or --kv int4 (WHT64)");
  if (o.slots < 1 || o.slots > 8) throw serve::OptionError("inkling2 supports --slots 1..8");
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("inkling2 context must be 2..1048576");
  // Issue #76 fail-fast pre-load drafter validation before opening GPU!
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!std::filesystem::exists(o.drafter_model))
      throw serve::OptionError("inkling2 --drafter-model does not exist: " + o.drafter_model);
    if (std::filesystem::is_directory(o.drafter_model) &&
        !std::filesystem::exists(o.drafter_model + "/dflare.safetensors") &&
        !std::filesystem::exists(o.drafter_model + "/mtp.safetensors"))
      throw serve::OptionError("inkling2 --drafter-model directory missing dflare.safetensors/mtp.safetensors: " + o.drafter_model);
  }
  if (!o.qsa_model.empty()) {
    if (!std::filesystem::exists(o.qsa_model))
      throw serve::OptionError("inkling2 --qsa-model does not exist: " + o.qsa_model);
    if (o.qsa_topk < 64 || o.qsa_topk > 2048)
      throw serve::OptionError("inkling2 --qsa-topk must be 64..2048");
  }
  if (!o.selfspec_lora.empty()) {
    if (!std::filesystem::exists(o.selfspec_lora))
      throw serve::OptionError("inkling2 --selfspec-lora does not exist: " + o.selfspec_lora);
    if (std::filesystem::is_directory(o.selfspec_lora) &&
        !std::filesystem::exists(o.selfspec_lora + "/adapter_model.safetensors"))
      throw serve::OptionError("inkling2 --selfspec-lora directory missing adapter_model.safetensors: " + o.selfspec_lora);
  }
  if (!o.engram_graft.empty()) {
    try {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables);
      (void)engram_graft::load_layer1_plan(l1_json);
      (void)engram_graft::resolve_donor_tokenizer_dir(o.engram_tables);
      if (ad.meta.insertion_layer != 18)
        throw serve::OptionError("inkling2 --engram-graft requires Coda insertion_layer == 18 (got " +
                                 std::to_string(ad.meta.insertion_layer) + ")");
      if (ad.meta.d_model != 2304)
        throw serve::OptionError("inkling2 --engram-graft d_model mismatch (expected 2304, got " +
                                 std::to_string(ad.meta.d_model) + ")");
    } catch (const serve::OptionError &) {
      throw;
    } catch (const std::exception &e) {
      throw serve::OptionError(std::string("inkling2 --engram-graft invalid: ") + e.what());
    }
  }
}

double engram_graft_gib(const serve::Options &o) {
  if (o.engram_graft.empty()) return 0.0;
  std::error_code ec;
  const auto sz = std::filesystem::file_size(o.engram_graft, ec);
  const double bytes = (!ec && sz > 0) ? (static_cast<double>(sz) + 24.0 * 1048576.0) : (88.0 * 1048576.0);
  return std::max(0.10, bytes / 1073741824.0);
}

ModelOptions make_opts(const serve::Options &o) {
  ModelOptions mo;
  mo.model_dir = o.model_dir;
  if (!o.drafter_model.empty()) {
    if (std::filesystem::is_directory(o.drafter_model)) {
      const std::string p1 = o.drafter_model + "/dflare.safetensors";
      mo.drafter_file = std::filesystem::exists(p1) ? p1 : (o.drafter_model + "/mtp.safetensors");
    } else {
      mo.drafter_file = o.drafter_model;
    }
  }
  mo.context = static_cast<int>(o.context);
  mo.slots = o.slots;
  mo.prefill_chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 1024) : 0;
  mo.kv_mode = (o.kv == "int4") ? 1 : 0;
  mo.drafter = o.drafter;
  const int req_d = (o.drafter_depth > 0) ? o.drafter_depth : ((o.drafter_wide_explicit && o.drafter_wide > 0) ? o.drafter_wide : 5);
  mo.drafter_depth = std::clamp(req_d, 1, 7);
  mo.drafter_int4 = (o.drafter_int4 != 0);
  mo.qsa_model = o.qsa_model;
  mo.qsa_topk = o.qsa_topk;
  mo.selfspec_lora = o.selfspec_lora;
  mo.copy_lookup = (o.copy_lookup != 0);
  mo.graphs = (o.graphs != 0);
  mo.card = o.card;
  mo.reserve_gib = std::max(0.5, o.reserve_gib) + engram_graft_gib(o);
  return mo;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {
    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      const std::string store_desc = store->describe();
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      engram_layer_ = std::make_unique<engram_graft::GraftLayer>(
          model_.queue(), ad, std::move(store), std::move(hasher), /*max_rows=*/64, /*hc_streams=*/1,
          static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
          engram_graft::StreamLayout::Planar, std::move(donor_tok));
      model_.set_engram_graft(engram_layer_.get());
      std::fprintf(stderr,
                   "server: inkling2 Coda Layer-%d Engram graft loaded (%s, sha256=%.12s, alpha=%.3f, tau=%.4f, GPU %.1f MiB, %s)\n",
                   ad.meta.insertion_layer, o.engram_graft.c_str(), ad.meta.adapter_sha256.c_str(),
                   o.engram_graft_alpha, ad.meta.tau,
                   static_cast<double>(engram_layer_->device_bytes()) / 1048576.0, store_desc.c_str());
    }
  }
  ~Backend() override {
    model_.set_engram_graft(nullptr);
    engram_layer_.reset();
  }
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &, const text::Tokenizer &tok, bool warmup) override {
    if (engram_layer_) engram_layer_->bind_recipient_tokenizer(&tok);
    if (!warmup) return;
    const int32_t wtok[2] = {1, 2};
    model_.begin(0);
    model_.prefill(0, wtok, 1, wtok[1]);
    (void)model_.prefill_pick();
    model_.begin(0);
  }
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  Model model_;
  std::unique_ptr<engram_graft::GraftLayer> engram_layer_;
};

std::unique_ptr<serve::Backend> open_fn(const serve::Options &o, const model::ModelConfig &, std::string_view) {
  check_options(o);
  return std::make_unique<Backend>(o);
}

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{"inkling2", {"inkling2"}, open_fn, nullptr, {}};
}

}  // namespace xenithium::arch::inkling2
