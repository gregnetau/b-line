#include "xenithium/arch/inkling2/arch.hpp"

#include <sstream>
#include <string>

#include "xenithium/arch/inkling2/config.hpp"

namespace xenithium::arch::inkling2 {

namespace {

using model::Component;
using model::ModelConfig;

model::TensorRole classify_name(std::string_view name) {
  model::TensorRole r;
  if (name.substr(0, 13) == "model.visual.") {
    r.comp = Component::vision;
    return r;
  }
  if (name.find("embed.weight") != std::string_view::npos) {
    r.comp = Component::embedding;
    return r;
  }
  if (name.find("unembed.weight") != std::string_view::npos) {
    r.comp = Component::lm_head;
    return r;
  }
  if (name.find("attn_res.") != std::string_view::npos || name.find("middle_cycle_cross_pass") != std::string_view::npos ||
      name.find(".controllers.") != std::string_view::npos) {
    r.comp = Component::hyper_connection;
    return r;
  }
  if (name.find(".mlp.experts.") != std::string_view::npos) {
    r.comp = Component::routed_experts;
    return r;
  }
  if (name.find(".mlp.gate.") != std::string_view::npos) {
    r.comp = Component::router;
    return r;
  }
  if (name.find(".attn.") != std::string_view::npos || name.find("_sconv.") != std::string_view::npos) {
    r.comp = Component::attention;
    return r;
  }
  if (name.find("norm") != std::string_view::npos) {
    r.comp = Component::norm;
    return r;
  }
  r.comp = Component::other;
  return r;
}

class Inkling2Arch final : public model::Arch {
 public:
  explicit Inkling2Arch(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "inkling2"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "inkling2 (Inkling-2-Mini, HF inkling2_loop): " << c_.layers << " physical layers -> " << c_.num_visits()
      << " effective visits (prelude 0.." << (c_.core_start - 1) << ", core " << c_.core_start << ".." << (c_.core_end - 1)
      << " x" << c_.num_passes << ", coda " << c_.core_end << ".." << (c_.layers - 1) << "), hidden " << c_.hidden
      << ", vocab " << c_.vocab << " (unpadded " << c_.unpadded_vocab << ")\n"
      << "  attention: " << c_.heads << "Q/" << c_.kv_heads << "KV x " << c_.head_dim
      << " NoPE + rel_logits(d_rel=" << c_.d_rel << ", extent=" << c_.rel_extent << ") + SConv(W=" << c_.sconv_kernel
      << ") + 40 local (W=" << c_.sliding_window << ") / 8 global visits\n"
      << "  experts: " << c_.n_experts << " routed top-" << c_.topk << " inter=" << c_.intermediate
      << " (L0..19 bit-exact NVFP4, L20..23 bit-exact MXFP8, SiTU softcap 4/25)\n";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override { return classify_name(name); }

  std::vector<std::string> validate(const model::Checkpoint &, std::vector<std::string> *) const override { return {}; }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override { return {}; }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    model::Budget b;
    b.kv_bytes_per_token = (p.kv_bytes == 1) ? (8 * 2 * c_.kv_heads * (c_.head_dim / 2 + 4)) : (8 * 2 * c_.kv_heads * (c_.head_dim + 2));
    b.expert_bytes = static_cast<int64_t>(2 * c_.intermediate) * (c_.hidden / 2 + c_.hidden / 16) +
                     static_cast<int64_t>(c_.hidden) * (c_.intermediate / 2 + c_.intermediate / 16);
    b.experts_per_card = c_.layers * c_.n_experts;
    b.unique_experts = c_.topk;
    b.expert_step_bytes = static_cast<int64_t>(c_.num_visits()) * c_.topk * b.expert_bytes;
    return b;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return model::ArchEntry{
      "inkling2",
      "Inkling-2-Mini looped MoE (NVFP4 + MXFP8 + Q8_0)",
      "Inkling-2-Mini",
      "inkling2_loop",
      [](const ModelConfig &c) { return Config::matches(c); },
      [](const ModelConfig &c) -> std::unique_ptr<model::Arch> { return std::make_unique<Inkling2Arch>(Config::parse(c)); },
  };
}

}  // namespace xenithium::arch::inkling2
