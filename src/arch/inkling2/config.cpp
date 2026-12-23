#include "xenithium/arch/inkling2/config.hpp"

#include <stdexcept>

namespace xenithium::arch::inkling2 {

namespace {
int int_or(const json::Value &o, const char *k, int def) {
  if (const json::Value *v = o.get(k); v && v->is_number()) return static_cast<int>(v->num);
  return def;
}
float flt_or(const json::Value &o, const char *k, float def) {
  if (const json::Value *v = o.get(k); v && v->is_number()) return static_cast<float>(v->num);
  return def;
}
bool bool_or(const json::Value &o, const char *k, bool def) {
  if (const json::Value *v = o.get(k); v && v->is_bool()) return v->b;
  return def;
}
std::vector<int> int_arr_or(const json::Value &o, const char *k, std::vector<int> def) {
  if (const json::Value *a = o.get_array(k)) {
    std::vector<int> out;
    out.reserve(a->arr.size());
    for (const auto &v : a->arr)
      if (v.is_number()) out.push_back(static_cast<int>(v.num));
    return out;
  }
  return def;
}
}  // namespace

bool Config::matches(const model::ModelConfig &mc) {
  const std::string mt = mc.model_type();
  if (mt == "inkling2_loop" || mt == "inkling2_loop_text") return true;
  for (const auto &a : mc.architectures())
    if (a == "Inkling2LoopForConditionalGeneration" || a == "Inkling2ForConditionalGeneration") return true;
  return false;
}

Config Config::parse(const model::ModelConfig &mc) {
  Config c;
  const json::Value &r = mc.root();
  const json::Value &t = mc.text();
  c.eos_token_id = int_or(r, "eos_token_id", c.eos_token_id);
  c.hidden = int_or(t, "hidden_size", c.hidden);
  c.layers = int_or(t, "num_hidden_layers", c.layers);
  c.vocab = int_or(t, "vocab_size", c.vocab);
  c.unpadded_vocab = int_or(t, "unpadded_vocab_size", c.unpadded_vocab);
  c.heads = int_or(t, "num_attention_heads", c.heads);
  c.kv_heads = int_or(t, "num_key_value_heads", c.kv_heads);
  c.head_dim = int_or(t, "head_dim", c.head_dim);
  c.d_rel = int_or(t, "d_rel", c.d_rel);
  c.rel_extent = int_or(t, "rel_extent", c.rel_extent);
  c.sliding_window = int_or(t, "sliding_window_size", c.sliding_window);
  c.sconv_kernel = int_or(t, "sconv_kernel_size", c.sconv_kernel);
  c.attn_res_block = int_or(t, "n_layers_per_attn_res_block", c.attn_res_block);
  c.attn_res_norm_values = bool_or(t, "attn_res_normalize_values", c.attn_res_norm_values);
  c.n_experts = int_or(t, "n_routed_experts", c.n_experts);
  c.topk = int_or(t, "num_experts_per_tok", c.topk);
  c.intermediate = int_or(t, "intermediate_size", c.intermediate);
  c.log_scaling_n_floor = int_or(t, "log_scaling_n_floor", c.log_scaling_n_floor);
  c.log_scaling_alpha = flt_or(t, "log_scaling_alpha", c.log_scaling_alpha);
  c.rms_eps = flt_or(t, "rms_norm_eps", c.rms_eps);
  c.qk_l2_clip = flt_or(t, "qk_l2_clip_threshold", c.qk_l2_clip);
  c.rel_l2_clip = flt_or(t, "rel_l2_clip_threshold", c.rel_l2_clip);
  c.gate_softcap = flt_or(t, "mlp_gate_softcap", c.gate_softcap);
  c.up_softcap = flt_or(t, "mlp_up_softcap", c.up_softcap);
  c.route_scale = flt_or(t, "route_scale", c.route_scale);
  c.final_logit_softcap = flt_or(t, "final_logit_softcapping", c.final_logit_softcap);
  c.max_pos = int_or(t, "model_max_length", c.max_pos);
  c.local_layer_ids = int_arr_or(t, "local_layer_ids", {0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22});
  if (const json::Value *lc = t.get_object("loop_config")) {
    c.core_start = int_or(*lc, "core_start", c.core_start);
    c.core_end = int_or(*lc, "core_end", c.core_end);
    c.num_passes = int_or(*lc, "num_passes", c.num_passes);
    c.gate_rank = int_or(*lc, "gate_rank", c.gate_rank);
  }
  if (const json::Value *m = r.get_object("mtp_config")) {
    c.mtp.present = true;
    c.mtp.hidden = int_or(*m, "hidden_size", c.mtp.hidden);
    c.mtp.layers = int_or(*m, "num_hidden_layers", c.mtp.layers);
    c.mtp.heads = int_or(*m, "num_attention_heads", c.mtp.heads);
    c.mtp.kv_heads = int_or(*m, "num_key_value_heads", c.mtp.kv_heads);
    c.mtp.head_dim = int_or(*m, "head_dim", c.mtp.head_dim);
    c.mtp.intermediate = int_or(*m, "intermediate_size", c.mtp.intermediate);
    c.mtp.max_pos = int_or(*m, "max_position_embeddings", c.mtp.max_pos);
    c.mtp.rms_eps = flt_or(*m, "rms_norm_eps", c.mtp.rms_eps);
    c.mtp.rope_theta = flt_or(*m, "rope_theta", c.mtp.rope_theta);
    c.mtp.sliding_window = int_or(*m, "sliding_window_size", c.mtp.sliding_window);
    c.mtp.block_size = int_or(*m, "block_size", c.mtp.block_size);
    c.mtp.markov_rank = int_or(*m, "markov_rank", c.mtp.markov_rank);
    c.mtp.local_layer_ids = int_arr_or(*m, "local_layer_ids", c.mtp.local_layer_ids);
    c.mtp.target_layer_ids = int_arr_or(*m, "target_layer_ids", c.mtp.target_layer_ids);
  }
  if (c.hidden != 2304 || c.layers != 24 || c.heads != 24 || c.kv_heads != 8 || c.head_dim != 128)
    throw std::runtime_error("inkling2: unexpected model dimensions (expected 24L H=2304 24Q/8KV D=128)");
  return c;
}

}  // namespace xenithium::arch::inkling2
