#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::inkling2 {

struct MtpConfig {
  int hidden = 2304;
  int layers = 3;
  int heads = 24;
  int kv_heads = 8;
  int head_dim = 128;
  int intermediate = 9216;
  int max_pos = 1048576;
  float rms_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int sliding_window = 1024;
  int block_size = 8;
  int markov_rank = 256;
  std::vector<int> local_layer_ids = {0, 2};
  std::vector<int> target_layer_ids = {5, 23, 41, 48};
  bool present = false;

  bool is_local(int l) const {
    for (int id : local_layer_ids)
      if (id == l) return true;
    return false;
  }
};

struct Config {
  int hidden = 2304;
  int layers = 24;
  int vocab = 201024;
  int unpadded_vocab = 200058;
  int heads = 24;
  int kv_heads = 8;
  int head_dim = 128;
  int d_rel = 16;
  int rel_extent = 1024;
  int sliding_window = 1024;
  int sconv_kernel = 4;
  int attn_res_block = 6;
  bool attn_res_norm_values = true;
  int n_experts = 128;
  int topk = 8;
  int intermediate = 1152;
  int core_start = 6;
  int core_end = 18;
  int num_passes = 3;
  int gate_rank = 64;
  int log_scaling_n_floor = 8192;
  float log_scaling_alpha = 0.1f;
  float rms_eps = 1e-6f;
  float qk_l2_clip = 22.627416997969522f;
  float rel_l2_clip = 8.0f;
  float gate_softcap = 4.0f;
  float up_softcap = 25.0f;
  float route_scale = 8.0f;
  float final_logit_softcap = 30.0f;
  int max_pos = 1048576;
  int eos_token_id = 200006;
  std::vector<int> local_layer_ids;
  MtpConfig mtp;

  bool is_local(int l) const {
    for (int id : local_layer_ids)
      if (id == l) return true;
    return false;
  }
  bool is_core(int l) const { return l >= core_start && l < core_end; }
  int num_visits() const { return core_start + (core_end - core_start) * num_passes + (layers - core_end); }
  int nvfp4_layers() const { return 20; }  // L0..L19 NVFP4, L20..L23 MXFP8

  static bool matches(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);
};

}  // namespace xenithium::arch::inkling2
