// Host-only gate for the Qwen4-35B-A3B port (Qwen/Qwen4-35B-A3B, model_type qwen4_moe, served by arch qwen38), with
// no weights on the machine:
//   * config.json (tests/data/qwen4/config.json, the official file): the family, every size the kernels and the budget
//     read, the registry's match (and a qwen4_exp copy still parses as Qwen3.8);
//   * the official BF16 checkpoint's every tensor (tests/data/qwen4/tensors.json: names from its index, dtypes and shapes
//     from its shard headers) as sparse safetensors files (headers only, no data): validate() clean, the PLE table's rows;
//   * the layout the RTN bake assembles from it (per-expert int4 GPTQ experts, int8 PLE rows, act_bits 16): validate()
//     clean, the dense plan at TP2, the TP2 budget's expert bytes / experts per card / KV bytes per token;
//   * the engram (PLE) layout derived from the config == the checkpoint's 128 x 1,250,028 rows;
//   * the QAT NVFP4 K / V quantiser (qsa_ref_nvfp4) on vLLM's tie vector and its round-trip identities;
//   * the int8-row expert bake (rtn --bits 8, format w8r1): its config, validate() clean, the blob strides (TP1 3,158,016,
//     TP2 1,583,104), the TP2 budget, and every refusal: int8 config on int4 files and back, an unknown format version,
//     8 bits without the version, one layer's file from another bake, native/ holding the other format's packs;
//   * the resident PLE table (RowReader::make_resident) == the pread gathers;
//   * the shared KV pool's auto size at Qwen4's 1M trained positions.
// Copyright 2026 nxtlvltech. Added for an unofficial Qwen4-35B-A3B / Arc Pro B70 port of Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

#include "xenithium/arch/qwen38/arch.hpp"
#include "xenithium/arch/qwen38/decode_tuning.hpp"
#include "xenithium/arch/qwen38/experts.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/kernels/embed/ple_ref.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/model/row_reader.hpp"
#include "xenithium/serve/backend.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace fs = std::filesystem;
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace q38 = xenithium::arch::qwen38;
namespace json = xenithium::json;

int g_failures = 0, g_checks = 0;
bool expect(bool ok, const std::string &what) {
  ++g_checks;
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
  return ok;
}

std::string data_dir() { return std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/qwen4"; }
std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

fs::path temp_dir(const std::string &tag) {
  const char *tmp = std::getenv("TMPDIR");
  const fs::path d = fs::path(tmp ? tmp : "/tmp") / ("xen-test-qwen4-" + tag + "-" + std::to_string(::getpid()));
  fs::remove_all(d);
  fs::create_directories(d);
  return d;
}

struct T {
  std::string name, dtype;
  std::vector<int64_t> shape;
};
size_t dtype_bytes(const std::string &d) {
  if (d == "BF16" || d == "F16") return 2;
  if (d == "I64") return 8;
  if (d == "I32" || d == "F32") return 4;
  return 1;  // U8, I8, F8_E4M3
}
// A safetensors file of `ts` whose data is never written: the header, then the file sized past the last tensor (a sparse
// file: the checkpoint reader only reads headers and checks the offsets against the size).
void sparse_shard(const fs::path &p, const std::vector<T> &ts, const std::string &meta = "") {
  std::string h = R"({"__metadata__":{"format":"pt")" + meta + "}";
  uint64_t off = 0;
  for (const T &t : ts) {
    uint64_t n = dtype_bytes(t.dtype);
    std::string sh;
    for (size_t i = 0; i < t.shape.size(); ++i) {
      n *= static_cast<uint64_t>(t.shape[i]);
      sh += (i ? "," : "") + std::to_string(t.shape[i]);
    }
    h += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(off) + "," +
         std::to_string(off + n) + "]}";
    off += n;
  }
  h += "}";
  while ((h.size() + 8) % 8) h += ' ';
  {
    std::ofstream o(p, std::ios::binary);
    const uint64_t hn = h.size();
    for (int i = 0; i < 8; ++i) o.put(static_cast<char>((hn >> (8 * i)) & 0xff));
    o << h;
  }
  fs::resize_file(p, 8 + h.size() + off);
}

std::vector<T> official_tensors() {
  json::Value v;
  std::string err;
  if (!json::parse(read_all(data_dir() + "/tensors.json"), v, &err)) throw std::runtime_error("tensors.json: " + err);
  std::vector<T> out;
  for (const auto &e : v.get_array("tensors")->arr) {
    T t{e.arr[0].str, e.arr[1].str, {}};
    for (const auto &d : e.arr[2].arr) t.shape.push_back(static_cast<int64_t>(d.num));
    out.push_back(std::move(t));
  }
  return out;
}

bool has(const std::vector<std::string> &v, const std::string &needle) {
  for (const auto &s : v)
    if (s.find(needle) != std::string::npos) return true;
  return false;
}
std::string joined(const std::vector<std::string> &v, size_t n = 6) {
  std::string s;
  for (size_t i = 0; i < v.size() && i < n; ++i) s += (i ? "; " : "") + v[i];
  return s;
}

// ---- config.json -------------------------------------------------------------------------------------------------------
void config() {
  const auto mc = m::ModelConfig::load(data_dir());
  const q38::Config c = q38::Config::parse(mc);
  expect(c.family == q38::Family::qwen4_moe && std::string(q38::family_name(c.family)) == "qwen4_moe", "config: family qwen4_moe");
  expect(c.hidden == 2048 && c.layers == 40 && c.full_layers() == 10 && c.full_interval == 4 && c.vocab == 248320,
         "config: hidden 2048, 40 layers (10 QSA, every 4th), vocab 248,320");
  expect(c.q_heads == 16 && c.kv_heads == 2 && c.head_dim == 256 && static_cast<int>(c.partial_rotary * c.head_dim + 0.5) == 64 &&
             c.idx_heads == 4 && c.idx_kv_heads == 1 && c.idx_head_dim == 128 && c.idx_compress == 4 && c.idx_budget == 2048,
         "config: QSA 16 q / 2 kv x 256 (group 8), rotary 64, indexer 4 + 1 x 128, compress 4, budget 2048");
  expect(c.lin_k_heads == 16 && c.lin_v_heads == 32 && c.lin_k_dim == 128 && c.lin_v_dim == 128 && c.conv_kernel == 4 && c.lin_qkv() == 8192,
         "config: GDN 16 k / 32 v heads x 128, conv 4, qkv rows 8192");
  expect(c.experts == 256 && c.topk == 8 && c.moe_inter == 512 && c.shared_inter == 512, "config: MoE 256 experts top-8, inter 512, shared 512");
  expect(c.hc == 4 && c.hc_lowrank == 256, "config: 4 hyper-connection streams, low rank 256");
  expect(c.ple_layer == 1 && c.ngram == 3 && c.ple_heads() == 16 && c.ple_head_dim() == 128 && c.ple_dim == 2048 && c.ple_split_parts == 128 &&
             c.ngram_vocab_base == 10000000 && c.ple_divisor == 512,
         "config: PLE at decoder layer 1, 3-gram, 16 heads x 128, 128 shards, base 10,000,000, divisible by 512");
  expect(c.max_positions == 1048576 && c.mrope_section == std::vector<int>({11, 11, 10}) && c.rope_theta == 1e7,
         "config: 1,048,576 positions (native, no YaRN), M-RoPE [11, 11, 10], theta 1e7");
  expect(c.mtp_layers == 1 && c.w_unquantized && c.eos == std::vector<int64_t>({248044}), "config: 1 MTP layer, a BF16 source, eos 248044");
  // QSA's select caps the context at kQsaMaxTokens: Qwen4's trained length fits exactly
  expect(c.max_positions <= k::kQsaMaxTokens, "config: the trained 1M positions fit the QSA select (kQsaMaxTokens 1,048,576)");

  const auto arch = m::open_arch(mc);
  expect(arch && arch->id() == "qwen38" && arch->describe().find("qwen4_moe") != std::string::npos, "registry: arch qwen38 serves it, describe names qwen4_moe");
  // Qwen3.8 (qwen4_exp) still parses as such: the same file with the old model_type / architectures
  {
    const fs::path d = temp_dir("exp");
    std::string cfg = read_all(data_dir() + "/config.json");
    for (const auto &[a, b] : {std::pair<std::string, std::string>{"\"model_type\": \"qwen4_moe\"", "\"model_type\": \"qwen4_exp\""},
                               {"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"}})
      for (size_t p; (p = cfg.find(a)) != std::string::npos;) cfg.replace(p, a.size(), b);
    std::ofstream(d / "config.json") << cfg;
    const auto me = m::ModelConfig::load(d.string());
    expect(q38::Config::parse(me).family == q38::Family::qwen4_exp && m::open_arch(me)->describe().find("Flash-Next") != std::string::npos,
           "registry: a qwen4_exp config is still Qwen3.8-Flash-Next");
    fs::remove_all(d);
  }
  // the expert blob: int4 codes + fp16 scales of gate | up and down, 4 KiB stride
  const auto lay = q38::ExpertLayout::of(c);
  expect(lay.bytes == 1622016 && lay.stride == 1622016, "experts: one blob = 1,622,016 bytes (int4 g128 + fp16 scales), 4 KiB aligned");
}

// ---- the official BF16 checkpoint (headers only) -----------------------------------------------------------------------
void bf16_source() {
  const fs::path d = temp_dir("bf16");
  fs::copy_file(data_dir() + "/config.json", d / "config.json");
  const auto ts = official_tensors();
  expect(ts.size() == 1466, "BF16 source: 1,466 tensors listed (" + std::to_string(ts.size()) + ")");
  // as the repo splits them: a few files (the reader takes any split)
  std::vector<T> a, b;
  for (const auto &t : ts) (t.name.find("ngram_embedding.shard_") != std::string::npos ? a : b).push_back(t);
  sparse_shard(d / "model-00001-of-00002.safetensors", a);
  sparse_shard(d / "model-00002-of-00002.safetensors", b);
  const auto ck = m::Checkpoint::open(d.string());
  const auto mc = m::ModelConfig::load(d.string());
  const auto arch = m::open_arch(mc);
  std::vector<std::string> warn;
  const auto bad = arch->validate(ck, &warn);
  if (!expect(bad.empty(), "BF16 source: validate() finds every tensor the arch reads with its dtype and shape")) std::printf("    %s\n", joined(bad).c_str());
  expect(has(warn, "PLE table: 160003584 rows x 128 (BF16)"), "BF16 source: the PLE table = 160,003,584 rows x 128 BF16 (" + joined(warn) + ")");
  expect(has(warn, "333 vision-tower tensors"), "BF16 source: 333 vision-tower tensors (--vision 1)");
  expect(!has(warn, "MTP"), "BF16 source: the MTP layer ships in the checkpoint (no missing-drafter warning)");
  int mtp = 0, vis = 0, other = 0;
  for (const auto &t : ck.tensors()) {
    const auto r = arch->classify(t.name);
    mtp += r.comp == m::Component::mtp, vis += r.comp == m::Component::vision, other += r.comp == m::Component::other;
  }
  expect(other == 0 && vis == 333 && mtp > 0, "BF16 source: every tensor classified (" + std::to_string(mtp) + " MTP, " + std::to_string(vis) + " vision)");
  fs::remove_all(d);
}

// ---- the RTN bake's assembled layout ------------------------------------------------------------------------------------
// What `xenithium-bake rtn` + `ple` + `assemble --act-bits 16` write: the trunk (every source tensor but the routed
// experts and the PLE table), experts-LNN (per-expert qweight / qzeros / scales, auto_gptq int4 g128), ple-int8 (U8
// [rows, 132] + the I64 index tensors), config.json + quantization_config.
void baked() {
  const fs::path d = temp_dir("baked");
  {
    std::string cfg = read_all(data_dir() + "/config.json");
    const size_t tc = cfg.find("\"text_config\"");
    cfg.insert(cfg.find('{', tc) + 1, "\n    \"ple_embedding_dtype\": \"int8\",");
    size_t end = cfg.rfind('}');
    while (end > 0 && (cfg[end - 1] == '\n' || cfg[end - 1] == ' ')) --end;
    cfg = cfg.substr(0, end) +
          ",\n  \"quantization_config\": {\"quant_method\": \"auto-round\", \"bits\": 4, \"group_size\": 128, \"sym\": true, \"data_type\": \"int\", "
          "\"packing_format\": \"auto_round:auto_gptq\", \"act_bits\": 16, \"act_group_size\": 128, \"act_dynamic\": true, \"xenithium_bake\": \"rtn\"}\n}\n";
    std::ofstream(d / "config.json") << cfg;
  }
  const auto src = official_tensors();
  const int L = 40, E = 256, H = 2048, I = 512;
  std::vector<T> trunk, ple;
  for (const auto &t : src) {
    if (t.name.find(".mlp.experts.") != std::string::npos) continue;
    if (t.name.find("ngram_embedding.shard_") != std::string::npos) ple.push_back({t.name, "U8", {t.shape[0], t.shape[1] + 4}});
    else if (t.name.find("ple.ple_embedding.") != std::string::npos) ple.push_back(t);
    else trunk.push_back(t);
  }
  sparse_shard(d / "trunk-00.safetensors", trunk);
  sparse_shard(d / "ple-int8-00.safetensors", ple);
  for (int l = 0; l < L; ++l) {
    std::vector<T> ex;
    const std::string P = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
    for (int e = 0; e < E; ++e) {
      const std::string p = P + std::to_string(e) + ".";
      for (const char *proj : {"gate_proj.", "up_proj."}) {
        ex.push_back({p + proj + "qweight", "I32", {H / 8, I}});
        ex.push_back({p + proj + "qzeros", "I32", {H / 128, I / 8}});
        ex.push_back({p + proj + "scales", "F16", {H / 128, I}});
      }
      ex.push_back({p + "down_proj.qweight", "I32", {I / 8, H}});
      ex.push_back({p + "down_proj.qzeros", "I32", {I / 128, H / 8}});
      ex.push_back({p + "down_proj.scales", "F16", {I / 128, H}});
    }
    char n[48];
    std::snprintf(n, sizeof n, "experts-L%02d.safetensors", l);
    sparse_shard(d / n, ex);
  }
  const auto ck = m::Checkpoint::open(d.string());
  const auto mc = m::ModelConfig::load(d.string());
  const q38::Config c = q38::Config::parse(mc);
  expect(!c.w_unquantized && c.act_bits == 16 && c.w_bits == 4 && c.w_group == 128, "baked: int4 g128 sym experts, act_bits 16 (RTN: bf16 activations)");
  const auto arch = m::open_arch(mc);
  std::vector<std::string> warn;
  const auto bad = arch->validate(ck, &warn);
  if (!expect(bad.empty(), "baked: validate() clean (per-expert GPTQ tensors, int8 PLE rows)")) std::printf("    %s\n", joined(bad).c_str());
  expect(has(warn, "PLE table: 160003584 rows x 128 (int8 rows) = 19.67 GiB"), "baked: the PLE table = 160,003,584 int8 rows (" + joined(warn) + ")");

  m::DeployParams p;
  p.cards = 2, p.context = 1048576, p.seqs = 1, p.kv_bytes = 1, p.kv_v4 = true, p.dense_bytes = 1;
  std::vector<m::DenseSpec> plan;
  try {
    plan = arch->dense_plan(ck, p);
  } catch (const std::exception &e) {
    std::printf("    %s\n", e.what());
  }
  int qkv_heads = 0;
  for (const auto &s : plan)
    if (s.name.find("self_attn.q_proj.weight") != std::string::npos) qkv_heads += s.append_heads == 2 && s.append.size() == 2;
  expect(!plan.empty() && qkv_heads == 10, "baked: the TP2 dense plan (" + std::to_string(plan.size()) + " tensors; 10 q_proj with k | v appended per kv head)");
  const m::Budget b = arch->budget(ck, p);
  expect(b.expert_bytes == 1622016.0 && b.experts_per_card == 5120, "baked: TP2 budget: 1,622,016 bytes per expert, 5,120 experts per card");
  // int8-v4 at TP2 (one kv head per card): K 256 + fp32 scale 4, V 128 + 8 bf16 scales 16 = 404 bytes, + the indexer's
  // compressed key 128 x 2 / 4 = 64, per QSA layer and token: 10 layers = 4,680 bytes (11 with the MTP layer: 5,148)
  expect(b.kv_bytes_per_token == 4680.0, "baked: TP2 int8-v4 KV = 4,680 bytes per token per card (" + std::to_string(b.kv_bytes_per_token) + ")");
  p.drafter = true;
  expect(arch->budget(ck, p).kv_bytes_per_token == 5148.0, "baked: + the MTP layer's KV = 5,148 bytes per token per card");
  double experts_gib = b.expert_bytes * static_cast<double>(b.experts_per_card) / (1ull << 30);
  expect(experts_gib > 7.6 && experts_gib < 7.8 && b.hot_experts_fit == b.experts_per_card,
         "baked: every expert fits a card at TP2 (" + std::to_string(experts_gib) + " GiB of experts per card, 1M-token KV)");
  // four cards: the heads split (2 kv heads x 2 cards each) is a valid budget; the attention kernel refuses it at load
  p.cards = 4;
  p.drafter = false;
  bool ok4 = true;
  try {
    (void)arch->budget(ck, p);
  } catch (const std::exception &) {
    ok4 = false;
  }
  expect(ok4, "baked: TP4 budget splits (the QSA kernel's 8-head group is built for TP1 / TP2 only: QsaSet refuses TP4 at load)");
  fs::remove_all(d);
}

// ---- the int8-row expert bake (rtn --bits 8 + assemble --expert-bits 8) -----------------------------------------------------
// The trunk and the PLE rows as the int4 bake's; experts-LNN with per-expert weight I8 [n][k] + weight_scale F32 [n] and
// the metadata xenithium_expert_format w8r1; the quantization_config of assemble --expert-bits 8.
namespace w8 {
const char *kQc8 =
    ",\n  \"quantization_config\": {\"quant_method\": \"xenithium\", \"bits\": 8, \"group_size\": -1, \"sym\": true, \"data_type\": \"int\", "
    "\"packing_format\": \"xenithium:w8-row\", \"xenithium_expert_format\": \"w8r1\", \"act_bits\": 16, \"xenithium_bake\": \"rtn8\"}\n}\n";
const char *kQc4 =
    ",\n  \"quantization_config\": {\"quant_method\": \"auto-round\", \"bits\": 4, \"group_size\": 128, \"sym\": true, \"data_type\": \"int\", "
    "\"packing_format\": \"auto_round:auto_gptq\", \"act_bits\": 16, \"xenithium_bake\": \"rtn\"}\n}\n";
void write_config(const fs::path &d, const std::string &qc) {
  std::string cfg = read_all(data_dir() + "/config.json");
  const size_t tc = cfg.find("\"text_config\"");
  cfg.insert(cfg.find('{', tc) + 1, "\n    \"ple_embedding_dtype\": \"int8\",");
  size_t end = cfg.rfind('}');
  while (end > 0 && (cfg[end - 1] == '\n' || cfg[end - 1] == ' ')) --end;
  std::ofstream(d / "config.json") << cfg.substr(0, end) + qc;
}
// The trunk + PLE files, and every layer's experts in int8 rows (w8 true) or int4 GPTQ; `odd` (>= 0): that layer's file
// carries `odd_meta` as its metadata instead (default none: a file from another bake). split_e > 0: layer `odd`'s experts
// [split_e, E) go to a second file experts-LNNb (an export that spreads a layer over shards), which carries odd_meta; the
// first keeps the bake's metadata.
void write_files(const fs::path &d, bool int8, int odd = -1, const std::string &odd_meta = "", int split_e = 0) {
  const int L = 40, E = 256, H = 2048, I = 512;
  std::vector<T> trunk, ple;
  for (const auto &t : official_tensors()) {
    if (t.name.find(".mlp.experts.") != std::string::npos) continue;
    if (t.name.find("ngram_embedding.shard_") != std::string::npos) ple.push_back({t.name, "U8", {t.shape[0], t.shape[1] + 4}});
    else if (t.name.find("ple.ple_embedding.") != std::string::npos) ple.push_back(t);
    else trunk.push_back(t);
  }
  sparse_shard(d / "trunk-00.safetensors", trunk);
  sparse_shard(d / "ple-int8-00.safetensors", ple);
  for (int l = 0; l < L; ++l) {
    std::vector<T> ex, ex2;
    const std::string P = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
    for (int e = 0; e < E; ++e) {
      const std::string p = P + std::to_string(e) + ".";
      if (l == odd && split_e > 0 && e == split_e) std::swap(ex, ex2);  // experts [split_e, E) into the second file
      if (int8) {
        for (const char *proj : {"gate_proj.", "up_proj."}) {
          ex.push_back({p + proj + "weight", "I8", {I, H}});
          ex.push_back({p + proj + "weight_scale", "F32", {I}});
        }
        ex.push_back({p + "down_proj.weight", "I8", {H, I}});
        ex.push_back({p + "down_proj.weight_scale", "F32", {H}});
      } else {
        for (const char *proj : {"gate_proj.", "up_proj."}) {
          ex.push_back({p + proj + "qweight", "I32", {H / 8, I}});
          ex.push_back({p + proj + "qzeros", "I32", {H / 128, I / 8}});
          ex.push_back({p + proj + "scales", "F16", {H / 128, I}});
        }
        ex.push_back({p + "down_proj.qweight", "I32", {I / 8, H}});
        ex.push_back({p + "down_proj.qzeros", "I32", {I / 128, H / 8}});
        ex.push_back({p + "down_proj.scales", "F16", {I / 128, H}});
      }
    }
    char n[48];
    std::snprintf(n, sizeof n, "experts-L%02d.safetensors", l);
    const std::string own = int8 ? R"(,"xenithium_scheme":"w8row-sym-rtn","xenithium_expert_format":"w8r1")" : R"(,"xenithium_scheme":"w4g128-sym-rtn")";
    if (l == odd && split_e > 0) {  // (ex holds experts [split_e, E) after the swap, ex2 the first ones)
      sparse_shard(d / n, ex2, own);
      std::snprintf(n, sizeof n, "experts-L%02db.safetensors", l);
      sparse_shard(d / n, ex, odd_meta);
    } else {
      sparse_shard(d / n, ex, l == odd ? odd_meta : own);
    }
  }
}
std::vector<std::string> problems(const fs::path &d) {
  const auto ck = m::Checkpoint::open(d.string());
  const auto arch = m::open_arch(m::ModelConfig::load(d.string()));
  return arch->validate(ck, nullptr);
}
bool parse_throws(const fs::path &d, const std::string &needle) {
  try {
    (void)q38::Config::parse(m::ModelConfig::load(d.string()));
  } catch (const std::exception &e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}
}  // namespace w8

void baked_w8() {
  const fs::path d = temp_dir("w8");
  w8::write_config(d, w8::kQc8);
  w8::write_files(d, true);
  const auto mc = m::ModelConfig::load(d.string());
  const q38::Config c = q38::Config::parse(mc);
  expect(c.wfmt == q38::ExpertFormat::w8r1 && c.w_bits == 8 && c.w_group == -1 && c.w_sym && c.act_bits == 16 && !c.w_unquantized &&
             std::string(q38::expert_format_name(c.wfmt)) == "w8r1",
         "w8: quantization_config -> int8 per-row experts (w8r1), bf16 activations");
  const auto arch = m::open_arch(mc);
  expect(arch->describe().find("w8r1") != std::string::npos, "w8: describe() names the format");
  const auto ck = m::Checkpoint::open(d.string());
  std::vector<std::string> warn;
  const auto bad = arch->validate(ck, &warn);
  if (!expect(bad.empty(), "w8: validate() clean (per-expert weight I8 + weight_scale F32, int8 PLE rows, files' metadata w8r1)"))
    std::printf("    %s\n", joined(bad).c_str());
  const auto lay = q38::ExpertLayout::of(c);
  expect(lay.fmt == q38::ExpertFormat::w8r1 && lay.bytes == 3158016 && lay.stride == 3158016,
         "w8: one TP1 blob = 3,158,016 bytes (int8 codes + fp32 row scales), 4 KiB aligned");
  expect(k::moe_w8_layout(c.hidden, c.moe_inter / 2).bytes == 1583104, "w8: a TP2 card's blob = 1,583,104 bytes (1.952 x int4's 811,008)");
  expect(q38::expert_tensors(ck, 7, 255, c.wfmt).size() == 6 && q38::native_expert_file(3, c.wfmt) == "/experts-L03.w8r1.tp2" &&
             q38::native_expert_file(3) == "/experts-L03.s4.tp2",
         "w8: 6 tensors per expert; native packs experts-LNN.w8r1.tp2 (int4: .s4.tp2)");
  m::DeployParams p;
  p.cards = 2, p.context = 1048576, p.seqs = 1, p.kv_bytes = 1, p.kv_v4 = true, p.dense_bytes = 1;
  const m::Budget b = arch->budget(ck, p);
  const double gib = b.expert_bytes * static_cast<double>(b.experts_per_card) / (1ull << 30);
  expect(b.expert_bytes == 3158016.0 && b.experts_per_card == 5120 && gib > 15.0 && gib < 15.1 && b.kv_bytes_per_token == 4680.0,
         "w8: TP2 budget: 3,158,016 bytes per expert, 5,120 per card = " + std::to_string(gib) + " GiB; KV 4,680 B / token as int4");
  p.cards = 1;
  const m::Budget b1 = arch->budget(ck, p);
  expect(b1.hot_experts_fit < b1.experts_per_card, "w8: one card does not hold every int8 expert at 1M context (" + std::to_string(b1.hot_experts_fit) + " of " +
                                                         std::to_string(b1.experts_per_card) + ")");
  {  // the packer on the bake's tensors (zero data in these sparse files): the whole stride written; a wrong shape refused
    const auto buf = m::bulk_read(ck, q38::expert_tensors(ck, 3, 7, c.wfmt));
    std::vector<uint8_t> blob(lay.stride, 0xA5);
    bool packed = true;
    try {
      q38::pack_expert(lay, ck, buf, 3, 7, blob.data());
    } catch (const std::exception &e) {
      packed = false;
      std::printf("    %s\n", e.what());
    }
    expect(packed && std::all_of(blob.begin(), blob.end(), [](uint8_t v) { return v == 0; }), "w8: pack_expert packs the bake's tensors (zero data -> a zero blob, every byte written)");
    const fs::path d5 = temp_dir("w8shape");
    const std::string p = "model.language_model.layers.0.mlp.experts.0.";
    w8::write_config(d5, w8::kQc8);
    sparse_shard(d5 / "experts-L00.safetensors",
                 {{p + "gate_proj.weight", "I8", {512, 2048}}, {p + "gate_proj.weight_scale", "F32", {512}}, {p + "up_proj.weight", "I8", {512, 2048}},
                  {p + "up_proj.weight_scale", "F32", {512}}, {p + "down_proj.weight", "I8", {2048, 256}}, {p + "down_proj.weight_scale", "F32", {2048}}},
                 R"(,"xenithium_expert_format":"w8r1")");
    const auto ck5 = m::Checkpoint::open(d5.string());
    const auto buf5 = m::bulk_read(ck5, q38::expert_tensors(ck5, 0, 0, c.wfmt));
    bool refused = false;
    try {
      q38::pack_expert(lay, ck5, buf5, 0, 0, blob.data());
    } catch (const std::exception &e) {
      refused = std::string(e.what()).find("not int8 rows of this model's shape") != std::string::npos;
    }
    expect(refused, "w8 refusal: pack_expert refuses a tensor of the wrong shape (down_proj.weight [2048][256]) before reading it");
    fs::remove_all(d5);
  }
  // ---- refusals ----
  // native/: the other format's packs only -> refused; the own format's -> taken
  fs::create_directories(d / "native");
  std::ofstream(d / "native" / "experts-L00.s4.tp2") << "x";
  bool threw = false;
  try {
    (void)q38::native_blob_dir(d.string(), q38::ExpertFormat::w8r1);
  } catch (const std::exception &e) {
    threw = std::string(e.what()).find("int4 (w4g128) expert packs but this model's experts are int8") != std::string::npos;
  }
  expect(threw, "w8 refusal: native/ holding only int4 packs is refused for int8 experts (run pack-native again or remove native/)");
  std::ofstream(d / "native" / "experts-L00.w8r1.tp2") << "x";
  expect(q38::native_blob_dir(d.string(), q38::ExpertFormat::w8r1).value_or("") == (d / "native").string(), "w8: native/ with experts-L00.w8r1.tp2 is taken");
  fs::remove(d / "native" / "experts-L00.s4.tp2");
  threw = false;
  try {
    (void)q38::native_blob_dir(d.string(), q38::ExpertFormat::w4g128);
  } catch (const std::exception &e) {
    threw = std::string(e.what()).find("int8 (w8r1) expert packs but this model's experts are int4") != std::string::npos;
  }
  expect(threw, "w8 refusal: native/ holding only int8 packs is refused for int4 experts");
  fs::remove_all(d / "native");
  // a format version this build does not know, and 8 bits without the version
  {
    const fs::path d2 = temp_dir("w8v");
    std::string qc = w8::kQc8;
    qc.replace(qc.find("\"w8r1\""), 6, "\"w8r2\"");
    w8::write_config(d2, qc);
    expect(w8::parse_throws(d2, "made by a newer bake"), "w8 refusal: xenithium_expert_format w8r2 (a newer bake) is refused by name");
    std::string qn = w8::kQc8;
    const std::string key = "\"xenithium_expert_format\": \"w8r1\", ";
    qn.erase(qn.find(key), key.size());
    w8::write_config(d2, qn);
    expect(w8::parse_throws(d2, "8-bit experts without xenithium_expert_format"), "w8 refusal: bits 8 without the format version is refused");
    std::string qg = w8::kQc8;
    const std::string g1 = "\"group_size\": -1";
    qg.replace(qg.find(g1), g1.size(), "\"group_size\": 128");
    w8::write_config(d2, qg);
    expect(w8::parse_throws(d2, "group_size -1"), "w8 refusal: w8r1 with a group size is refused");
    fs::remove_all(d2);
  }
  // one layer's expert file from another bake (no w8r1 in its metadata)
  {
    const fs::path d3 = temp_dir("w8mixed");
    w8::write_config(d3, w8::kQc8);
    w8::write_files(d3, true, 17);
    const auto pr = w8::problems(d3);
    expect(has(pr, "experts-L17.safetensors: its metadata names expert format 'none'"), "w8 refusal: a layer's file without the w8r1 metadata (" + joined(pr, 2) + ")");
    fs::remove_all(d3);
  }
  // a layer spread over two shards: the check reads every shard that holds experts, not only expert 0's
  {
    const fs::path d6 = temp_dir("w8split");
    w8::write_config(d6, w8::kQc8);
    w8::write_files(d6, true, 9, "", 200);
    const auto pr = w8::problems(d6);
    expect(has(pr, "experts-L09b.safetensors: its metadata names expert format 'none'"),
           "w8 refusal: a second shard of layer 9 (experts 200-255) without the w8r1 metadata (" + joined(pr, 2) + ")");
    w8::write_files(d6, true, 9, R"(,"xenithium_expert_format":"w8r1")", 200);
    expect(w8::problems(d6).empty(), "w8: the same split with w8r1 on both shards is clean");
    fs::remove_all(d6);
  }
  // the int8 config on int4 files, and the int4 config on int8 files
  {
    const fs::path d4 = temp_dir("w8cross");
    w8::write_config(d4, w8::kQc8);
    w8::write_files(d4, false);
    auto pr = w8::problems(d4);
    expect(pr.size() == 1 && has(pr, "the config says int8 experts (w8r1) but the expert tensors are int4"), "w8 refusal: an int8 config on int4 files (" + joined(pr, 2) + ")");
    // the expert store's own check (the server runs no validate()): the same mix-up named before any read or pack
    {
      const auto ck4 = m::Checkpoint::open(d4.string());
      const std::string why = q38::check_expert_files(ck4, q38::ExpertFormat::w8r1);
      expect(why.find("the config says int8 experts (w8r1) but the expert tensors are int4") != std::string::npos,
             "w8 refusal: the expert store's file check names an int8 config on int4 files (" + why + ")");
      expect(q38::check_expert_files(ck4, q38::ExpertFormat::w4g128).empty(), "w8: the file check passes int4 files under an int4 config");
    }
    w8::write_config(d4, w8::kQc4);
    w8::write_files(d4, true);
    pr = w8::problems(d4);
    expect(pr.size() == 1 && has(pr, "the config says int4 experts (w4g128) but the expert tensors are int8"), "w8 refusal: an int4 config on int8 files (" + joined(pr, 2) + ")");
    {
      const auto ck8 = m::Checkpoint::open(d4.string());
      const std::string why = q38::check_expert_files(ck8, q38::ExpertFormat::w4g128);
      expect(why.find("the config says int4 experts (w4g128) but the expert tensors are int8") != std::string::npos,
             "w8 refusal: the expert store's file check names an int4 config on int8 files (" + why + ")");
    }
    // an int4 bake with one layer's file claiming int8 rows in its metadata
    w8::write_files(d4, false, 5, R"(,"xenithium_expert_format":"w8r1")");
    pr = w8::problems(d4);
    expect(has(pr, "experts-L05.safetensors: its metadata names expert format 'w8r1', the config int4"),
           "w8 refusal: an int4 bake with a layer file naming w8r1 (" + joined(pr, 2) + ")");
    fs::remove_all(d4);
  }
  fs::remove_all(d);
}

// ---- the engram (PLE) layout ----------------------------------------------------------------------------------------------
void ple_layout() {
  const q38::Config c = q38::Config::parse(m::ModelConfig::load(data_dir()));
  const auto L = k::PleLayout::derive(c.vocab, c.ngram, c.heads_per_ngram, c.ngram_vocab_base, c.ple_seed, 0, c.ple_divisor, c.eos[0]);
  const std::vector<int64_t> primes = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                       10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  expect(L.heads == 16 && L.size == primes, "PLE: the 16 heads' sizes are the 16 primes after 10,000,000");
  expect(L.rows == 160003086 && L.padded_rows == 160003584 && L.padded_rows == 128LL * 1250028,
         "PLE: 160,003,086 rows padded to 160,003,584 = the checkpoint's 128 shards x 1,250,028");
  // the hash multipliers depend on the seed, the vocabulary and the layer index only: Qwen3.8's (same vocab, seed 1234)
  const auto L38 = k::PleLayout::derive(c.vocab, c.ngram, c.heads_per_ngram, 20000000, c.ple_seed, 0, 128, c.eos[0]);
  expect(L.mult == L38.mult, "PLE: the n-gram hash multipliers equal Qwen3.8's (seed 1234, vocab 248,320)");
}

// ---- QAT NVFP4 K / V --------------------------------------------------------------------------------------------------------
void nvfp4() {
  // vLLM's test_qsa_nvfp4_paged_cache_matches_reference tie vector (scale 1): ties go to the even code, signed zeros keep
  // their sign bit
  const float x[16] = {6.f, 0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f, -0.f, -std::ldexp(1.f, -14), -0.25f, -6.f, 0.f, 0.f, 0.f, 0.f};
  uint8_t codes[8], sc[1];
  k::qsa_ref_nvfp4(x, 16, codes, sc);
  const uint8_t want[8] = {0x07, 0x22, 0x44, 0x66, 0x88, 0xF8, 0x00, 0x00};
  expect(sc[0] == 0x38 && std::memcmp(codes, want, 8) == 0, "nvfp4: vLLM's tie vector: scale 1.0 (0x38), codes 07 22 44 66 88 F8 00 00");
  // a non-finite group as vLLM stores it: scale byte 0x7F (NaN), codes against the clamped scale 448 (inf -> 7, -inf
  // -> 15, NaN -> 0, 1 -> 0), and every dequantised value NaN
  {
    const float inf = std::numeric_limits<float>::infinity();
    const float y[16] = {inf, 1.f, std::nanf(""), -inf, 3000.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint8_t yc[8], ys[1];
    float yd[16];
    k::qsa_ref_nvfp4(y, 16, yc, ys);
    k::qsa_ref_nvfp4_dequant(yc, ys, 16, yd);
    bool all_nan = true;
    for (float v : yd) all_nan &= std::isnan(v);
    expect(ys[0] == 0x7F && yc[0] == 0x07 && yc[1] == 0xF0 && yc[2] == 0x07 && yc[3] == 0 && all_nan,
           "nvfp4: a NaN / inf group: scale 0x7F, vLLM's codes against 448 (07 F0 07 00), dequantised NaN");
  }
  // every finite positive E4M3 value encodes to itself
  bool ok = true;
  for (int b = 1; b < 0x7F; ++b) ok &= k::qsa_e4m3_bits(k::qsa_e4m3_value(static_cast<uint8_t>(b))) == b;
  expect(ok, "nvfp4: e4m3 encode(decode(b)) == b for every positive finite code");
  // RNE at the midpoints: 1 + 1/16 (between 1 and 1.125) -> 1 (even), 1 + 3/16 -> 1.25 (even mantissa 2); subnormal 1.5 x 2^-9 -> 2 x 2^-9
  expect(k::qsa_e4m3_value(k::qsa_e4m3_bits(1.0625f)) == 1.f && k::qsa_e4m3_value(k::qsa_e4m3_bits(1.1875f)) == 1.25f &&
             k::qsa_e4m3_value(k::qsa_e4m3_bits(1.5f * std::ldexp(1.f, -9))) == std::ldexp(2.f, -9),
         "nvfp4: e4m3 rounds to nearest even (normals and subnormals)");
  // random rows: every round-trip value is a bf16 value, within half a step of the input, and a second round trip is the
  // identity (amplitudes whose scales are E4M3 normals: a subnormal scale's coarser rounding can move a group's scale)
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  bool exact = true, near = true, idem = true;
  for (int r = 0; r < 200; ++r) {
    std::vector<float> v(256), q(256), q2(256);
    const float amp = std::ldexp(1.f, static_cast<int>(rng() % 11) - 2);
    for (auto &e : v) e = k::bf16_value(k::bf16_bits(nd(rng) * amp));
    k::qsa_ref_fp4_roundtrip(v.data(), 256, q.data());
    k::qsa_ref_fp4_roundtrip(q.data(), 256, q2.data());
    for (int g = 0; g < 16; ++g) {
      float am = 0.f;
      for (int i = 0; i < 16; ++i) am = std::max(am, std::fabs(v[g * 16 + i]));
      const float s = k::qsa_e4m3_value(k::qsa_e4m3_bits(std::min(448.f, std::max(std::ldexp(1.f, -9), am / 6.f))));
      for (int i = 0; i < 16; ++i) {
        const float a = v[g * 16 + i], b = q[g * 16 + i];
        exact &= k::bf16_value(k::bf16_bits(b)) == b;
        // the largest gap of the E2M1 grid is 2 (4 -> 6); values above 6 s clamp to 6 s (amax / 6 rounds to s)
        near &= std::fabs(a - b) <= s * 1.0f + 1e-30f || std::fabs(a) > 6.f * s;
      }
    }
    idem &= q == q2;
  }
  expect(exact && near && idem, "nvfp4: round-trip values are exact bf16, within the grid's half gap, and a fixed point");
}

// ---- the resident PLE table --------------------------------------------------------------------------------------------------
void resident_rows() {
  const fs::path d = temp_dir("rows");
  constexpr size_t kRowBytes = 132;  // one int8 PLE row (128 codes + an fp32 scale)
  constexpr int64_t kRows = 3000;
  auto byte_of = [](int64_t row, size_t b) { return static_cast<uint8_t>(row * 13 + static_cast<int64_t>(b) * 7); };
  // two segments in two files at offsets, as the shards sit in safetensors files
  std::vector<xenithium::model::RowReader::Segment> segs;
  for (int f = 0; f < 2; ++f) {
    const int64_t first = f == 0 ? 0 : 1800, rows = f == 0 ? 1800 : kRows - 1800;
    const uint64_t off = 4096 + 17 * f;
    std::vector<uint8_t> data(off + static_cast<size_t>(rows) * kRowBytes, 0xEE);
    for (int64_t r = 0; r < rows; ++r)
      for (size_t b = 0; b < kRowBytes; ++b) data[off + static_cast<size_t>(r) * kRowBytes + b] = byte_of(first + r, b);
    const fs::path p = d / ("rows" + std::to_string(f) + ".bin");
    std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    segs.push_back({p.string(), off, rows});
  }
  xenithium::model::RowReader rd(segs, kRowBytes, 8), res(segs, kRowBytes, 8);
  const size_t held = res.make_resident(0, 4);
  std::mt19937 rng(9);
  int bad = 0;
  for (int g = 0; g < 500; ++g) {
    const size_t n = 1 + rng() % 48;
    std::vector<int64_t> ids(n);
    for (auto &id : ids) id = static_cast<int64_t>(rng() % kRows);
    std::vector<uint8_t> a(n * kRowBytes, 1), b(n * kRowBytes, 2);
    rd.gather(ids.data(), n, a.data());
    res.gather(ids.data(), n, b.data());
    bad += a != b;
    for (size_t i = 0; i < n; ++i)
      for (size_t c = 0; c < kRowBytes; ++c) bad += b[i * kRowBytes + c] != byte_of(ids[i], c);
  }
  expect(res.resident() && held == kRows * kRowBytes && bad == 0,
         "resident PLE rows: the whole table in host memory, 500 gathers == the pread gathers byte for byte");
  {
    // mlock: succeeds when RLIMIT_MEMLOCK permits; falls back cleanly to unlocked when RLIMIT_MEMLOCK is 0.
    rlimit orig{};
    if (::getrlimit(RLIMIT_MEMLOCK, &orig) == 0) {
      if (orig.rlim_cur == RLIM_INFINITY || orig.rlim_cur >= held + (size_t{1} << 20))
        expect(res.locked() && res.lock_errno() == 0, "resident PLE rows: mlock succeeds when RLIMIT_MEMLOCK permits");
      if (::geteuid() != 0) {
        rlimit low = orig;
        low.rlim_cur = 0;
        if (::setrlimit(RLIMIT_MEMLOCK, &low) == 0) {
          xenithium::model::RowReader rlow(segs, kRowBytes, 4);
          const size_t hlow = rlow.make_resident(0, 4);
          (void)::setrlimit(RLIMIT_MEMLOCK, &orig);
          const int64_t probe_ids[4] = {0, 1799, 1800, kRows - 1};
          std::vector<uint8_t> a(4 * kRowBytes, 1), b(4 * kRowBytes, 2);
          rd.gather(probe_ids, 4, a.data());
          rlow.gather(probe_ids, 4, b.data());
          expect(rlow.resident() && hlow == held && !rlow.locked() && rlow.lock_errno() != 0 && a == b,
                 "resident PLE rows: low RLIMIT_MEMLOCK warns/falls back to unlocked resident memory without throwing (errno=" +
                     std::to_string(rlow.lock_errno()) + ")");
        }
      }
    }
  }
  bool threw = false;
  try {
    const int64_t past = kRows;
    uint8_t o[kRowBytes];
    res.gather(&past, 1, o);
  } catch (const std::exception &) {
    threw = true;
  }
  bool refused = false;
  try {
    xenithium::model::RowReader r2(segs, kRowBytes, 1);
    (void)r2.make_resident(uint64_t{1} << 62, 1);  // a reserve no host has
  } catch (const std::exception &) {
    refused = true;
  }
  expect(threw && refused, "resident PLE rows: an id past the table throws; too little MemAvailable is refused before allocating");
  fs::remove_all(d);
}

// ---- the KV pool's auto size --------------------------------------------------------------------------------------------------
void pool_auto() {
  namespace sv = xenithium::serve;
  expect(sv::shared_pool_auto(16, 1048576, 1048576) == 1048576 && sv::shared_pool_auto(4, 262144, 1048576) == 1048576 &&
             sv::shared_pool_auto(1, 1048576, 1048576) == 1048576,
         "KV pool auto at Qwen4's 1M trained positions: 4 contexts of at most 262,144 and one whole context (1,048,576 tokens, not 4M)");
  expect(sv::shared_pool_auto(4, 262144, 262144) == 1048576 && sv::shared_pool_auto(16, 524288, 262144) == 1048576 &&
             sv::shared_pool_auto(2, 131072, 262144) == 262144,
         "KV pool auto for Qwen3.8 (262,144 trained) unchanged");
}

}  // namespace

int main() {
  try {
    config();
    bf16_source();
    baked();
    baked_w8();
    ple_layout();
    nvfp4();
    resident_rows();
    pool_auto();
    // Qwen4 zero-flag DFlash-2 defaults (feat_tap=1, cut=0.0) with strict explicit override & non-Qwen4 isolation
    expect(q38::resolve_dflash_feat_tap(true, true, 0, false) == 1, "qwen4 + dflash zero-flag defaults feat_tap=1");
    expect(q38::resolve_dflash_cut(true, true, 0.02, false) == 0.0, "qwen4 + dflash zero-flag defaults cut=0.0");
    expect(q38::resolve_dflash_feat_tap(true, true, 0, true) == 0, "qwen4 + dflash explicit feat_tap=0 wins");
    expect(std::fabs(q38::resolve_dflash_cut(true, true, 0.05, true) - 0.05) < 1e-9, "qwen4 + dflash explicit cut=0.05 wins");
    expect(q38::resolve_dflash_feat_tap(false, true, 0, false) == 0, "qwen38 Flash-Next keeps feat_tap=0");
    expect(std::fabs(q38::resolve_dflash_cut(false, true, 0.02, false) - 0.02) < 1e-9, "qwen38 Flash-Next keeps cut=0.02");
    expect(q38::resolve_dflash_feat_tap(true, false, 0, false) == 0, "qwen4 MTP-only keeps feat_tap=0");
    expect(std::fabs(q38::resolve_dflash_cut(true, false, 0.02, false) - 0.02) < 1e-9, "qwen4 MTP-only keeps cut=0.02");
  } catch (const std::exception &e) {
    expect(false, std::string("exception: ") + e.what());
  }
  std::printf("qwen4-host: %d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
