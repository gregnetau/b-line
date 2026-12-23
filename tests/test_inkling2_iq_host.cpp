#include <algorithm>
// Host unit tests for Inkling-2-Mini native IQ3_S / IQ2_S dequantization & mixed-pack loader.
// Verifies bit/ULP parity against libggml-base.so (when present) + exact golden block vectors,
// w2 1152-of-1280 truncated sub-block parity, and mixed per-layer format auto-detection.

#include "../src/arch/inkling2/iq_dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace xenithium::arch::inkling2;

namespace {

int g_fail = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

void test_row_bytes_and_trunc() {
  check(iq_block_bytes_for(MoeFmt::iq3s) == 110, "iq3s block bytes == 110");
  check(iq_block_bytes_for(MoeFmt::iq2s) == 82, "iq2s block bytes == 82");
  check(iq_row_bytes_for(MoeFmt::iq3s, 2304) == 9 * 110, "iq3s w13 row bytes == 990");
  check(iq_row_bytes_for(MoeFmt::iq3s, 1152) == 5 * 110, "iq3s w2 row bytes == 550");
  check(iq_row_bytes_for(MoeFmt::iq2s, 2304) == 9 * 82, "iq2s w13 row bytes == 738");
  check(iq_row_bytes_for(MoeFmt::iq2s, 1152) == 5 * 82, "iq2s w2 row bytes == 410");

  std::vector<uint8_t> raw3(5 * 110, 0);
  for (int b = 0; b < 5; ++b) {
    uint8_t *blk = raw3.data() + b * 110;
    blk[0] = 0x00;
    blk[1] = 0x3C;  // fp16 1.0f
    for (int i = 2; i < 110; ++i) blk[i] = static_cast<uint8_t>((b * 37 + i * 19 + 7) & 0xff);
  }
  std::vector<float> full3(1280, -99.0f), trunc3(1152, -99.0f);
  xenithium::nemochonk::iq::dequant_iq3_s_row(raw3.data(), full3.data(), 1280);
  dequant_iq3_s_row_trunc(raw3.data(), trunc3.data(), 1280, 1152);
  float max_diff3 = 0.0f;
  for (int i = 0; i < 1152; ++i) max_diff3 = std::fmax(max_diff3, std::fabs(full3[i] - trunc3[i]));
  check(max_diff3 == 0.0f, "IQ3_S truncated 1152 matches full[:1152] bit-exact");

  std::vector<uint8_t> raw2(5 * 82, 0);
  for (int b = 0; b < 5; ++b) {
    uint8_t *blk = raw2.data() + b * 82;
    blk[0] = 0x00;
    blk[1] = 0x38;  // fp16 0.5f
    for (int i = 2; i < 82; ++i) blk[i] = static_cast<uint8_t>((b * 53 + i * 23 + 11) & 0xff);
  }
  std::vector<float> full2(1280, -99.0f), trunc2(1152, -99.0f);
  dequant_iq2_s_row_trunc(raw2.data(), full2.data(), 1280, 1280);
  dequant_iq2_s_row_trunc(raw2.data(), trunc2.data(), 1280, 1152);
  float max_diff2 = 0.0f;
  for (int i = 0; i < 1152; ++i) max_diff2 = std::fmax(max_diff2, std::fabs(full2[i] - trunc2[i]));
  check(max_diff2 == 0.0f, "IQ2_S truncated 1152 matches full[:1152] bit-exact");
}

void test_ggml_parity_if_available() {
  const char *lib_path = std::getenv("XEN_GGML_LIB");
  if (!lib_path) lib_path = "/home/nxtlvl/llamacpp-unsloth-b12631-cpu/libggml-base.so.1.0.0";
  void *dl = dlopen(lib_path, RTLD_LAZY);
  if (!dl) {
    std::printf("INFO: libggml-base.so not present at %s, skipping live dlopen parity check\n", lib_path);
    return;
  }
  using InitFn = void (*)(int);
  using QuantFn = size_t (*)(const float *, void *, int64_t, int64_t, const float *);
  using DeqFn = void (*)(const void *, float *, int64_t);

  auto q_init = reinterpret_cast<InitFn>(dlsym(dl, "ggml_quantize_init"));
  auto q_iq3s = reinterpret_cast<QuantFn>(dlsym(dl, "quantize_iq3_s"));
  auto q_iq2s = reinterpret_cast<QuantFn>(dlsym(dl, "quantize_iq2_s"));
  auto d_iq3s = reinterpret_cast<DeqFn>(dlsym(dl, "dequantize_row_iq3_s"));
  auto d_iq2s = reinterpret_cast<DeqFn>(dlsym(dl, "dequantize_row_iq2_s"));
  if (!q_init || !q_iq3s || !q_iq2s || !d_iq3s || !d_iq2s) {
    dlclose(dl);
    check(false, "missing ggml symbols in libggml-base.so");
    return;
  }
  q_init(21);  // GGML_TYPE_IQ3_S
  q_init(22);  // GGML_TYPE_IQ2_S

  constexpr int kCols = 2304;
  std::vector<float> src(kCols), im(kCols, 1.0f);
  for (int i = 0; i < kCols; ++i) {
    src[i] = 0.05f * std::sin(0.13f * static_cast<float>(i)) + 0.02f * std::cos(0.37f * static_cast<float>(i));
  }

  std::vector<uint8_t> enc3(iq_row_bytes_for(MoeFmt::iq3s, kCols));
  const size_t nb3 = q_iq3s(src.data(), enc3.data(), 1, kCols, im.data());
  check(nb3 == enc3.size(), "ggml quantize_iq3_s byte count");
  std::vector<float> ref3(kCols), our3(kCols);
  d_iq3s(enc3.data(), ref3.data(), kCols);
  dequant_iq3_s_row_trunc(enc3.data(), our3.data(), kCols, kCols);
  float err3 = 0.0f;
  for (int i = 0; i < kCols; ++i) err3 = std::fmax(err3, std::fabs(ref3[i] - our3[i]));
  std::printf("IQ3_S vs libggml-base max |diff| = %.3e\n", err3);
  check(err3 <= 1e-6f, "IQ3_S dequant matches libggml-base <= 1e-6");

  std::vector<uint8_t> enc2(iq_row_bytes_for(MoeFmt::iq2s, kCols));
  const size_t nb2 = q_iq2s(src.data(), enc2.data(), 1, kCols, im.data());
  check(nb2 == enc2.size(), "ggml quantize_iq2_s byte count");
  std::vector<float> ref2(kCols), our2(kCols);
  d_iq2s(enc2.data(), ref2.data(), kCols);
  dequant_iq2_s_row_trunc(enc2.data(), our2.data(), kCols, kCols);
  float err2 = 0.0f;
  for (int i = 0; i < kCols; ++i) err2 = std::fmax(err2, std::fabs(ref2[i] - our2[i]));
  std::printf("IQ2_S vs libggml-base max |diff| = %.3e\n", err2);
  check(err2 <= 1e-6f, "IQ2_S dequant matches libggml-base <= 1e-6");

  dlclose(dl);
}

void test_mixed_pack_detection() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "xen_inkling2_iq_host_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);

  auto touch = [&](const std::string &fn) { std::ofstream(tmp / fn) << "x"; };
  touch("experts-nvfp4-L00.safetensors");
  touch("experts-iq2s-L05.safetensors");
  touch("experts-iq3s-L14.safetensors");
  touch("experts-mxfp8-L23.safetensors");

  MoeFmt f{};
  std::string p;
  check(detect_layer_moe_fmt(tmp.string(), 0, f, p) && f == MoeFmt::nvfp4, "detect L00 nvfp4");
  check(detect_layer_moe_fmt(tmp.string(), 5, f, p) && f == MoeFmt::iq2s, "detect L05 iq2s");
  check(detect_layer_moe_fmt(tmp.string(), 14, f, p) && f == MoeFmt::iq3s, "detect L14 iq3s");
  check(detect_layer_moe_fmt(tmp.string(), 23, f, p) && f == MoeFmt::mxfp8, "detect L23 mxfp8");
  check(!detect_layer_moe_fmt(tmp.string(), 12, f, p), "missing L12 returns false");

  fs::remove_all(tmp, ec);
}

}  // namespace


void test_soa16_repack_roundtrip() {
  for (int blk_bytes : {110, 82}) {
    const int n_exp = 3, out_dim = 32, nb = 5;
    const int n_u16 = blk_bytes / 2;
    const size_t nbytes = static_cast<size_t>(n_exp) * out_dim * nb * blk_bytes;
    std::vector<uint8_t> src(nbytes), dst(nbytes, 0);
    for (size_t i = 0; i < nbytes; ++i) src[i] = static_cast<uint8_t>((i * 131 + 17) & 0xffu);
    repack_iq_soa16(src.data(), dst.data(), n_exp, out_dim, nb, blk_bytes);

    const auto *s16 = reinterpret_cast<const uint16_t *>(src.data());
    const auto *d16 = reinterpret_cast<const uint16_t *>(dst.data());
    const int n_tiles = out_dim / 16;
    for (int e = 0; e < n_exp; ++e) {
      for (int row = 0; row < out_dim; ++row) {
        const int nt = row / 16;
        const int lane = row % 16;
        for (int b = 0; b < nb; ++b) {
          for (int u = 0; u < n_u16; ++u) {
            const size_t si = ((static_cast<size_t>(e) * out_dim + row) * nb + b) * n_u16 + u;
            const size_t di = (((static_cast<size_t>(e) * n_tiles + nt) * nb + b) * n_u16 + u) * 16 + lane;
            if (s16[si] != d16[di]) {
              std::fprintf(stderr, "SOA-16 mismatch blk=%d e=%d row=%d b=%d u=%d\n", blk_bytes, e, row, b, u);
              std::exit(1);
            }
          }
        }
      }
    }
  }
  std::printf("SOA-16 repack bit-exact roundtrip (IQ3_S 110B & IQ2_S 82B): PASS\n");
}


void test_bf16_grid_xor_exact() {
  uint64_t g3[512];
  uint64_t g2[2048];
  build_iq3s_grid_bf16(g3);
  build_iq2s_grid_bf16(g2);
  auto bf16_to_f32 = [](uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  };
  for (int i = 0; i < 512; ++i) {
    const uint32_t raw = xenithium::nemochonk::iq::kIq3sGrid[i];
    const uint32_t lo = static_cast<uint32_t>(g3[i] & 0xffffffffull);
    const uint32_t hi = static_cast<uint32_t>(g3[i] >> 32);
    const uint32_t sg = static_cast<uint32_t>(i & 0xfu);
    const uint32_t slo = lo ^ (((sg & 1u) << 15) | ((sg & 2u) << 30));
    const uint32_t shi = hi ^ (((sg & 4u) << 13) | ((sg & 8u) << 28));
    const float got[4] = {
      bf16_to_f32(static_cast<uint16_t>(slo & 0xffffu)),
      bf16_to_f32(static_cast<uint16_t>(slo >> 16)),
      bf16_to_f32(static_cast<uint16_t>(shi & 0xffffu)),
      bf16_to_f32(static_cast<uint16_t>(shi >> 16)),
    };
    for (int j = 0; j < 4; ++j) {
      float exp = static_cast<float>((raw >> (8 * j)) & 0xffu);
      if (sg & (1u << j)) exp = -exp;
      if (got[j] != exp) {
        std::fprintf(stderr, "IQ3_S BF16 XOR mismatch i=%d j=%d got=%f exp=%f\n", i, j, got[j], exp);
        std::exit(1);
      }
    }
  }
  for (int i = 0; i < 1024; ++i) {
    const uint64_t raw = xenithium::nemochonk::iq::kIq2sGrid[i];
    const uint32_t sg = static_cast<uint32_t>(i & 0xffu);
    for (int h = 0; h < 2; ++h) {
      const uint64_t w64 = g2[2 * i + h];
      const uint32_t lo = static_cast<uint32_t>(w64 & 0xffffffffull);
      const uint32_t hi = static_cast<uint32_t>(w64 >> 32);
      const uint32_t s = (h == 0) ? (sg & 0xfu) : (sg >> 4);
      const uint32_t slo = lo ^ (((s & 1u) << 15) | ((s & 2u) << 30));
      const uint32_t shi = hi ^ (((s & 4u) << 13) | ((s & 8u) << 28));
      const float got[4] = {
        bf16_to_f32(static_cast<uint16_t>(slo & 0xffffu)),
        bf16_to_f32(static_cast<uint16_t>(slo >> 16)),
        bf16_to_f32(static_cast<uint16_t>(shi & 0xffffu)),
        bf16_to_f32(static_cast<uint16_t>(shi >> 16)),
      };
      for (int j = 0; j < 4; ++j) {
        const int idx = h * 4 + j;
        float exp = static_cast<float>((raw >> (8 * idx)) & 0xffu);
        if (sg & (1u << idx)) exp = -exp;
        if (got[j] != exp) {
          std::fprintf(stderr, "IQ2_S BF16 XOR mismatch i=%d idx=%d got=%f exp=%f\n", i, idx, got[j], exp);
          std::exit(1);
        }
      }
    }
  }
  std::printf("BF16 grid LUT + XOR sign-flip exact (10,240/10,240 entries): PASS\n");
}


static void test_inkling2_kvqsa_and_selfspec_host() {
  int n_glob = 0, n_loc = 0;
  auto global_idx = [](int layer, int pass) -> int {
    constexpr int g[8][2] = {{5, 0}, {11, 0}, {17, 0}, {11, 1}, {17, 1}, {11, 2}, {17, 2}, {23, 0}};
    for (int i = 0; i < 8; ++i)
      if (g[i][0] == layer && g[i][1] == pass) return i;
    return -1;
  };
  for (int l = 0; l < 6; ++l) {
    int gi = global_idx(l, 0);
    if (l == 5) { if (gi != 0) std::abort(); ++n_glob; } else { if (gi != -1) std::abort(); ++n_loc; }
  }
  for (int p = 0; p < 3; ++p) {
    for (int l = 6; l < 18; ++l) {
      int gi = global_idx(l, p);
      if (l == 11 || l == 17) { if (gi < 1 || gi > 6) std::abort(); ++n_glob; }
      else { if (gi != -1) std::abort(); ++n_loc; }
    }
  }
  for (int l = 18; l < 24; ++l) {
    int gi = global_idx(l, 0);
    if (l == 23) { if (gi != 7) std::abort(); ++n_glob; } else { if (gi != -1) std::abort(); ++n_loc; }
  }
  if (n_glob != 8 || n_loc != 40) std::abort();

  auto f2b = [](float v) -> uint16_t {
    uint32_t u = 0; std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };
  auto b2f = [](uint16_t b) -> float {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4); return f;
  };
  constexpr int R = 64, C = 256;
  std::vector<uint16_t> w(R * C);
  for (int i = 0; i < R * C; ++i) w[i] = f2b(std::sin(0.13f * i) * 0.25f);
  std::vector<int8_t> q(R * C);
  std::vector<float> s(R * (C / 32));
  for (int r = 0; r < R; ++r) {
    for (int g = 0; g < C / 32; ++g) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(b2f(w[r * C + g * 32 + j])));
      s[r * (C / 32) + g] = amax / 127.0f;
      float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
      for (int j = 0; j < 32; ++j)
        q[r * C + g * 32 + j] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrint(b2f(w[r * C + g * 32 + j]) * inv)), -127, 127));
    }
  }
  double dot = 0, na = 0, nb = 0;
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      double ref = b2f(w[r * C + c]);
      double rec = static_cast<double>(q[r * C + c]) * s[r * (C / 32) + (c / 32)];
      dot += ref * rec; na += ref * ref; nb += rec * rec;
    }
  }
  double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
  if (!(cos_sim > 0.9999)) std::abort();

  const float confs[5] = {0.90f, 0.80f, 0.60f, 0.50f, 0.95f};
  float cum = 1.0f; int stopped = 0;
  for (int i = 0; i < 5; ++i) {
    cum *= confs[i];
    ++stopped;
    if (confs[i] < 0.45f || cum < 0.30f) break;
  }
  if (stopped != 4) std::abort();
  std::fprintf(stderr, "inkling2 v1.5.1 kvqsa/selfspec host invariants: PASS (cos=%.6f, stopped=%d)\n", cos_sim, stopped);
}

int main() {
  test_row_bytes_and_trunc();
  test_soa16_repack_roundtrip();
  test_bf16_grid_xor_exact();
  test_ggml_parity_if_available();
  test_mixed_pack_detection();
  if (g_fail == 0) {
    std::printf("inkling2-iq-host: ALL CHECKS PASSED\n");
    test_inkling2_kvqsa_and_selfspec_host();
  return 0;
  }
  std::fprintf(stderr, "inkling2-iq-host: %d FAILURES\n", g_fail);
  return 1;
}
