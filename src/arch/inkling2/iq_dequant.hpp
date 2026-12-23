#pragma once
// Native IQ3_S (110 B/256) & IQ2_S (82 B/256) host dequantizers, SOA-16 tile repacker,
// and per-layer pack format detection for B-Line Mini (Inkling-2-Mini) Tier 2 & Tier 3 packs.
// Reuses the proven GGML lookup tables in src/arch/nemochonk/iq_grids.hpp.

#include "../nemochonk/iq_grids.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

namespace xenithium::arch::inkling2 {

enum class MoeFmt : uint8_t {
  nvfp4 = 0,
  mxfp8 = 1,
  iq3s = 2,
  iq2s = 3,
};

inline size_t iq_block_bytes_for(MoeFmt fmt) {
  if (fmt == MoeFmt::iq3s) return 110;
  if (fmt == MoeFmt::iq2s) return 82;
  return 0;
}

inline size_t iq_row_bytes_for(MoeFmt fmt, int cols) {
  if (cols <= 0) return 0;
  const size_t nb = static_cast<size_t>((cols + 255) / 256);
  return nb * iq_block_bytes_for(fmt);
}

inline uint16_t read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

// Lossless in-memory SOA-16 tile repack (+0 bytes VRAM, 32-byte aligned per 16-lane slice):
// Input  [n_exp, out_dim, nb, blk_bytes] (row-major GGML IQ3_S / IQ2_S blocks; out_dim % 16 == 0, blk_bytes % 2 == 0).
// Output [n_exp, out_dim/16, nb, blk_bytes/2, 16] uint16_t so 16-row ESIMD tiles read contiguous 32B/64B/128B blocks
// with zero scattered weight gathers.
inline void repack_iq_soa16(const uint8_t *src, uint8_t *dst,
                            int n_exp, int out_dim, int nb, int blk_bytes) {
  if (!src || !dst || n_exp <= 0 || out_dim <= 0 || nb <= 0 || blk_bytes <= 0 ||
      (out_dim % 16) != 0 || (blk_bytes % 2) != 0) {
    return;
  }
  const int n_tiles = out_dim / 16;
  const int n_u16 = blk_bytes / 2;
  const size_t src_row_u16 = static_cast<size_t>(nb) * n_u16;
  const size_t src_exp_u16 = static_cast<size_t>(out_dim) * src_row_u16;
  const size_t dst_sb_u16 = static_cast<size_t>(n_u16) * 16;
  const size_t dst_tile_u16 = static_cast<size_t>(nb) * dst_sb_u16;
  const size_t dst_exp_u16 = static_cast<size_t>(n_tiles) * dst_tile_u16;
  const auto *s16 = reinterpret_cast<const uint16_t *>(src);
  auto *d16 = reinterpret_cast<uint16_t *>(dst);

#pragma omp parallel for schedule(static)
  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *se = s16 + static_cast<size_t>(e) * src_exp_u16;
    uint16_t *de = d16 + static_cast<size_t>(e) * dst_exp_u16;
    for (int nt = 0; nt < n_tiles; ++nt) {
      const uint16_t *st = se + static_cast<size_t>(nt * 16) * src_row_u16;
      uint16_t *dt = de + static_cast<size_t>(nt) * dst_tile_u16;
      for (int b = 0; b < nb; ++b) {
        uint16_t *dsb = dt + static_cast<size_t>(b) * dst_sb_u16;
        for (int lane = 0; lane < 16; ++lane) {
          const uint16_t *sb = st + static_cast<size_t>(lane) * src_row_u16 + static_cast<size_t>(b) * n_u16;
          for (int u = 0; u < n_u16; ++u) {
            dsb[u * 16 + lane] = sb[u];
          }
        }
      }
    }
  }
}

// Exact GGML IQ3_S row dequantizer (110 B / 256 weights) supporting truncated valid_cols (e.g. w2: 1152 of 1280).
inline void dequant_iq3_s_row_trunc(const uint8_t *src, float *dst, int padded_cols, int valid_cols) {
  if (padded_cols <= 0 || (padded_cols % 256) != 0 || valid_cols <= 0 || valid_cols > padded_cols) return;
  const int nb = padded_cols / 256;
  for (int b = 0; b < nb; ++b) {
    const int base_col = b * 256;
    if (base_col >= valid_cols) break;
    const uint8_t *blk = src + static_cast<size_t>(b) * 110;
    const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *qh = blk + 66;
    const uint8_t *signs = blk + 74;
    const uint8_t *scales = blk + 106;
    for (int ib = 0; ib < 8; ++ib) {
      const int sb_col = base_col + ib * 32;
      if (sb_col >= valid_cols) break;
      const uint8_t sc_byte = scales[ib >> 1];
      const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xfu);
      const float db = d * static_cast<float>(1u + 2u * sc_nib);
      const uint8_t qhb = qh[ib];
      const uint8_t *qs_ib = qs + ib * 8;
      const uint8_t *sg_ib = signs + ib * 4;
      for (int l = 0; l < 4; ++l) {
        const int i1 = static_cast<int>(qs_ib[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
        const int i2 = static_cast<int>(qs_ib[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
        const uint32_t g1 = xenithium::nemochonk::iq::kIq3sGrid[i1];
        const uint32_t g2 = xenithium::nemochonk::iq::kIq3sGrid[i2];
        const uint8_t sg_m = sg_ib[l];
        for (int j = 0; j < 4; ++j) {
          const int c0 = sb_col + l * 8 + j;
          const int c4 = sb_col + l * 8 + j + 4;
          const float w0 = db * static_cast<float>((g1 >> (8 * j)) & 0xffu);
          const float w4 = db * static_cast<float>((g2 >> (8 * j)) & 0xffu);
          if (c0 < valid_cols) dst[c0] = (sg_m & (1u << j)) ? -w0 : w0;
          if (c4 < valid_cols) dst[c4] = (sg_m & (1u << (j + 4))) ? -w4 : w4;
        }
      }
    }
  }
}

// Exact GGML IQ2_S row dequantizer (82 B / 256 weights) supporting truncated valid_cols (e.g. w2: 1152 of 1280).
inline void dequant_iq2_s_row_trunc(const uint8_t *src, float *dst, int padded_cols, int valid_cols) {
  if (padded_cols <= 0 || (padded_cols % 256) != 0 || valid_cols <= 0 || valid_cols > padded_cols) return;
  const int nb = padded_cols / 256;
  for (int b = 0; b < nb; ++b) {
    const int base_col = b * 256;
    if (base_col >= valid_cols) break;
    const uint8_t *blk = src + static_cast<size_t>(b) * 82;
    const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
    const uint8_t *qs = blk + 2;
    const uint8_t *signs = blk + 34;
    const uint8_t *qh = blk + 66;
    const uint8_t *scales = blk + 74;
    for (int ib = 0; ib < 8; ++ib) {
      const int sb_col = base_col + ib * 32;
      if (sb_col >= valid_cols) break;
      const uint8_t sc = scales[ib];
      const float db0 = d * (0.5f + static_cast<float>(sc & 0xfu)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
      const uint8_t qhb = qh[ib];
      const uint8_t *qs_ib = qs + ib * 4;
      const uint8_t *sg_ib = signs + ib * 4;
      for (int l = 0; l < 4; ++l) {
        const float dl = (l < 2) ? db0 : db1;
        const int gidx = static_cast<int>(qs_ib[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
        const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[gidx];
        const uint8_t sg_m = sg_ib[l];
        for (int j = 0; j < 8; ++j) {
          const int c = sb_col + l * 8 + j;
          if (c < valid_cols) {
            const float w = dl * static_cast<float>((g >> (8 * j)) & 0xffu);
            dst[c] = (sg_m & (1u << j)) ? -w : w;
          }
        }
      }
    }
  }
}

// Per-layer pack shard auto-detector supporting mixed NVFP4 / MXFP8 / IQ3_S / IQ2_S packs.
inline bool detect_layer_moe_fmt(const std::string &model_dir, int layer, MoeFmt &out_fmt, std::string &out_path) {
  struct Cand { MoeFmt fmt; const char *tag; };
  static constexpr Cand kCands[4] = {
    {MoeFmt::nvfp4, "nvfp4"},
    {MoeFmt::mxfp8, "mxfp8"},
    {MoeFmt::iq3s,  "iq3s"},
    {MoeFmt::iq2s,  "iq2s"},
  };
  char buf[64];
  for (const auto &c : kCands) {
    std::snprintf(buf, sizeof(buf), "/experts-%s-L%02d.safetensors", c.tag, layer);
    std::string p = model_dir + buf;
    std::error_code ec;
    if (std::filesystem::exists(p, ec) && !ec) {
      out_fmt = c.fmt;
      out_path = std::move(p);
      return true;
    }
  }
  return false;
}


// Exact uint8 (0..64) -> BF16 bits (every integer 0..64 is exact in BF16: 0 rounding error!).
inline uint16_t u8_to_bf16_bits(uint8_t v) {
  float f = static_cast<float>(v);
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

// Pre-convert kIq3sGrid[512] (4 uint8 -> 4 bf16 packed into 1 uint64_t = two VNNI-2 uint32 pairs, 4 KB total).
inline void build_iq3s_grid_bf16(uint64_t out[512]) {
  for (int i = 0; i < 512; ++i) {
    const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
    const uint64_t b0 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 0) & 0xffu));
    const uint64_t b1 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 8) & 0xffu));
    const uint64_t b2 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 16) & 0xffu));
    const uint64_t b3 = u8_to_bf16_bits(static_cast<uint8_t>((g >> 24) & 0xffu));
    out[i] = b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
  }
}

// Pre-convert kIq2sGrid[1024] (8 uint8 -> 8 bf16 packed into 2 uint64_t = four VNNI-2 uint32 pairs, 16 KB total).
inline void build_iq2s_grid_bf16(uint64_t out[2048]) {
  for (int i = 0; i < 1024; ++i) {
    const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * j)) & 0xffu))) << (16 * j);
      hi |= static_cast<uint64_t>(u8_to_bf16_bits(static_cast<uint8_t>((g >> (8 * (j + 4))) & 0xffu))) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

}  // namespace xenithium::arch::inkling2
