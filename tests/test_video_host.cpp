// Gate for video input on the host: the reference's frame sampling, sizing, timestamps and pixels
// (tests/data/vision/video/: goldens from the reference stack, and the ffmpeg frame
// source against the reference decoder's frames (when an ffmpeg is installed).
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/model/vision.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/video.hpp"

namespace {
namespace m = xenithium::model;
namespace u = xenithium::util;
namespace json = xenithium::json;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

m::VisionConfig config() {  // both checkpoints' processors (config.json / video_preprocessor_config.json)
  m::VisionConfig vc;
  vc.present = true;
  vc.depth = 27, vc.hidden = 1152, vc.heads = 16, vc.inter = 4304, vc.out_hidden = 2560, vc.num_pos = 2304;
  return vc;
}

void unit_cases() {
  // the reference loader: 75 frames at 25 fps, 2 fps -> 6 frames
  auto i1 = m::video_frame_indices(75, 25, 2, 4, 768);
  CHECK((i1 == std::vector<int64_t>{0, 15, 30, 44, 59, 74}), "indices 75 @ 25");
  auto i2 = m::video_frame_indices(10, 10, 2, 4, 768);  // 1 s: min 4 frames
  CHECK((i2 == std::vector<int64_t>{0, 3, 6, 9}), "indices min frames");
  auto i3 = m::video_frame_indices(3, 30, 2, 4, 768);  // fewer frames than the minimum: all of them
  CHECK((i3 == std::vector<int64_t>{0, 1, 2}), "indices short");
  auto i4 = m::video_frame_indices(30 * 3600, 30, 2, 4, 768);  // one hour: max 768
  CHECK(i4.size() == 768 && i4.front() == 0 && i4.back() == 30 * 3600 - 1, "indices max frames");
  auto i5 = m::video_frame_indices(240, 30, 60, 4, 768);  // the loader caps the rate at 30
  CHECK(i5.size() == 240, "indices fps cap 30 (%zu)", i5.size());
  auto ts = m::video_timestamps({0, 15, 30, 44, 59}, 24, 2);
  CHECK(ts.size() == 3 && m::video_timestamp_text(ts[0]) == "<0.3 seconds>" && m::video_timestamp_text(ts[2]) == "<2.5 seconds>", "timestamps odd");
  int h = 0, w = 0;
  std::string err;
  CHECK(m::video_smart_resize(6, 120, 160, 2, 32, 4096, 25165824, h, w, err) && h == 128 && w == 160, "resize small %dx%d", w, h);
  CHECK(!m::video_smart_resize(1, 120, 160, 2, 32, 4096, 25165824, h, w, err), "one frame refused");
  CHECK(m::video_smart_resize(16, 720, 1280, 2, 32, 4096, 25165824, h, w, err) && h == 704 && w == 1280, "resize 720p %dx%d", w, h);
}

// The reference's sampled frames -> our sizing + resize + patchify == its pixel_values (inverted to uint8), and the
// timestamps / token layout from its index.
void golden_cases(const std::string &dir, const std::string &tokdir) {
  const std::string idx_text = read_all(dir + "/index.json");
  if (idx_text.empty()) {
    std::printf("  video: no goldens in %s (skipped)\n", dir.c_str());
    return;
  }
  json::Value idx;
  std::string err;
  CHECK(json::parse(idx_text, idx, &err), "index.json: %s", err.c_str());
  xenithium::text::Tokenizer tok;
  const bool have_tok = !tokdir.empty() && tok.load(tokdir, err);
  const m::VisionConfig vc = config();
  const int factor = vc.patch * vc.merge;
  u::VideoTools tools;
  std::string why;
  const bool ff = u::find_video_tools("ffmpeg", tools, why);
  if (!ff) std::printf("  video: %s (decoder cases skipped)\n", why.c_str());
  for (const auto &kv : idx.obj) {
    const std::string &name = kv.first;
    const json::Value &e = kv.second;
    const int n = static_cast<int>(e.get("n")->num), H = static_cast<int>(e.get("h")->num), W = static_cast<int>(e.get("w")->num);
    const double fps = e.get("fps")->num;
    const int64_t total = static_cast<int64_t>(e.get("total")->num);
    std::vector<int64_t> want;
    for (const auto &x : e.get("indices")->arr) want.push_back(static_cast<int64_t>(x.num));
    CHECK(m::video_frame_indices(total, fps, vc.video_fps, vc.video_min_frames, vc.video_max_frames) == want, "%s: frame indices", name.c_str());
    // sizing + pixels from the reference's own frames
    int rh = 0, rw = 0;
    CHECK(m::video_smart_resize(n, H, W, vc.temporal, factor, vc.video_min_pixels, vc.video_max_pixels, rh, rw, err), "%s: resize %s", name.c_str(), err.c_str());
    const auto &grid = e.get("grid")->arr;
    const int gt = static_cast<int>(grid[0].num), gh = static_cast<int>(grid[1].num), gw = static_cast<int>(grid[2].num);
    CHECK(rh / vc.patch == gh && rw / vc.patch == gw && (n + 1) / 2 == gt, "%s: grid %dx%d vs %dx%d", name.c_str(), rh / vc.patch, rw / vc.patch, gh, gw);
    const std::string fr = read_all(dir + "/" + name + ".frames.u8");
    CHECK(fr.size() == static_cast<size_t>(n) * H * W * 3, "%s: frames file", name.c_str());
    std::vector<u::Image> rs(static_cast<size_t>(n));
    for (int f = 0; f < n; ++f) {
      u::Image im;
      im.w = W, im.h = H;
      im.rgb.assign(fr.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f) * H * W * 3), fr.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(f + 1) * H * W * 3));
      m::resize_bicubic_u8(im, rw, rh, rs[static_cast<size_t>(f)]);
    }
    const std::string pv = read_all(dir + "/" + name + ".pv.u8");
    const int pd = vc.patch_dim();
    size_t bad = 0, rows = 0;
    std::vector<uint16_t> lut(256);
    for (int v = 0; v < 256; ++v) {  // bf16 of (v - 127.5) / 127.5, as the reference's values rounded to the tower's dtype
      float x = (static_cast<float>(v) - 127.5f) / 127.5f;
      uint32_t b;
      std::memcpy(&b, &x, 4);
      lut[static_cast<size_t>(v)] = static_cast<uint16_t>((b + 0x7fff + ((b >> 16) & 1)) >> 16);
    }
    for (int t = 0; t < gt; ++t) {
      const u::Image &f0 = rs[static_cast<size_t>(2 * t)], &f1 = rs[static_cast<size_t>(std::min(2 * t + 1, n - 1))];
      m::VisionInput in;
      m::preprocess_frames(vc, f0, f1, in);
      for (int p = 0; p < in.patches_n(); ++p, ++rows)
        for (int c = 0; c < pd; ++c)
          if (in.patches[static_cast<size_t>(p) * pd + c] != lut[static_cast<uint8_t>(pv[rows * pd + c])]) ++bad;
    }
    CHECK(rows * pd == pv.size() && bad == 0, "%s: %zu of %zu pixel values differ from the reference's", name.c_str(), bad, pv.size());
    // timestamps and the token layout (the processor's ids between the outer vision markers)
    const auto ts = m::video_timestamps(want, fps, vc.temporal);
    const auto &wts = e.get("timestamps")->arr;
    bool ts_ok = ts.size() == wts.size();
    for (size_t i = 0; ts_ok && i < ts.size(); ++i) ts_ok = m::video_timestamp_text(ts[i]) == wts[i].str;
    CHECK(ts_ok, "%s: timestamps", name.c_str());
    if (have_tok) {
      std::vector<int32_t> ids = {248053};
      const int per = gh * gw / (vc.merge * vc.merge);
      for (size_t i = 0; i < ts.size(); ++i) {
        for (int32_t t : tok.encode(m::video_timestamp_text(ts[i]))) ids.push_back(t);
        ids.push_back(248053);
        for (int k = 0; k < per; ++k) ids.push_back(248057);
        ids.push_back(248054);
      }
      ids.push_back(248054);
      std::vector<int32_t> ref;
      for (const auto &x : e.get("ids")->arr) ref.push_back(static_cast<int32_t>(x.num));
      CHECK(ids == ref, "%s: token layout (%zu vs %zu ids)", name.c_str(), ids.size(), ref.size());
    }
    // our frame source vs the reference decoder's frames
    if (ff) {
      const std::string bytes = read_all(dir + "/../vid/" + name);
      if (bytes.empty()) continue;
      u::VideoInfo vi;
      CHECK(u::probe_video(bytes, tools, 30, vi, err), "%s: probe %s", name.c_str(), err.c_str());
      CHECK(vi.total_frames == total && std::fabs(vi.fps - fps) < 1e-9, "%s: probe %lld frames @ %.3f vs %lld @ %.3f", name.c_str(),
            static_cast<long long>(vi.total_frames), vi.fps, static_cast<long long>(total), fps);
      size_t got = 0;
      double sum = 0;
      int maxd = 0, dims_bad = 0;
      size_t cnt = 0;
      CHECK(u::decode_video_frames(bytes, tools, want, 60,
                                   [&](size_t k, u::Image &&im) {
                                     if (im.w != W || im.h != H) {
                                       ++dims_bad;
                                       return true;
                                     }
                                     const uint8_t *ref = reinterpret_cast<const uint8_t *>(fr.data()) + k * static_cast<size_t>(H) * W * 3;
                                     for (size_t i = 0; i < im.rgb.size(); ++i) {
                                       const int d = std::abs(static_cast<int>(im.rgb[i]) - ref[i]);
                                       maxd = std::max(maxd, d);
                                       sum += d;
                                     }
                                     cnt += im.rgb.size();
                                     return true;
                                   },
                                   got, err),
            "%s: decode %s", name.c_str(), err.c_str());
      std::printf("  %s: %zu / %d frames decoded (%dx%d), vs the reference decoder: max |d| %d, mean |d| %.4f\n", name.c_str(), got, n, W, H, maxd,
                  cnt ? sum / static_cast<double>(cnt) : 0.0);
      CHECK(got == static_cast<size_t>(n) && dims_bad == 0, "%s: %zu frames, %d of another size", name.c_str(), got, dims_bad);
    }
  }
}

// A long clip's frame set in one decode: the sampler takes up to 768 frames per video, more than ffmpeg parses as one
// flat select sum (~100 terms), so the decoder must deliver all of them. The clip is made here by the found ffmpeg.
void long_video_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  long video: %s (skipped)\n", why.c_str());
    return;
  }
  constexpr int kFrames = 800, kMostSampled = 768;  // kMostSampled: video_max_frames
  const std::string clip = (std::filesystem::temp_directory_path() / ("xen-long-video-" + std::to_string(::getpid()) + ".mp4")).string();
  const std::string cmd = "'" + tools.ffmpeg + "' -nostdin -loglevel error -y -f lavfi -i testsrc2=size=32x32:rate=25:duration=" +
                          std::to_string(kFrames / 25) + " -c:v mpeg4 -q:v 5 '" + clip + "'";
  const int rc = std::system(cmd.c_str());
  const std::string bytes = read_all(clip);
  std::filesystem::remove(clip);
  CHECK(rc == 0 && !bytes.empty(), "long video: ffmpeg made the %d-frame clip (exit %d)", kFrames, rc);
  if (bytes.empty()) return;
  std::vector<int64_t> want;  // evenly spread over the clip, as the sampler spreads them
  for (int i = 0; i < kMostSampled; ++i) want.push_back(static_cast<int64_t>(i) * (kFrames - 1) / (kMostSampled - 1));
  size_t got = 0;
  int dims_bad = 0;
  std::string err;
  const bool ok = u::decode_video_frames(bytes, tools, want, 60,
                                         [&](size_t, u::Image &&im) {
                                           dims_bad += im.w != 32 || im.h != 32;
                                           return true;
                                         },
                                         got, err);
  CHECK(ok && got == want.size() && dims_bad == 0, "long video: %zu of %zu frames decoded in one pass (%s)", got, want.size(), err.c_str());
}

// The 27B's M-RoPE over text + an image + a video (the processor's layout: outer markers, per frame a timestamp and its
// markers): each frame of a video takes the positions of an image of its grid (the reference splits a video into frames),
// Mrope:row over the store's per-frame entries == HF get_rope_index (types 1 image, 2 video).
void mrope_cases(const std::string &dir) {
  const std::string it = read_all(dir + "/index.json");
  if (it.empty()) return;
  json::Value idx;
  std::string err;
  CHECK(json::parse(it, idx, &err), "mrope index: %s", err.c_str());
  const int n = static_cast<int>(idx.get("n")->num), merge = static_cast<int>(idx.get("merge")->num);
  m::Mrope mr;
  for (int i = 0; i < 3; ++i) mr.sec[i] = static_cast<int>(idx.get("mrope_section")->arr[static_cast<size_t>(i)].num);
  const int half = mr.sec[0] + mr.sec[1] + mr.sec[2];
  const std::string pb = read_all(dir + "/pos.i32"), sb = read_all(dir + "/sel.i32"), tb = read_all(dir + "/types.i32");
  CHECK(pb.size() == static_cast<size_t>(3) * n * 4 && sb.size() == static_cast<size_t>(n) * half * 4 && tb.size() == static_cast<size_t>(n) * 4, "mrope sizes");
  if (g_failures) return;
  const int32_t *gp = reinterpret_cast<const int32_t *>(pb.data()), *gs = reinterpret_cast<const int32_t *>(sb.data()),
                *ty = reinterpret_cast<const int32_t *>(tb.data());
  const auto &ig = idx.get("image_grid")->arr, &vg = idx.get("video_grid")->arr;
  int64_t delta = 0, base = 1000000;
  size_t bad = 0, bad_sel = 0, frames = 0;
  m::MropeImage cur;
  int k = 0;
  for (int P = 0; P < n; ++P) {
    const m::MropeImage *im = nullptr;
    if (ty[P] != 0) {
      if (P == 0 || ty[P - 1] != ty[P]) {  // a new image / frame entry
        const auto &g = ty[P] == 1 ? ig : vg;
        cur.gh = static_cast<int>(g[1].num) / merge, cur.gw = static_cast<int>(g[2].num) / merge, cur.tokens = cur.gh * cur.gw, cur.base = base;
        base += cur.tokens;
        k = 0;
        frames += ty[P] == 2;
      }
      im = &cur;
    }
    int64_t thw[3];
    m::Mrope::row(P, delta, im, im ? k++ : 0, thw);
    for (int a = 0; a < 3; ++a) bad += thw[a] != gp[static_cast<size_t>(a) * n + P];
    for (int i = 0; i < half; ++i) bad_sel += thw[mr.pick(i)] != gs[static_cast<size_t>(P) * half + i];
  }
  CHECK(bad == 0 && bad_sel == 0 && delta == static_cast<int64_t>(idx.get("delta")->num),
        "mrope video: %zu positions, %zu picks differ; delta %lld vs %lld", bad, bad_sel, static_cast<long long>(delta), static_cast<long long>(idx.get("delta")->num));
  std::printf("  mrope: %d rows (an image + a video of %zu frames) == the reference's positions, delta %lld\n", n, frames, static_cast<long long>(delta));
}

// ISSUE-9 item 3: the video bytes reach ffmpeg untrusted. A malicious playlist/concat input must be refused (no
// nested playlist/concat reads: only the file protocol is whitelisted, and only a single-file container's demuxer
// is ever forced), while the normal memfd path still decodes.
void security_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  video security: %s (skipped)\n", why.c_str());
    return;
  }
  const std::string hls = "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\nfile:///etc/hostname\n#EXT-X-ENDLIST\n";
  const std::string ffconcat = "ffconcat version 1.0\nfile '/etc/hostname'\n";
  const std::string spoof = std::string("\0\0\0\0ftypisom", 12) + hls;  // playlist bytes behind an MP4 magic box
  u::VideoInfo vi;
  std::string err;
  const std::vector<int64_t> one = {0};
  for (const std::string &m : {hls, ffconcat, spoof}) {
    CHECK(!u::probe_video(m, tools, 10, vi, err), "security: probe accepted a malicious playlist/concat input (%s)", err.c_str());
    size_t got = 99;
    const bool d = u::decode_video_frames(m, tools, one, 10, [](size_t, u::Image &&) { return true; }, got, err);
    CHECK(!d, "security: decode accepted a malicious playlist/concat input");
  }
  // the normal memfd path still works: a fresh clip, probed and decoded through the memory file
  constexpr int kFrames = 10;
  const std::string clip = (std::filesystem::temp_directory_path() / ("xen-sec-video-" + std::to_string(::getpid()) + ".mp4")).string();
  const std::string cmd = "'" + tools.ffmpeg + "' -nostdin -loglevel error -y -f lavfi -i testsrc2=size=32x32:rate=25:duration=" +
                          std::to_string(static_cast<double>(kFrames) / 25) + " -c:v mpeg4 -q:v 5 '" + clip + "'";
  const int rc = std::system(cmd.c_str());
  const std::string bytes = read_all(clip);
  std::filesystem::remove(clip);
  CHECK(rc == 0 && !bytes.empty(), "security: ffmpeg made the %d-frame clip (exit %d)", kFrames, rc);
  if (bytes.empty()) return;
  CHECK(u::probe_video(bytes, tools, 30, vi, err) && vi.width == 32 && vi.height == 32 && vi.total_frames > 0,
        "security: probe of a normal clip (%dx%d, %lld frames, %s)", vi.width, vi.height, static_cast<long long>(vi.total_frames), err.c_str());
  std::vector<int64_t> want = {0, 4, kFrames - 1};
  size_t got = 0;
  int dims_bad = 0;
  const bool ok = u::decode_video_frames(bytes, tools, want, 30,
                                         [&](size_t, u::Image &&im) {
                                           dims_bad += im.w != 32 || im.h != 32;
                                           return true;
                                         },
                                         got, err);
  CHECK(ok && got == want.size() && dims_bad == 0, "security: %zu of %zu frames decoded through the memfd path (%s)", got, want.size(), err.c_str());
}

// decode_image_ffmpeg's probe gate: ffprobe must size the image before ffmpeg allocates for it, so a probe that
// cannot run, refuses the bytes, finds no video stream, or times out refuses the image with its own message. The
// fake ffprobe scripts below stand in for the real one, so these checks run on a host without ffmpeg installed.
void probe_failure_cases() {
  const std::string gif = std::string("GIF89a") + std::string(8, '\0');  // the demuxer sniffer reads "GIF8" -> gif
  u::Image im;
  std::string err;
  // a ffprobe that cannot run at all: the spawn failure is the reason the image is refused
  u::VideoTools missing;
  missing.ffmpeg = missing.ffprobe = "/nonexistent/xen-fake-ffmpeg";
  CHECK(!u::decode_image_ffmpeg(gif, missing, 5, im, err), "probe gate: a missing ffprobe refuses the image");
  CHECK(err.rfind("the image could not be probed: cannot run", 0) == 0, "probe gate: missing ffprobe names the spawn failure (%s)", err.c_str());
  // fake ffprobe scripts in a temp dir (removed at the end)
  const std::string dir = (std::filesystem::temp_directory_path() / ("xen-probe-" + std::to_string(::getpid()))).string();
  std::filesystem::create_directories(dir);
  const auto script = [&](const char *name, const std::string &body) {
    const std::string p = dir + "/" + name;
    std::ofstream f(p);
    f << "#!/bin/sh\n" << body;
    f.close();
    std::filesystem::permissions(p, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec | std::filesystem::perms::others_exec,
                                 std::filesystem::perm_options::add);
    return p;
  };
  u::VideoTools tools;
  // the probe refuses: ffprobe exits non-zero -> the stream is unreadable
  tools.ffmpeg = tools.ffprobe = script("ffprobe-refused", "echo \"fake: invalid data found\" 1>&2\nexit 1\n");
  CHECK(!u::decode_image_ffmpeg(gif, tools, 5, im, err), "probe gate: a refusing ffprobe refuses the image");
  CHECK(err == "the image could not be probed: the stream is unreadable", "probe gate: refusing ffprobe message (%s)", err.c_str());
  // the probe runs but finds no video stream
  tools.ffprobe = script("ffprobe-empty", "echo '{\"streams\":[]}'\nexit 0\n");
  CHECK(!u::decode_image_ffmpeg(gif, tools, 5, im, err), "probe gate: an ffprobe without a video stream refuses the image");
  CHECK(err == "the image could not be probed: no video stream", "probe gate: no-video-stream message (%s)", err.c_str());
  // the probe times out: the deadline kills it and the image is refused with the timeout message
  tools.ffprobe = script("ffprobe-slow", "exec sleep 30\n");
  const auto t0 = std::chrono::steady_clock::now();
  CHECK(!u::decode_image_ffmpeg(gif, tools, 1.2, im, err), "probe gate: a timing-out ffprobe refuses the image");
  CHECK(err == "probing the image took longer than 1 s", "probe gate: timeout message (%s)", err.c_str());
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CHECK(secs < 10, "probe gate: the deadline cut the probe, not the sleep (%.1f s)", secs);
  std::filesystem::remove_all(dir);
}

// HEIC / HEIF / AVIF through the ffmpeg fallback: the sniffer routes an ftyp image brand to the mov demuxer, a
// single-item file decodes, and a multi-item file with no primary item is a tiled (grid) image: when ffmpeg
// reports a Tile Grid stream group the compositor assembles it from the group's tiles, and a file whose several
// video streams carry no grid metadata is still refused instead of silently returning one tile. The fixtures are
// small HEICs built for these tests (x265 frames wrapped in the ISO-BMFF container): heic_single (one item,
// pitm -> it), heic_burst (two items, pitm -> the first), heic_grid (two items, no pitm: ffmpeg sees two
// streams, neither is default, and no grid metadata exists), heic_truncated (heic_single cut short), and the
// heic_mosaic* family (gen_mosaic_fixture.py: a 2x2 dimg grid whose geometry lives in the grid item's extent,
// as ffmpeg reads it -- plain, rotated 90/180/270, cropped, and one with inconsistent cell counts).
// The sniffing, refusal and group-routing cases stand in for ffmpeg (missing binaries, fake ffprobe/ffmpeg), so
// they run on a host without ffmpeg; the decode cases need one.
void heic_cases() {
  const std::string dir = std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/vision/heic";
  const std::string single = read_all(dir + "/heic_single.heic");
  const std::string burst = read_all(dir + "/heic_burst.heic");
  const std::string grid = read_all(dir + "/heic_grid.heic");
  const std::string truncated = read_all(dir + "/heic_truncated.heic");
  const std::string mosaic = read_all(dir + "/heic_mosaic.heic");
  const std::string mosaic_rot90 = read_all(dir + "/heic_mosaic_rot90.heic");
  const std::string mosaic_rot180 = read_all(dir + "/heic_mosaic_rot180.heic");
  const std::string mosaic_rot270 = read_all(dir + "/heic_mosaic_rot270.heic");
  const std::string mosaic_crop = read_all(dir + "/heic_mosaic_crop.heic");
  const std::string mosaic_badgeom = read_all(dir + "/heic_mosaic_badgeom.heic");
  CHECK(single.size() > 1000 && burst.size() > 1000 && grid.size() > 1000 && truncated.size() > 500 &&
            mosaic.size() > 5000 && mosaic_rot90.size() > 5000 && mosaic_rot180.size() > 5000 &&
            mosaic_rot270.size() > 5000 && mosaic_crop.size() > 5000 && mosaic_badgeom.size() > 5000,
        "the heic fixtures are present");
  u::Image im;
  std::string err;
  // ---- the sniffer and the grid refusal, without any real ffmpeg ----
  u::VideoTools missing;
  missing.ffmpeg = missing.ffprobe = "/nonexistent/xen-fake-ffmpeg";
  // An HEIC-brand file passes the sniffer: it reaches the probe and dies on the missing ffprobe, not on
  // "not a readable image".
  CHECK(!u::decode_image_ffmpeg(single, missing, 5, im, err), "heic: missing tools refuse the image");
  CHECK(err.rfind("the image could not be probed", 0) == 0, "heic: the heic brand reached the probe (%s)", err.c_str());
  // An AVIF brand routes the same way.
  const std::string avifish = std::string("\x00\x00\x00\x18", 4) + "ftypavif" + std::string(4, '\0') + "avifmif1";
  CHECK(!u::decode_image_ffmpeg(avifish, missing, 5, im, err), "avif: missing tools refuse the image");
  CHECK(err.rfind("the image could not be probed", 0) == 0, "avif: the avif brand reached the probe (%s)", err.c_str());
  // A video-brand ISO-BMFF (an mp4 uploaded as an image part) is still refused by the sniffer.
  const std::string mp4ish = std::string("\x00\x00\x00\x18", 4) + "ftypiso2" + std::string(4, '\0') + "iso2isom";
  CHECK(!u::decode_image_ffmpeg(mp4ish, missing, 5, im, err), "heic: a video-brand ftyp is refused");
  CHECK(err == "not a readable image: unsupported format", "heic: the video-brand message stands (%s)", err.c_str());
  // The grid refusal with a fake ffprobe reporting two video streams and no primary: the refusal fires after the
  // probe and before any ffmpeg runs, so a missing ffmpeg binary cannot mask it.
  const std::string tdir = (std::filesystem::temp_directory_path() / ("xen-heic-" + std::to_string(::getpid()))).string();
  std::filesystem::create_directories(tdir);
  struct RemoveDir {
    std::string d;
    ~RemoveDir() {
      std::error_code ec;
      std::filesystem::remove_all(d, ec);
    }
  } remove_tdir{tdir};
  const std::string fake = tdir + "/ffprobe-grid";
  {
    std::ofstream f(fake);
    f << "#!/bin/sh\n"
      << "echo '{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}},"
      << "{\"index\":1,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}}]}'\n";
  }
  std::filesystem::permissions(fake, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                        std::filesystem::perms::others_exec,
                               std::filesystem::perm_options::add);
  u::VideoTools notools;
  notools.ffmpeg = "/nonexistent/xen-fake-ffmpeg";
  notools.ffprobe = fake;
  CHECK(!u::decode_image_ffmpeg(grid, notools, 5, im, err), "grid: the tiled image is refused");
  CHECK(err == "tiled (grid) images are not supported", "grid: the refusal message (%s)", err.c_str());
  // A Tile Grid group in the probe output reroutes the file to the compositor: the stub ffmpeg exits without
  // writing a frame, so the observable outcome is the decode-stage error -- never the tiled refusal. The grid
  // fixture's bytes carry no grid metadata of their own, which also exercises the reader's empty-handed paths.
  // The decoy group comes first: a fully parseable thumbnail grid (default 0) with a different tile spacing,
  // so picking it would silently compose the wrong layout -- the capture below proves the default-flagged
  // group's layout is the one wired into the graph.
  const std::string stub_ff = tdir + "/ffmpeg-stub";
  const std::string cap_grp = tdir + "/ffmpeg-argv-gridgroup";
  {
    std::ofstream f(stub_ff);
    f << "#!/bin/sh\nprintf '%s\\n' \"$@\" >> " << cap_grp << "\nexit 0\n";
  }
  std::filesystem::permissions(stub_ff, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                        std::filesystem::perms::others_exec,
                               std::filesystem::perm_options::add);
  const std::string fake_grid = tdir + "/ffprobe-gridgroup";
  {
    std::ofstream f(fake_grid);
    f << "#!/bin/sh\n"
      << "echo '{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}},"
      << "{\"index\":1,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}}],"
      << "\"stream_groups\":["
      << "{\"index\":0,\"type\":\"Tile Grid\",\"nb_streams\":2,\"disposition\":{\"default\":0},"
      << "\"streams\":[{\"index\":0},{\"index\":1}],\"components\":[{\"nb_tiles\":2,\"coded_width\":40,\"coded_height\":24,"
      << "\"horizontal_offset\":0,\"vertical_offset\":0,\"width\":40,\"height\":24,\"subcomponents\":"
      << "[{\"stream_index\":0,\"tile_horizontal_offset\":0,\"tile_vertical_offset\":0},"
      << "{\"stream_index\":1,\"tile_horizontal_offset\":8,\"tile_vertical_offset\":0}]}]},"
      << "{\"index\":1,\"type\":\"Tile Grid\",\"nb_streams\":2,\"disposition\":{\"default\":1},"
      << "\"streams\":[{\"index\":0},{\"index\":1}],\"components\":[{\"nb_tiles\":2,\"coded_width\":64,\"coded_height\":24,"
      << "\"horizontal_offset\":0,\"vertical_offset\":0,\"width\":64,\"height\":24,\"subcomponents\":"
      << "[{\"stream_index\":0,\"tile_horizontal_offset\":0,\"tile_vertical_offset\":0},"
      << "{\"stream_index\":1,\"tile_horizontal_offset\":32,\"tile_vertical_offset\":0}]}]}]}'\n";
  }
  std::filesystem::permissions(fake_grid, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                        std::filesystem::perms::others_exec,
                               std::filesystem::perm_options::add);
  u::VideoTools grouptools;
  grouptools.ffmpeg = stub_ff;
  grouptools.ffprobe = fake_grid;
  CHECK(!u::decode_image_ffmpeg(grid, grouptools, 5, im, err), "grid-group: the stub ffmpeg writes no frame");
  CHECK(err == "the image cannot be decoded", "grid-group: the group reached the compositor, not the refusal (%s)", err.c_str());
  const std::string grp_cap = read_all(cap_grp);
  CHECK(grp_cap.find("layout=0_0|32_0[v]") != std::string::npos,
        "grid-group: the default-flagged group's layout is composed, not the thumbnail's (%s)", grp_cap.c_str());
  CHECK(grp_cap.find("layout=0_0|8_0") == std::string::npos, "grid-group: the thumbnail grid's layout never reaches the graph");
  // A subcomponent's stream_index is a position in the group's own stream list, not in the file's: the real
  // tiled capture's thumbnail group enumerates 0..3 for members at global streams 49..52. Here the group's
  // members are globals 1 and 2 (stream 0 is an unrelated media item), so the composed graph must address
  // [0:v:1] and [0:v:2]; reading the indices as absolute would wire [0:v:0] and [0:v:1] instead -- tiles
  // silently placed on the wrong streams. The stub records its argv so the graph is observable.
  const std::string cap = tdir + "/ffmpeg-argv";
  const std::string stub_cap = tdir + "/ffmpeg-stub-cap";
  {
    std::ofstream f(stub_cap);
    f << "#!/bin/sh\nprintf '%s\\n' \"$@\" >> " << cap << "\nexit 0\n";
  }
  std::filesystem::permissions(stub_cap, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                        std::filesystem::perms::others_exec,
                               std::filesystem::perm_options::add);
  const std::string fake_subset = tdir + "/ffprobe-subset";
  {
    std::ofstream f(fake_subset);
    f << "#!/bin/sh\n"
      << "echo '{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}},"
      << "{\"index\":1,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}},"
      << "{\"index\":2,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}}],"
      << "\"stream_groups\":[{\"index\":0,\"type\":\"Tile Grid\",\"nb_streams\":2,\"disposition\":{\"default\":1},"
      << "\"streams\":[{\"index\":1},{\"index\":2}],\"components\":[{\"nb_tiles\":2,\"coded_width\":64,\"coded_height\":24,"
      << "\"horizontal_offset\":0,\"vertical_offset\":0,\"width\":64,\"height\":24,\"subcomponents\":"
      << "[{\"stream_index\":0,\"tile_horizontal_offset\":0,\"tile_vertical_offset\":0},"
      << "{\"stream_index\":1,\"tile_horizontal_offset\":32,\"tile_vertical_offset\":0}]}]}]}'\n";
  }
  std::filesystem::permissions(fake_subset, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                        std::filesystem::perms::others_exec,
                               std::filesystem::perm_options::add);
  u::VideoTools subsettools;
  subsettools.ffmpeg = stub_cap;
  subsettools.ffprobe = fake_subset;
  std::filesystem::remove(cap);
  CHECK(!u::decode_image_ffmpeg(grid, subsettools, 5, im, err), "grid-subset: the stub ffmpeg writes no frame");
  CHECK(err == "the image cannot be decoded", "grid-subset: the group reached the compositor (%s)", err.c_str());
  const std::string argv_cap = read_all(cap);
  CHECK(argv_cap.find("[0:v:1][0:v:2]xstack=inputs=2:layout=0_0|32_0[v]") != std::string::npos,
        "grid-subset: the graph wires the group's members, not the file's first streams (%s)", argv_cap.c_str());
  CHECK(argv_cap.find("[0:v:0]") == std::string::npos, "grid-subset: the unrelated stream 0 stays unwired");
  // Geometry guards and the one-tile graph. Each probe stub reports the grid fixture's two 32x24 streams (unless a
  // case overrides them) and one default Tile Grid group whose component is the case's; the argv-capturing stub
  // shows whether ffmpeg ran and with which graph.
  const std::string two_streams =
      "{\"index\":0,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}},"
      "{\"index\":1,\"codec_type\":\"video\",\"width\":32,\"height\":24,\"disposition\":{\"default\":0}}";
  const auto component = [](const std::string &cw, const std::string &ch, const std::string &w, const std::string &h,
                            const std::string &ox, const std::string &oy, const std::string &subs) {
    return "{\"coded_width\":" + cw + ",\"coded_height\":" + ch + ",\"width\":" + w + ",\"height\":" + h +
           ",\"horizontal_offset\":" + ox + ",\"vertical_offset\":" + oy + ",\"subcomponents\":[" + subs + "]}";
  };
  const auto sub = [](int pos, const std::string &tx, const std::string &ty) {
    return "{\"stream_index\":" + std::to_string(pos) + ",\"tile_horizontal_offset\":" + tx + ",\"tile_vertical_offset\":" + ty + "}";
  };
  const std::string two_tiles = sub(0, "0", "0") + "," + sub(1, "32", "0");
  int probe_n = 0;
  const auto probe_stub = [&](const std::string &streams_json, const std::string &comp) {
    const std::string path = tdir + "/ffprobe-case-" + std::to_string(probe_n++);
    {
      std::ofstream f(path);
      f << "#!/bin/sh\necho '{\"streams\":[" << streams_json << "],\"stream_groups\":[{\"index\":0,\"type\":\"Tile Grid\","
        << "\"disposition\":{\"default\":1},\"streams\":[{\"index\":0},{\"index\":1}],\"components\":[" << comp << "]}]}'\n";
    }
    std::filesystem::permissions(path, std::filesystem::perms::owner_exec | std::filesystem::perms::group_exec |
                                           std::filesystem::perms::others_exec,
                                 std::filesystem::perm_options::add);
    return path;
  };
  const auto via_stub = [&](const std::string &probe, std::string &seen) {
    std::filesystem::remove(cap);
    u::VideoTools t;
    t.ffmpeg = stub_cap;
    t.ffprobe = probe;
    const bool ok = u::decode_image_ffmpeg(grid, t, 5, im, err);
    seen = read_all(cap);
    return ok;
  };
  // Geometry the compositor cannot use is refused as a tiled image before ffmpeg runs. The first case is the
  // review's: the window's right edge (2147483000 + 1000) is past INT_MAX, which summed in int wraps negative and
  // slips under the canvas check. Values past the int range, fractions and negatives never reach a cast; a tile
  // that starts outside the canvas, or tiles that do not cover the window, are refused too.
  const struct {
    const char *what;
    std::string comp;
  } refused[] = {
      {"window past INT_MAX", component("64", "24", "1000", "24", "2147483000", "0", two_tiles)},
      {"canvas past the int range", component("1e300", "24", "64", "24", "0", "0", two_tiles)},
      {"fractional width", component("64", "24", "32.5", "24", "0", "0", two_tiles)},
      {"negative offset", component("64", "24", "32", "24", "0", "-1", two_tiles)},
      {"tile outside the canvas", component("64", "24", "64", "24", "0", "0", sub(0, "0", "0") + "," + sub(1, "2147483647", "0"))},
      {"tiles short of the window", component("64", "24", "64", "24", "0", "0", sub(0, "0", "0") + "," + sub(1, "16", "0"))},
  };
  for (const auto &rc : refused) {
    std::string seen;
    CHECK(!via_stub(probe_stub(two_streams, rc.comp), seen), "grid geometry (%s): refused", rc.what);
    CHECK(err == "tiled (grid) images are not supported", "grid geometry (%s): the tiled refusal (%s)", rc.what, err.c_str());
    CHECK(seen.empty(), "grid geometry (%s): ffmpeg never runs (%s)", rc.what, seen.c_str());
  }
  // The pixel cap covers what xstack allocates: tiles of 20000 x 20000 on a 64 x 24 canvas span far past it.
  {
    const std::string huge_streams =
        "{\"index\":0,\"codec_type\":\"video\",\"width\":20000,\"height\":20000,\"disposition\":{\"default\":0}},"
        "{\"index\":1,\"codec_type\":\"video\",\"width\":20000,\"height\":20000,\"disposition\":{\"default\":0}}";
    std::string seen;
    CHECK(!via_stub(probe_stub(huge_streams, component("64", "24", "64", "24", "0", "0", two_tiles)), seen), "grid span: refused");
    CHECK(err.rfind("image too large (20032 x 20000", 0) == 0, "grid span: the pixel cap names the span (%s)", err.c_str());
    CHECK(seen.empty(), "grid span: ffmpeg never runs (%s)", seen.c_str());
  }
  // A one-tile grid: xstack takes at least 2 inputs (inputs=1 fails the graph), so the tile is passed through,
  // padded to its placement when that is not the origin and cropped to the window.
  const std::string one_tile_probe = probe_stub(two_streams, component("32", "24", "32", "24", "0", "0", sub(1, "0", "0")));
  const std::string one_tile_off_probe = probe_stub(two_streams, component("40", "24", "32", "24", "8", "0", sub(1, "8", "0")));
  {
    std::string seen;
    via_stub(one_tile_probe, seen);
    CHECK(seen.find("[0:v:1]null[v]") != std::string::npos, "one tile: passed through (%s)", seen.c_str());
    CHECK(seen.find("xstack") == std::string::npos, "one tile: no xstack");
    via_stub(one_tile_off_probe, seen);
    CHECK(seen.find("[0:v:1]pad=40:24:8:0,crop=32:24:8:0[v]") != std::string::npos, "one tile, offset: padded and cropped (%s)",
          seen.c_str());
    CHECK(seen.find("xstack") == std::string::npos, "one tile, offset: no xstack");
  }
  // ---- with a real ffmpeg ----
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  heic: %s (decode cases skipped)\n", why.c_str());
    return;
  }
  // The fixture's source image is four flat quadrants (red, green, blue, yellow); the decoded pixels carry the
  // encoder's lossy noise, so each sample allows a wide margin. quads guards the dimensions itself.
  const auto quads = [&](const char *what) {
    if (im.w != 64 || im.h != 48) {
      CHECK(false, "%s: expected 64x48, got %dx%d", what, im.w, im.h);
      return;
    }
    const auto at = [&](int x, int y) { return &im.rgb[3 * (static_cast<size_t>(y) * static_cast<size_t>(im.w) + x)]; };
    const uint8_t *tl = at(8, 8), *tr = at(48, 8), *bl = at(8, 36), *br = at(48, 36);
    CHECK(tl[0] > 140 && tl[1] < 90 && tl[2] < 90, "%s: top-left is red (%d %d %d)", what, tl[0], tl[1], tl[2]);
    CHECK(tr[1] > 80 && tr[0] < 70 && tr[2] < 70, "%s: top-right is green (%d %d %d)", what, tr[0], tr[1], tr[2]);
    CHECK(bl[2] > 140 && bl[0] < 90 && bl[1] < 90, "%s: bottom-left is blue (%d %d %d)", what, bl[0], bl[1], bl[2]);
    CHECK(br[0] > 180 && br[1] > 180 && br[2] < 90, "%s: bottom-right is yellow (%d %d %d)", what, br[0], br[1], br[2]);
  };
  const bool ok1 = u::decode_image_ffmpeg(single, tools, 10, im, err);
  CHECK(ok1, "heic: a single-item HEIC decodes (%s)", err.c_str());
  CHECK(im.w == 64 && im.h == 48, "heic: decoded %dx%d", im.w, im.h);
  quads("heic single");
  // A two-item HEIC with a primary decodes the primary's pixels (the fixture's second item is flat magenta): the
  // default disposition picks the stream, not the file order's accident.
  const bool ok2 = u::decode_image_ffmpeg(burst, tools, 10, im, err);
  CHECK(ok2, "heic: a multi-item HEIC decodes (%s)", err.c_str());
  quads("heic burst");
  // A two-item HEIC with no primary (a tiled / grid image) is refused, not returned as one tile.
  CHECK(!u::decode_image_ffmpeg(grid, tools, 10, im, err), "heic: the grid fixture is refused");
  CHECK(err == "tiled (grid) images are not supported", "heic: the grid message (%s)", err.c_str());
  // A truncated HEIC fails at the probe, not as a format the server does not know.
  CHECK(!u::decode_image_ffmpeg(truncated, tools, 10, im, err), "heic: the truncated file is refused");
  CHECK(err.rfind("the image could not be probed", 0) == 0, "heic: the truncated file fails at the probe (%s)", err.c_str());
  // The mosaic family: four 64x48 flat-colour tiles (row-major red, green, blue, yellow) behind a dimg grid
  // reference, composed from the Tile Grid group ffmpeg reports. The orientations are the ones libheif and
  // ImageMagick give the same metadata: irot counts counter-clockwise quarter turns (ISO 23008-12), and the
  // crop window is taken before the rotation -- the real capture's 180-degree case was checked against an
  // ImageMagick render. Sampling sits at the quadrant centres, well inside each flat tile.
  const auto mosaic_corners = [&](const char *what, int ew, int eh, char tl, char tr, char bl, char br) {
    if (im.w != ew || im.h != eh) {
      CHECK(false, "%s: expected %dx%d, got %dx%d", what, ew, eh, im.w, im.h);
      return;
    }
    const auto at = [&](int x, int y) { return &im.rgb[3 * (static_cast<size_t>(y) * static_cast<size_t>(im.w) + x)]; };
    const auto chk = [&](const char *pos, const uint8_t *px, char want) {
      bool okc;
      switch (want) {
        case 'R': okc = px[0] > 140 && px[1] < 90 && px[2] < 90; break;
        case 'G': okc = px[1] > 140 && px[0] < 90 && px[2] < 90; break;
        case 'B': okc = px[2] > 140 && px[0] < 90 && px[1] < 90; break;
        case 'Y': okc = px[0] > 180 && px[1] > 180 && px[2] < 90; break;
        default: okc = false; break;
      }
      CHECK(okc, "%s: %s is %c (%d %d %d)", what, pos, want, px[0], px[1], px[2]);
    };
    const int sx = ew / 8, sy = eh / 8;
    chk("top-left", at(sx, sy), tl);
    chk("top-right", at(ew - sx - 1, sy), tr);
    chk("bottom-left", at(sx, eh - sy - 1), bl);
    chk("bottom-right", at(ew - sx - 1, eh - sy - 1), br);
  };
  const bool okm = u::decode_image_ffmpeg(mosaic, tools, 10, im, err);
  CHECK(okm, "heic: the mosaic grid composes (%s)", err.c_str());
  mosaic_corners("mosaic", 128, 96, 'R', 'G', 'B', 'Y');
  const bool okr180 = u::decode_image_ffmpeg(mosaic_rot180, tools, 10, im, err);
  CHECK(okr180, "heic: the 180-degree mosaic composes (%s)", err.c_str());
  mosaic_corners("rot180", 128, 96, 'Y', 'B', 'G', 'R');
  const bool okr90 = u::decode_image_ffmpeg(mosaic_rot90, tools, 10, im, err);
  CHECK(okr90, "heic: the 90-degree mosaic composes (%s)", err.c_str());
  mosaic_corners("rot90", 96, 128, 'G', 'Y', 'R', 'B');
  const bool okr270 = u::decode_image_ffmpeg(mosaic_rot270, tools, 10, im, err);
  CHECK(okr270, "heic: the 270-degree mosaic composes (%s)", err.c_str());
  mosaic_corners("rot270", 96, 128, 'B', 'R', 'Y', 'G');
  const bool okcr = u::decode_image_ffmpeg(mosaic_crop, tools, 10, im, err);
  CHECK(okcr, "heic: the cropped mosaic composes (%s)", err.c_str());
  mosaic_corners("crop", 100, 80, 'R', 'G', 'B', 'Y');
  // Inconsistent grid metadata (the payload declares 3x3 cells for four tiles): ffmpeg refuses the file at the
  // probe, so the gate sees the probe failure, not a picture.
  CHECK(!u::decode_image_ffmpeg(mosaic_badgeom, tools, 10, im, err), "heic: the bad-geometry grid is refused");
  CHECK(err.rfind("the image could not be probed", 0) == 0, "heic: the bad geometry fails at the probe (%s)", err.c_str());
  // The one-tile graphs run in a real ffmpeg: the grid fixture's second 32x24 stream, as a one-tile group at the
  // origin and at an offset the crop removes again.
  for (const auto &[what, probe] : {std::pair<const char *, std::string>{"one tile", one_tile_probe}, {"one tile, offset", one_tile_off_probe}}) {
    u::VideoTools t = tools;
    t.ffprobe = probe;
    const bool ok1t = u::decode_image_ffmpeg(grid, t, 10, im, err);
    CHECK(ok1t, "heic %s: composes in a real ffmpeg (%s)", what, err.c_str());
    CHECK(im.w == 32 && im.h == 24, "heic %s: decoded %dx%d, want 32x24", what, im.w, im.h);
  }
}

}  // namespace

int main(int argc, char **argv) {
  const std::string dir = argc > 2 ? argv[2] : std::string(XENITHIUM_SOURCE_DIR) + "/tests/data/vision/video";  // argv[2]: another golden dir
  std::string tokdir = argc > 1 ? argv[1] : "";
  if (tokdir.empty()) {
    const char *home = std::getenv("HOME");
    tokdir = home ? std::string(home) + "/models/qwen38-w4a16" : "";
  }
  unit_cases();
  golden_cases(dir, tokdir);
  mrope_cases(dir + "/mrope");
  long_video_cases();
  security_cases();
  probe_failure_cases();
  heic_cases();
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
