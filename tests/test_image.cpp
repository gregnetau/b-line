// Gate for the image input (xenithium/util/image.hpp): base64 / data URLs, and the PNG / JPEG decoders against the
// golden decoded pixels (tests/data/vision/: each file's RGB after the EXIF / transparency rules). Every case must be
// pixel-exact.
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/util/image.hpp"
#include "xenithium/util/json.hpp"
#include "xenithium/util/video.hpp"

namespace {
namespace u = xenithium::util;
namespace json = xenithium::json;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    ++g_checks;                                           \
    if (!(cond)) {                                        \
      ++g_failures;                                       \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                           \
      std::printf("\n");                                  \
    }                                                     \
  } while (0)

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A minimal valid grayscale TIFF (4x2, 8-bit, uncompressed, one strip) in the requested byte order. The two orders
// differ only in the first two bytes of the magic — II*\0 (little) vs MM\0* (big) — and the magic carries a NUL, which
// is exactly what the const char* overload of string_view::compare could not tell apart. Built here rather than made by
// ffmpeg so both byte orders are covered without an encoder for each.
std::string make_tiff(bool big_endian) {
  std::string t;
  auto p16 = [&](uint16_t v) {
    t += char(big_endian ? (v >> 8) : (v & 0xFF));
    t += char(big_endian ? (v & 0xFF) : (v >> 8));
  };
  auto p32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) t += char((v >> (big_endian ? 24 - 8 * i : 8 * i)) & 0xFF);
  };
  // one directory entry: tag, type, count, then the value/offset field (inline when it fits in 4 bytes)
  auto entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t value) {
    p16(tag);
    p16(type);
    p32(count);
    if (type == 3) {  // SHORT: the value sits in the first 2 bytes of the field, the rest is zero padding
      p16(static_cast<uint16_t>(value));
      p16(0);
    } else {
      p32(value);
    }
  };
  const uint32_t ifd_offset = 8;
  const uint32_t data_offset = ifd_offset + 2 + 9 * 12 + 4;  // header + entry count + 9 entries + next-IFD offset
  t += big_endian ? 'M' : 'I';
  t += big_endian ? 'M' : 'I';
  p16(42);
  p32(ifd_offset);
  p16(9);
  entry(256, 4, 1, 4);           // ImageWidth
  entry(257, 4, 1, 2);           // ImageLength
  entry(258, 3, 1, 8);           // BitsPerSample
  entry(259, 3, 1, 1);           // Compression = none
  entry(262, 3, 1, 1);           // PhotometricInterpretation = BlackIsZero
  entry(273, 4, 1, data_offset); // StripOffsets
  entry(277, 3, 1, 1);           // SamplesPerPixel
  entry(278, 4, 1, 2);           // RowsPerStrip
  entry(279, 4, 1, 8);           // StripByteCounts = 4 * 2
  p32(0);                        // no next IFD
  for (int i = 0; i < 8; ++i) t += char(static_cast<uint8_t>(i * 30));
  return t;
}

void base64_cases() {
  std::string out, err;
  CHECK(u::base64_decode("aGVsbG8=", out) && out == "hello", "base64 hello");
  CHECK(u::base64_decode("aGVsbG8h", out) && out == "hello!", "base64 hello!");
  CHECK(u::base64_decode("aGk=", out) && out == "hi", "base64 hi");
  CHECK(u::base64_decode("", out) && out.empty(), "base64 empty");
  CHECK(!u::base64_decode("aGk", out), "base64 short quantum");
  CHECK(!u::base64_decode("aG=k", out), "base64 data after pad");
  CHECK(!u::base64_decode("aGk=\n", out), "base64 whitespace is invalid (strict)");
  for (int n = 0; n < 40; ++n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += static_cast<char>((i * 37 + n) & 255);
    CHECK(u::base64_decode(u::base64_encode(s), out) && out == s, "base64 round trip %d", n);
  }
  CHECK(u::parse_data_url("data:image/png;base64,aGk=", out, err) && out == "hi", "data url");
  CHECK(!u::parse_data_url("https://x/y.png", out, err) && err.find("data:") != std::string::npos, "http url refused");
  CHECK(!u::parse_data_url("data:image/png,abc", out, err), "non-base64 data url refused");
  u::Image im;
  CHECK(!u::decode_image(reinterpret_cast<const uint8_t *>("GIF89a...."), 10, im, err), "gif refused");
}

void golden_cases(const std::string &dir) {
  const std::string idx_text = read_all(dir + "/index.json");
  if (idx_text.empty()) {
    std::printf("[SKIP] no goldens in %s\n", dir.c_str());
    return;
  }
  json::Value idx;
  std::string err;
  CHECK(json::parse(idx_text, idx, &err), "index.json: %s", err.c_str());
  for (const auto &kv : idx.obj) {
    const std::string &name = kv.first;
    const std::string file = read_all(dir + "/" +  *kv.second.get_string("path"));
    const std::string want = read_all(dir + "/" + name + ".rgb");
    if (file.empty() || want.empty()) {
      std::printf("[SKIP] %s: missing files\n", name.c_str());
      continue;
    }
    u::Image im;
    std::string e;
    const bool ok = u::decode_image(reinterpret_cast<const uint8_t *>(file.data()), file.size(), im, e);
    CHECK(ok, "%s: decode failed: %s", name.c_str(), e.c_str());
    if (!ok) continue;
    const int w = static_cast<int>(kv.second.get("w")->num), h = static_cast<int>(kv.second.get("h")->num);
    CHECK(im.w == w && im.h == h, "%s: size %dx%d, want %dx%d", name.c_str(), im.w, im.h, w, h);
    if (im.w != w || im.h != h || want.size() != im.rgb.size()) continue;
    size_t diff = 0;
    int maxd = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const int d = std::abs(static_cast<int>(static_cast<uint8_t>(want[i])) - im.rgb[i]);
      if (d) ++diff, maxd = std::max(maxd, d);
    }
    std::printf("  %-20s %5dx%-5d differing samples %zu of %zu (max %d)\n", name.c_str(), w, h, diff, want.size(), maxd);
    CHECK(diff == 0, "%s: %zu samples differ from the reference (max %d)", name.c_str(), diff, maxd);
  }
}

}  // namespace

// Formats the native decoders do not read (GIF, BMP): the ffmpeg fallback decodes them. Skipped without ffmpeg.
void ffmpeg_image_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  ffmpeg image fallback: %s (skipped)\n", why.c_str());
    return;
  }
  for (const char *fmt : {"gif", "bmp"}) {
    const std::string path = (std::filesystem::temp_directory_path() / ("xen-img-" + std::to_string(::getpid()) + "." + fmt)).string();
    const std::string cmd = "'" + tools.ffmpeg + "' -nostdin -loglevel error -y -f lavfi -i testsrc2=size=24x24:rate=1 -frames:v 1 '" + path + "'";
    const int rc = std::system(cmd.c_str());
    const std::string bytes = read_all(path);
    std::filesystem::remove(path);
    if (rc != 0 || bytes.empty()) {
      std::printf("  %s: ffmpeg could not make one (exit %d, skipped)\n", fmt, rc);
      continue;
    }
    u::Image im;
    std::string err;
    CHECK(!u::decode_image(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), im, err), "%s: the native decoder refuses it", fmt);
    CHECK(u::decode_image_ffmpeg(bytes, tools, 60, im, err), "%s: the ffmpeg fallback decodes it (%s)", fmt, err.c_str());
    CHECK(im.w == 24 && im.h == 24, "%s: size %dx%d, want 24x24", fmt, im.w, im.h);
  }
  // The fallback must not let the uploaded bytes steer ffmpeg: a playlist (HLS, concat) is refused by the
  // magic sniff before a process starts, and an image whose bytes are really a playlist never reaches ffmpeg.
  {
    u::Image im;
    std::string err;
    const std::string playlist = "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10,\nhttp://example.com/seg.ts\n#EXT-X-ENDLIST\n";
    CHECK(!u::decode_image_ffmpeg(playlist, tools, 60, im, err), "an HLS playlist is refused before ffmpeg starts");
    CHECK(err.find("unsupported format") != std::string::npos, "the refusal names the format problem (%s)", err.c_str());
  }
}

// The magic sniff must force the tiff demuxer for a TIFF in either byte order. II*\0 (little) and MM\0* (big) differ
// only in the first two bytes and carry a NUL, which the const char* overload of compare could not match, so before the
// fix neither was recognised and the fallback refused a readable TIFF. Both must decode through the fallback.
void tiff_sniff_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  tiff sniff: %s (skipped)\n", why.c_str());
    return;
  }
  for (const bool be : {false, true}) {
    const char *order = be ? "big-endian" : "little-endian";
    const std::string bytes = make_tiff(be);
    u::Image im;
    std::string err;
    CHECK(u::decode_image_ffmpeg(bytes, tools, 60, im, err), "%s TIFF decodes through the fallback (%s)", order, err.c_str());
    CHECK(im.w == 4 && im.h == 2, "%s TIFF size %dx%d, want 4x2", order, im.w, im.h);
  }
}

// WebP through the ffmpeg fallback: a static WebP (VP8) decodes, and an animated WebP (VP8X with the animation
// flag) decodes to its first frame -- webp_pipe cannot read an animated file (ffprobe reports 0x0), so the
// demuxer must be picked from the VP8X flags. A static VP8X (no animation flag) stays on webp_pipe.
// The encoders are named (libwebp writes a plain VP8 still, libwebp_anim a VP8X animation) so the fixtures do not
// depend on which one this ffmpeg picks by default; a case whose encoder or demuxer this ffmpeg lacks is skipped
// and says so, since webp_anim is missing from older ffmpeg builds.
void webp_cases() {
  u::VideoTools tools;
  std::string why;
  if (!u::find_video_tools("ffmpeg", tools, why)) {
    std::printf("  webp cases: %s (skipped)\n", why.c_str());
    return;
  }
  const auto make_webp = [&](const char *tag, const char *encoder, int frames, bool loop, std::string &bytes) {
    const std::string path = (std::filesystem::temp_directory_path() / ("xen-webp-" + std::string(tag) + "-" + std::to_string(::getpid()) + ".webp")).string();
    const std::string cmd = "'" + tools.ffmpeg + "' -nostdin -loglevel error -y -f lavfi -i testsrc2=size=24x24:rate=1 -frames:v " + std::to_string(frames) +
                           " -c:v " + encoder + (loop ? " -loop 0" : "") + " '" + path + "'";
    const int rc = std::system(cmd.c_str());
    bytes = read_all(path);
    std::filesystem::remove(path);
    if (rc == 0 && !bytes.empty()) return true;
    std::printf("  webp cases: %s fixture (%s) not made by this ffmpeg (skipped)\n", tag, encoder);
    return false;
  };
  // whether this ffmpeg has a demuxer, from its -demuxers listing (" D  name  description" rows)
  const auto has_demuxer = [&](const char *name) {
    const std::string cmd = "'" + tools.ffmpeg + "' -hide_banner -demuxers 2>/dev/null";
    FILE *f = ::popen(cmd.c_str(), "r");
    if (!f) return false;
    bool found = false;
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
      std::istringstream row(line);
      std::string flags, n;
      if (row >> flags >> n && flags.find('D') != std::string::npos && n == name) found = true;
    }
    ::pclose(f);
    return found;
  };
  const auto decodes_24 = [&](const std::string &bytes, const char *what) {
    u::Image im;
    std::string err;
    CHECK(u::decode_image_ffmpeg(bytes, tools, 60, im, err), "%s decodes through the fallback (%s)", what, err.c_str());
    CHECK(im.w == 24 && im.h == 24, "%s size %dx%d, want 24x24", what, im.w, im.h);
  };
  std::string static_webp;
  if (make_webp("static", "libwebp", 1, false, static_webp)) {
    CHECK(static_webp.size() >= 16 && static_webp.compare(8, 4, "WEBP") == 0, "static webp has the RIFF/WEBP header");
    decodes_24(static_webp, "static WebP");
    if (static_webp.size() >= 16 && static_webp.compare(12, 4, "VP8X") != 0) {
      std::string vp8x = static_webp.substr(0, 12);
      const uint32_t riff = static_cast<uint8_t>(static_webp[4]) | (static_cast<uint32_t>(static_cast<uint8_t>(static_webp[5])) << 8) |
                           (static_cast<uint32_t>(static_cast<uint8_t>(static_webp[6])) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(static_webp[7])) << 24);
      const uint32_t grown = riff + 18;  // the inserted VP8X chunk: 8 header + 10 data bytes
      vp8x[4] = static_cast<char>(grown & 0xFF);
      vp8x[5] = static_cast<char>((grown >> 8) & 0xFF);
      vp8x[6] = static_cast<char>((grown >> 16) & 0xFF);
      vp8x[7] = static_cast<char>((grown >> 24) & 0xFF);
      vp8x += "VP8X";
      vp8x += std::string({char(10), char(0), char(0), char(0)});
      vp8x += std::string({char(0x10), char(0), char(0), char(0), char(23), char(0), char(0), char(23), char(0), char(0)});  // flags, reserved, canvas 24x24 (24-bit w-1, h-1)
      vp8x += static_webp.substr(12);
      decodes_24(vp8x, "static VP8X WebP");
    }
  }
  std::string animated_webp;
  if (!has_demuxer("webp_anim")) {
    std::printf("  webp cases: this ffmpeg has no webp_anim demuxer, animated case (skipped)\n");
  } else if (make_webp("animated", "libwebp_anim", 3, true, animated_webp)) {
    CHECK(animated_webp.size() >= 21 && animated_webp.compare(12, 4, "VP8X") == 0 && (static_cast<uint8_t>(animated_webp[20]) & 0x02) != 0,
          "animated webp is a VP8X with the animation flag");
    decodes_24(animated_webp, "animated WebP");
  }
}

int main(int argc, char **argv) {
  base64_cases();
  golden_cases(argc > 1 ? argv[1] : XENITHIUM_SOURCE_DIR "/tests/data/vision");
  ffmpeg_image_cases();
  webp_cases();
  tiff_sniff_cases();
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
