// Xenithium · video frames through an ffmpeg subprocess. Written for this engine.
#include "xenithium/util/video.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>

#include "xenithium/util/json.hpp"

extern char **environ;

namespace xenithium::util {

namespace {

using Clock = std::chrono::steady_clock;

struct Fd {
  int fd = -1;
  Fd() = default;
  explicit Fd(int f) : fd(f) {}
  Fd(const Fd &) = delete;
  Fd &operator=(const Fd &) = delete;
  ~Fd() { reset(); }
  void reset() {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
};

bool executable(const std::string &p) { return ::access(p.c_str(), X_OK) == 0; }

std::string on_path(const std::string &name) {
  if (name.find('/') != std::string::npos) return executable(name) ? name : std::string();
  const char *path = std::getenv("PATH");
  if (!path) return {};
  std::string s = path;
  size_t a = 0;
  while (a <= s.size()) {
    size_t b = s.find(':', a);
    if (b == std::string::npos) b = s.size();
    const std::string dir = s.substr(a, b - a);
    if (!dir.empty() && executable(dir + "/" + name)) return dir + "/" + name;
    a = b + 1;
  }
  return {};
}

// The one protocol the memfd input needs (ISSUE-9 item 3): the bytes sit in a memory file at fd 3 and are read
// as /proc/self/fd/3 through the file protocol. ffmpeg allows every input protocol by default, which leaves the
// network protocols (http, https, tcp, tls, udp, ...) and the nested-read protocols (concat:, data:, crypto:,
// ...) open to the uploaded bytes; only "file" is allowed here.
constexpr const char kProtocolWhitelist[] = "file";

// The demuxer to force from the container's magic (ISSUE-9 item 3), so ffmpeg never autodetects a playlist
// demuxer (hls, dash, concat) that would open nested files or URLs from the uploaded bytes: only single-file
// containers, each mapped to its one demuxer. Empty when the bytes are none of them; the caller then refuses
// the input before spawning ffmpeg. (ffmpeg's own -format_whitelist option restricts demuxers too, but only on
// the versions that have it; forcing -f works on every ffmpeg the engine can find.)
std::string forced_demuxer(std::string_view b) {
  if (b.size() < 8) return {};
  const auto *p = reinterpret_cast<const unsigned char *>(b.data());
  // MP4 / MOV / 3GP / M4V: an ISO-BMFF first box ("....ftyp") or a classic QuickTime first box.
  if (b.compare(4, 4, "ftyp") == 0) return "mov";
  for (const char *cc : {"moov", "mdat", "free", "skip", "wide", "pnot"})
    if (b.compare(4, 4, cc) == 0) return "mov";
  // WebM / MKV: the EBML header.
  if (p[0] == 0x1A && p[1] == 0x45 && p[2] == 0xDF && p[3] == 0xA3) return "matroska";
  // AVI: "RIFF" + size + "AVI ".
  if (b.size() >= 12 && b.compare(0, 4, "RIFF") == 0 && b.compare(8, 4, "AVI ") == 0) return "avi";
  // Ogg: "OggS".
  if (b.compare(0, 4, "OggS") == 0) return "ogg";
  // FLV: "FLV" + version 1.
  if (b.compare(0, 3, "FLV") == 0 && p[3] == 1) return "flv";
  // MPEG-TS: the 0x47 sync byte at the start of every 188-byte packet.
  if (p[0] == 0x47 && b.size() >= 189 && p[188] == 0x47) return "mpegts";
  // ASF / WMV / WMA: the ASF header object's GUID (mixed-endian).
  static const unsigned char kAsf[16] = {0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11,
                                         0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x35};
  if (b.size() >= 16 && std::memcmp(p, kAsf, 16) == 0) return "asf";
  return {};
}

// The demuxer to force for the ffmpeg image fallback (decode_image_ffmpeg), picked from the file's first bytes:
// the same rule as forced_demuxer above (ISSUE-9 item 3) — untrusted bytes never reach ffmpeg's autodetect, so an
// upload that is really a playlist (HLS, concat) cannot make ffmpeg fetch URLs or open nested files. Only
// single-image containers, each mapped to its one demuxer; empty when the bytes are none of them, and the caller
// refuses the input before spawning ffmpeg.
std::string forced_image_demuxer(std::string_view b) {
  if (b.size() < 4) return {};
  // RIFF....WEBP: a WebP container. An animated WebP leads with a VP8X chunk whose flags byte (offset 20)
  // carries the animation bit (0x02); webp_pipe cannot read one (ffprobe reports 0x0), so it goes to
  // webp_anim, which refuses a static file -- the two demuxers partition the format, as the VP8X flag does.
  if (b.compare(0, 4, "RIFF") == 0 && b.size() >= 12 && b.compare(8, 4, "WEBP") == 0) {
    if (b.size() >= 21 && b.compare(12, 4, "VP8X") == 0 && (static_cast<uint8_t>(b[20]) & 0x02) != 0) return "webp_anim";
    return "webp_pipe";
  }
  // GIF8: a GIF.
  if (b.compare(0, 4, "GIF8") == 0) return "gif";
  // BM: a BMP.
  if (b.compare(0, 2, "BM") == 0) return "bmp_pipe";
  // II*\0 / MM\0*: a TIFF, in either byte order. The magic carries a NUL byte, so it is compared as an explicit
  // string_view of length 4 — the const char* overload of compare stops at the embedded NUL ("II*") and never matches.
  if (b.compare(0, 4, std::string_view("II*\0", 4)) == 0 || b.compare(0, 4, std::string_view("MM\0*", 4)) == 0)
    return "tiff_pipe";
  // ISO-BMFF image containers: an ftyp whose major brand is an HEIF / HEIC or AVIF one. The mov demuxer reads
  // them and maps the item's HEVC or AV1 track; a video-brand ftyp (iso2, isom, mp41, avc1 ...) is not an image
  // and stays refused — the video path's forced_demuxer above takes those.
  if (b.size() >= 12 && b.compare(4, 4, "ftyp") == 0) {
    static const std::string_view kImageBrands[] = {"heic", "heix", "heim", "heis", "hevc", "hevx", "mif1", "msf1", "avis", "avif"};
    const std::string_view brand = b.substr(8, 4);
    for (const std::string_view &ib : kImageBrands)
      if (brand == ib) return "mov";
  }
  return {};
}

// The video's bytes in a memory file, at a descriptor >= 10 (so dup2 onto 3 in the child is a real copy).
bool memfile(const std::string &bytes, Fd &out, std::string &err) {
  const int m = ::memfd_create("xenithium-video", MFD_CLOEXEC);
  if (m < 0) return err = std::string("memfd_create: ") + std::strerror(errno), false;
  Fd tmp(m);
  size_t off = 0;
  while (off < bytes.size()) {
    const ssize_t w = ::write(m, bytes.data() + off, bytes.size() - off);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return err = std::string("memfd write: ") + std::strerror(errno), false;
    off += static_cast<size_t>(w);
  }
  out.fd = ::fcntl(m, F_DUPFD_CLOEXEC, 10);
  if (out.fd < 0) return err = std::string("fcntl: ") + std::strerror(errno), false;
  return true;
}

// Runs argv with the memory file as fd 3, stdout to on_out, stderr collected (its last 4 KiB). exit_ok: exited 0.
bool run(const std::vector<std::string> &argv, int memfd, Clock::time_point deadline, const std::function<bool(const char *, size_t)> &on_out,
         std::string &stderr_tail, bool &exit_ok, std::string &err) {
  int outp[2], errp[2];
  if (::pipe2(outp, O_CLOEXEC) != 0) return err = std::string("pipe: ") + std::strerror(errno), false;
  if (::pipe2(errp, O_CLOEXEC) != 0) {
    ::close(outp[0]), ::close(outp[1]);
    return err = std::string("pipe: ") + std::strerror(errno), false;
  }
  Fd out_r(outp[0]), out_w(outp[1]), err_r(errp[0]), err_w(errp[1]);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&fa, out_w.fd, 1);
  posix_spawn_file_actions_adddup2(&fa, err_w.fd, 2);
  posix_spawn_file_actions_adddup2(&fa, memfd, 3);
  std::vector<char *> av;
  for (const auto &a : argv) av.push_back(const_cast<char *>(a.c_str()));
  av.push_back(nullptr);
  pid_t pid = -1;
  const int rc = ::posix_spawn(&pid, argv[0].c_str(), &fa, nullptr, av.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  out_w.reset();
  err_w.reset();
  if (rc != 0) return err = "cannot run " + argv[0] + ": " + std::strerror(rc), false;
  ::fcntl(out_r.fd, F_SETFL, O_NONBLOCK);
  ::fcntl(err_r.fd, F_SETFL, O_NONBLOCK);
  bool out_open = true, err_open = true, stopped = false, timed_out = false;
  std::vector<char> buf(1 << 20);
  while (out_open || err_open) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    if (left <= 0) {
      timed_out = true;
      break;
    }
    pollfd p[2];
    int n = 0;
    if (out_open) p[n++] = {out_r.fd, POLLIN, 0};
    if (err_open) p[n++] = {err_r.fd, POLLIN, 0};
    const int r = ::poll(p, static_cast<nfds_t>(n), static_cast<int>(std::min<long long>(left, INT_MAX)));
    if (r < 0 && errno != EINTR) break;
    for (int i = 0; i < n; ++i) {
      if (!(p[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      const bool is_out = p[i].fd == out_r.fd;
      const ssize_t got = ::read(p[i].fd, buf.data(), buf.size());
      if (got > 0) {
        if (is_out) {
          if (!stopped && !on_out(buf.data(), static_cast<size_t>(got))) {
            stopped = true;  // the consumer has what it needs: stop the child
            ::kill(pid, SIGKILL);
          }
        } else {
          stderr_tail.append(buf.data(), static_cast<size_t>(got));
          if (stderr_tail.size() > 4096) stderr_tail.erase(0, stderr_tail.size() - 4096);
        }
      } else if (got == 0 || (errno != EAGAIN && errno != EINTR)) {
        (is_out ? out_open : err_open) = false;
      }
    }
  }
  if (timed_out) ::kill(pid, SIGKILL);
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  exit_ok = stopped || (WIFEXITED(status) && WEXITSTATUS(status) == 0);
  if (timed_out) return err = "video decoding took longer than " + std::string("the deadline"), false;
  return true;
}

std::string last_line(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  const size_t nl = s.rfind('\n');
  return nl == std::string::npos ? s : s.substr(nl + 1);
}

double rational(const std::string *s) {
  if (!s) return 0;
  const size_t sl = s->find('/');
  const double a = std::atof(s->c_str());
  if (sl == std::string::npos) return a;
  const double b = std::atof(s->c_str() + sl + 1);
  return b > 0 ? a / b : 0;
}

double number_of(const json::Value *v) {
  if (!v) return 0;
  if (v->is_number()) return v->num;
  if (v->is_string()) return std::atof(v->str.c_str());
  return 0;
}

// ffmpeg's select expression over a frame set: its eq(n,i) terms summed as a balanced tree. A flat a+b+c+... sum
// nests one parser level per term and ffmpeg refuses it past ~100 terms ("Error while parsing expression"), while the
// sampling takes up to 768 frames; the tree nests log2(terms) levels.
void append_select_sum(std::span<const int64_t> frames, std::string &out) {
  if (frames.size() == 1) {
    out += "eq(n\\," + std::to_string(frames[0]) + ")";
    return;
  }
  const size_t half = frames.size() / 2;
  out += '(';
  append_select_sum(frames.first(half), out);
  out += '+';
  append_select_sum(frames.subspan(half), out);
  out += ')';
}


// ---- Tiled (grid) stills: the Tile Grid stream-group route of decode_image_ffmpeg --------------------------
//
// ffmpeg's mov demuxer reads a tiled HEIF/AVIF as one video stream per tile plus a "Tile Grid" stream group
// whose JSON carries the composite geometry: the canvas (coded_width x coded_height), the declared output
// window (width x height at horizontal_offset, vertical_offset) and one placement per tile (subcomponents:
// stream_index + tile_horizontal_offset / tile_vertical_offset). The compositor lays the tiles out with
// xstack, crops to the window, and applies the grid item's rotation itself -- ffmpeg ignores the HEIF irot
// property, so the angle is read from the file's own boxes (bmff::irot_angle below).

struct TileGroup {
  int coded_w = 0, coded_h = 0;  // the canvas
  int w = 0, h = 0;              // the declared output window inside the canvas
  int ox = 0, oy = 0;            // the window's origin in the canvas
  int stack_w = 0, stack_h = 0;  // what the tiles span once placed (xstack's output: last tiles may overhang the canvas)
  std::vector<int> video_of;     // per tile: its stream's ordinal among the file's video streams
  std::vector<int> tx, ty;       // per tile: its placement on the canvas
};

// A geometry field of the probe as an int in [lo, INT_MAX], or false when it is absent, not a finite whole
// number, or out of range. Casting an out-of-range double to int is undefined, so the range is checked on the
// double before the cast; the callers then add the results in int64_t, so no sum of two fields can wrap.
bool geometry_field(const json::Value *v, int lo, int &out) {
  if (!v) return false;
  const double d = number_of(v);
  if (!std::isfinite(d) || d != std::floor(d) || d < lo || d > INT_MAX) return false;
  out = static_cast<int>(d);
  return true;
}

// The Tile Grid group of a probe result, or false when there is none or its geometry cannot be used (the
// caller then refuses the file as before). A subcomponent's stream_index is a position in the group's own
// stream list -- each entry of that list carries the file-global stream index (a real capture's thumbnail
// group enumerates 0..3 for members at globals 49..52) -- and the compositor addresses streams by their
// ordinal among the video ones ([0:v:k]), so a member that is not a video stream, or an index the group or
// the file does not have, makes the whole group unusable.
bool parse_tile_group(const json::Value &probe, std::span<const json::Value> streams, TileGroup &out) {
  const json::Value *groups = probe.get_array("stream_groups");
  if (!groups) return false;
  const json::Value *group = nullptr;
  for (const json::Value &g : groups->arr)
    if (const std::string *t = g.get_string("type"); t && *t == "Tile Grid") {
      if (!group) group = &g;  // the first grid, until a default-flagged one replaces it
      // A capture may store a thumbnail as a grid of its own small size (the real ones do): the
      // default-flagged group is the image proper and must win over whichever grid comes first.
      const json::Value *disp = g.get_object("disposition");
      const json::Value *dflt = disp ? disp->get("default") : nullptr;
      if (dflt && number_of(dflt) > 0) {
        group = &g;
        break;
      }
    }
  if (!group) return false;
  const json::Value *comps = group->get_array("components");
  if (!comps || comps->arr.empty()) return false;
  const json::Value &c = comps->arr[0];
  // sizes are at least 1 and offsets at least 0: a negative offset is non-conformant and would end up as a huge
  // placement in the filter graph
  if (!geometry_field(c.get("coded_width"), 1, out.coded_w) || !geometry_field(c.get("coded_height"), 1, out.coded_h) ||
      !geometry_field(c.get("width"), 1, out.w) || !geometry_field(c.get("height"), 1, out.h) ||
      !geometry_field(c.get("horizontal_offset"), 0, out.ox) || !geometry_field(c.get("vertical_offset"), 0, out.oy))
    return false;
  const json::Value *subs = c.get_array("subcomponents");
  if (!subs || subs->arr.empty()) return false;
  // the window must sit inside the canvas; summed in int64_t, so an offset near INT_MAX cannot wrap past the check
  if (static_cast<int64_t>(out.ox) + out.w > out.coded_w || static_cast<int64_t>(out.oy) + out.h > out.coded_h) return false;
  int64_t stack_w = 0, stack_h = 0;
  const json::Value *gstreams = group->get_array("streams");
  for (const json::Value &s : subs->arr) {
    const json::Value *si = s.get("stream_index");
    if (!si || !gstreams) return false;
    const int64_t pos = static_cast<int64_t>(number_of(si));
    if (pos < 0 || pos >= static_cast<int64_t>(gstreams->arr.size())) return false;
    const json::Value *gidx = gstreams->arr[static_cast<size_t>(pos)].get("index");
    if (!gidx) return false;
    const int64_t idx = static_cast<int64_t>(number_of(gidx));
    if (idx < 0 || idx >= static_cast<int64_t>(streams.size())) return false;
    int ordinal = 0;
    for (size_t k = 0; k < static_cast<size_t>(idx); ++k) {
      const std::string *ct = streams[k].get_string("codec_type");
      if (ct && *ct == "video") ++ordinal;
    }
    const json::Value &member = streams[static_cast<size_t>(idx)];
    const std::string *ct = member.get_string("codec_type");
    if (!ct || *ct != "video") return false;
    // a tile starts inside the canvas (only the last row and column may overhang it), and its own size bounds
    // what xstack allocates: the span of all tiles is checked against the pixel cap with the canvas
    int tx = 0, ty = 0, tw = 0, th = 0;
    if (!geometry_field(s.get("tile_horizontal_offset"), 0, tx) || !geometry_field(s.get("tile_vertical_offset"), 0, ty) ||
        !geometry_field(member.get("width"), 1, tw) || !geometry_field(member.get("height"), 1, th))
      return false;
    if (tx >= out.coded_w || ty >= out.coded_h) return false;
    stack_w = std::max(stack_w, static_cast<int64_t>(tx) + tw);
    stack_h = std::max(stack_h, static_cast<int64_t>(ty) + th);
    out.video_of.push_back(ordinal);
    out.tx.push_back(tx);
    out.ty.push_back(ty);
  }
  // the crop reads the window out of the placed tiles, so they must cover it; each span is below
  // 2 * INT_MAX here and is narrowed only once it is known to fit
  if (stack_w < static_cast<int64_t>(out.ox) + out.w || stack_h < static_cast<int64_t>(out.oy) + out.h) return false;
  if (stack_w > INT_MAX || stack_h > INT_MAX) return false;
  out.stack_w = static_cast<int>(stack_w);
  out.stack_h = static_cast<int>(stack_h);
  return true;
}

namespace bmff {
// Big-endian reads over a byte range, every one bounds-checked: a short file or a truncated box yields false
// instead of running off the buffer.
inline bool u8(std::string_view b, size_t &p, uint8_t &out) {
  if (p + 1 > b.size()) return false;
  out = static_cast<uint8_t>(b[p++]);
  return true;
}
inline bool u16(std::string_view b, size_t &p, uint16_t &out) {
  if (p + 2 > b.size()) return false;
  out = static_cast<uint16_t>((static_cast<unsigned>(static_cast<unsigned char>(b[p])) << 8) |
                              static_cast<unsigned char>(b[p + 1]));
  p += 2;
  return true;
}
inline bool u32(std::string_view b, size_t &p, uint32_t &out) {
  if (p + 4 > b.size()) return false;
  out = static_cast<uint32_t>(static_cast<unsigned char>(b[p])) << 24 |
        static_cast<uint32_t>(static_cast<unsigned char>(b[p + 1])) << 16 |
        static_cast<uint32_t>(static_cast<unsigned char>(b[p + 2])) << 8 |
        static_cast<uint32_t>(static_cast<unsigned char>(b[p + 3]));
  p += 4;
  return true;
}
// One box at pos: its type, the offset its body starts at and the offset it ends at. A size running past the
// buffer (or smaller than the header) clamps the box to the buffer's end, so a truncated file walks to its
// end instead of off it; size 0 spans to the end per ISO BMFF; size 1 (64-bit largesize) is not accepted --
// nothing this family writes uses it.
inline bool box(std::string_view b, size_t pos, size_t end, std::string_view &type, size_t &body, size_t &stop) {
  if (pos + 8 > end) return false;
  const size_t p0 = pos;
  uint32_t size = 0;
  if (!u32(b, pos, size)) return false;  // pos is now past the size field
  type = b.substr(pos, 4);
  pos += 4;  // past the type: the body starts here
  if (size == 1) return false;
  if (size == 0) {
    body = pos;
    stop = end;
  } else {
    body = pos;
    stop = (size < 8 || static_cast<size_t>(size) > end - p0) ? end : p0 + size;
  }
  if (body > stop) body = stop;
  return true;
}

// The grid item's rotation angle -- irot counts counter-clockwise quarter turns (ISO 23008-12) -- read from
// the file's own boxes: pitm gives the primary (grid) item, ipma maps it to its properties in ipco, and the
// irot property's payload ends with the angle. 0 when there is none or the boxes cannot be read. Truncation
// is tolerated everywhere: real captures write the irot as a bare angle byte (a box whose payload is shorter
// than its header claims), so every read clamps to what is there and the angle is the payload's last byte.
inline int irot_angle(std::string_view b) {
  const size_t n = b.size();
  std::string_view t;
  size_t body, stop;
  // the top-level meta box (a FullBox: version + flags, then children)
  size_t pos = 0, meta_body = 0, meta_end = 0;
  bool have_meta = false;
  while (box(b, pos, n, t, body, stop)) {
    if (t == "meta") {
      meta_body = body + 4;
      if (meta_body > stop) meta_body = stop;
      meta_end = stop;
      have_meta = true;
      break;
    }
    pos = stop;
  }
  if (!have_meta) return 0;
  uint32_t pitm_id = 0;
  bool have_pitm = false;
  std::vector<std::pair<std::string_view, std::pair<size_t, size_t>>> props;  // type, payload range
  std::vector<std::pair<uint32_t, std::vector<uint8_t>>> assoc;               // item ID, property indices
  pos = meta_body;
  while (box(b, pos, meta_end, t, body, stop)) {
    if (t == "pitm") {
      size_t p = body;
      uint8_t ver = 0;
      uint32_t id = 0;
      bool okid = false;
      if (u8(b, p, ver)) {
        p += 3;  // flags
        if (ver == 0) {
          uint16_t id16 = 0;
          okid = u16(b, p, id16);
          id = id16;
        } else {
          okid = u32(b, p, id);
        }
      }
      if (okid) {
        pitm_id = id;
        have_pitm = true;
      }
    } else if (t == "iprp") {
      size_t q = body;
      std::string_view pt;
      size_t pbody, pstop;
      while (box(b, q, stop, pt, pbody, pstop)) {
        if (pt == "ipco") {
          size_t r = pbody;
          std::string_view ct;
          size_t cbody, cstop;
          while (box(b, r, pstop, ct, cbody, cstop)) {
            props.push_back({ct, {cbody, cstop}});
            r = cstop;
          }
        } else if (pt == "ipma") {
          size_t p = pbody;
          uint8_t ver = 0;
          if (p + 4 <= pstop) {
            ver = static_cast<uint8_t>(b[p]);
            p += 4;  // version + flags
            uint32_t count = 0;
            if (u32(b, p, count)) {
              for (uint32_t i = 0; i < count && p < pstop; ++i) {
                uint32_t item = 0;
                if (ver == 0) {
                  uint16_t it16 = 0;
                  if (!u16(b, p, it16)) break;
                  item = it16;
                } else if (!u32(b, p, item)) break;
                uint8_t ac = 0;
                if (!u8(b, p, ac)) break;
                std::vector<uint8_t> a;
                a.reserve(ac);
                bool bad = false;
                for (uint8_t k = 0; k < ac; ++k) {
                  uint8_t byte = 0;
                  if (!u8(b, p, byte)) {
                    bad = true;
                    break;
                  }
                  a.push_back(static_cast<uint8_t>(byte & 0x7F));  // the high bit marks an essential property
                }
                if (bad) break;
                assoc.push_back({item, std::move(a)});
              }
            }
          }
        }
        q = pstop;
      }
    }
    pos = stop;
  }
  if (!have_pitm) return 0;
  for (const auto &[item, a] : assoc) {
    if (item != pitm_id) continue;
    for (uint8_t idx : a) {
      if (idx == 0 || static_cast<size_t>(idx) > props.size()) continue;
      const auto &[pt, range] = props[idx - 1];
      if (pt == "irot") return range.first < range.second ? static_cast<uint8_t>(b[range.second - 1]) & 3 : 0;
    }
  }
  return 0;
}
}  // namespace bmff

// Rotates a decoded image counter-clockwise by quarter turns (the irot convention: 1 = 90 degrees CCW).
void rotate_ccw(Image &im, int quarters) {
  quarters &= 3;
  if (quarters == 0 || im.w <= 0 || im.h <= 0) return;
  const int w = im.w, h = im.h;
  Image r;
  r.w = quarters & 1 ? h : w;
  r.h = quarters & 1 ? w : h;
  r.rgb.assign(im.rgb.size(), 0);
  for (int y = 0; y < r.h; ++y) {
    for (int x = 0; x < r.w; ++x) {
      int sy, sx;
      if (quarters == 1) {         // dst(y, x) = src(x, w - 1 - y)
        sy = x;
        sx = w - 1 - y;
      } else if (quarters == 2) {  // dst(y, x) = src(h - 1 - y, w - 1 - x)
        sy = h - 1 - y;
        sx = w - 1 - x;
      } else {                     // dst(y, x) = src(h - 1 - x, y)
        sy = h - 1 - x;
        sx = y;
      }
      const size_t s = 3 * (static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(sx));
      const size_t d = 3 * (static_cast<size_t>(y) * static_cast<size_t>(r.w) + static_cast<size_t>(x));
      r.rgb[d] = im.rgb[s];
      r.rgb[d + 1] = im.rgb[s + 1];
      r.rgb[d + 2] = im.rgb[s + 2];
    }
  }
  im = std::move(r);
}

// Composites a Tile Grid group: one ffmpeg run lays the tiles out with xstack, crops to the declared window
// and writes a PNG (the same pixel rules as every other image), then the grid item's irot rotation is applied
// here -- ffmpeg ignores that property. The same hardening as the plain path: file-only protocol whitelist,
// forced demuxer, the shared deadline, the allocation backstop, and the pixel cap on both the canvas and the
// span of the placed tiles, which is what xstack allocates for.
bool compose_tile_grid(const std::string &bytes, const VideoTools &tools, double timeout_s, Clock::time_point deadline,
                       int memfd, const std::string &demuxer, const TileGroup &g, Image &out, std::string &err) {
  if (static_cast<int64_t>(g.coded_w) * g.coded_h > kImageMaxPixels)
    return err = "image too large (" + std::to_string(g.coded_w) + " x " + std::to_string(g.coded_h) + " pixels)", false;
  if (static_cast<int64_t>(g.stack_w) * g.stack_h > kImageMaxPixels)
    return err = "image too large (" + std::to_string(g.stack_w) + " x " + std::to_string(g.stack_h) + " pixels)", false;
  std::string fc;
  std::vector<std::string> chain;  // the filters after the input labels, joined with ","
  if (g.video_of.size() == 1) {
    // xstack takes at least 2 inputs (inputs=1 is out of range and fails the graph): a one-tile grid is its tile,
    // padded to its placement when that is not the origin
    fc += "[0:v:" + std::to_string(g.video_of[0]) + "]";
    if (g.tx[0] != 0 || g.ty[0] != 0)
      chain.push_back("pad=" + std::to_string(g.stack_w) + ":" + std::to_string(g.stack_h) + ":" + std::to_string(g.tx[0]) + ":" +
                      std::to_string(g.ty[0]));
  } else {
    for (int ord : g.video_of) fc += "[0:v:" + std::to_string(ord) + "]";
    std::string xs = "xstack=inputs=" + std::to_string(g.video_of.size()) + ":layout=";
    for (size_t i = 0; i < g.tx.size(); ++i) {
      if (i) xs += "|";
      xs += std::to_string(g.tx[i]) + "_" + std::to_string(g.ty[i]);
    }
    chain.push_back(std::move(xs));
  }
  if (g.w != g.stack_w || g.h != g.stack_h || g.ox != 0 || g.oy != 0)
    chain.push_back("crop=" + std::to_string(g.w) + ":" + std::to_string(g.h) + ":" + std::to_string(g.ox) + ":" + std::to_string(g.oy));
  if (chain.empty()) chain.push_back("null");
  for (size_t i = 0; i < chain.size(); ++i) fc += (i ? "," : "") + chain[i];
  fc += "[v]";
  const std::vector<std::string> argv = {tools.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                                         "-protocol_whitelist", kProtocolWhitelist, "-max_alloc", "8589934592",
                                         "-f", demuxer,
                                         "-i", "/proc/self/fd/3", "-filter_complex", fc, "-map", "[v]",
                                         "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"};
  std::string png, tail;
  bool ok = false, stop = false;
  if (!run(argv, memfd, deadline,
           [&](const char *p, size_t n) {
             png.append(p, n);
             if (png.size() >= (512u << 20)) { stop = true; return false; }  // 512 MiB of PNG is far past any real image
             return true;
           },
           tail, ok, err)) {
    if (err.find("deadline") != std::string::npos)
      err = "decoding the image took longer than " + std::to_string(static_cast<int>(timeout_s)) + " s";
    return false;
  }
  if (stop) return err = "the image is too large to decode", false;
  if (!ok || png.empty()) return err = "the image cannot be decoded" + (tail.empty() ? std::string() : ": " + last_line(tail)), false;
  // the PNG ffmpeg wrote goes back through the native decoder: the same pixels rules as a PNG upload
  if (!decode_image(reinterpret_cast<const uint8_t *>(png.data()), png.size(), out, err)) return false;
  rotate_ccw(out, bmff::irot_angle(bytes));
  return true;
}

}  // namespace

std::vector<std::string> ffmpeg_install_paths() {
  std::vector<std::string> out = {"/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/ffmpeg/bin/ffmpeg", "/snap/bin/ffmpeg"};
  if (const char *home = std::getenv("HOME")) {  // static builds unpacked under ~/bin, ~/.local/bin or ~/.hermes/tools/<name>/bin
    const std::string h = home;
    out.push_back(h + "/bin/ffmpeg");
    out.push_back(h + "/.local/bin/ffmpeg");
    std::error_code ec;
    std::vector<std::string> tools;
    for (const auto &e : std::filesystem::directory_iterator(h + "/.hermes/tools", ec)) tools.push_back((e.path() / "bin" / "ffmpeg").string());
    std::sort(tools.begin(), tools.end());  // a stable order (the directory's own is not)
    out.insert(out.end(), tools.begin(), tools.end());
  }
  return out;
}

bool find_video_tools(const std::string &ffmpeg, VideoTools &out, std::string &why) {
  const std::string name = ffmpeg.empty() ? std::string(kDefaultFfmpeg) : ffmpeg;
  auto ffprobe_for = [](const std::string &ff) {  // beside it, else on PATH
    const std::string beside = ff.substr(0, ff.rfind('/') + 1) + "ffprobe";
    return executable(beside) ? beside : on_path("ffprobe");
  };
  out.ffmpeg = on_path(name);
  if (out.ffmpeg.empty() && name == kDefaultFfmpeg)  // the default name: the usual install places too (the first complete one)
    for (const std::string &p : ffmpeg_install_paths())
      if (executable(p) && !ffprobe_for(p).empty()) {
        out.ffmpeg = p;
        break;
      }
  if (out.ffmpeg.empty()) return why = "no ffmpeg executable (" + name + ") found: video input is off", false;
  out.ffprobe = ffprobe_for(out.ffmpeg);
  if (out.ffprobe.empty()) return why = "no ffprobe beside " + out.ffmpeg + " or on PATH: video input is off", false;
  return true;
}

bool probe_video(const std::string &bytes, const VideoTools &tools, double timeout_s, VideoInfo &out, std::string &err) {
  const std::string demuxer = forced_demuxer(bytes);
  if (demuxer.empty()) return err = "not a readable video: unsupported container", false;
  Fd mf;
  if (!memfile(bytes, mf, err)) return false;
  const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<long long>(timeout_s * 1000));
  std::string text, tail;
  bool ok = false;
  const std::vector<std::string> argv = {tools.ffprobe,
                                         "-v", "error",
                                         "-protocol_whitelist", kProtocolWhitelist,
                                         "-f", demuxer,
                                         "-select_streams", "v:0",
                                         "-show_entries",
                                         "stream=codec_name,width,height,nb_frames,avg_frame_rate,r_frame_rate,duration:"
                                         "stream_side_data=rotation:format=duration",
                                         "-of", "json",
                                         "/proc/self/fd/3"};
  if (!run(argv, mf.fd, deadline, [&](const char *p, size_t n) { text.append(p, n); return text.size() < (1u << 20); }, tail, ok, err)) return false;
  json::Value v;
  if (!ok || !json::parse(text, v)) return err = "not a readable video" + (tail.empty() ? std::string() : ": " + last_line(tail)), false;
  const json::Value *streams = v.get_array("streams");
  if (!streams || streams->arr.empty()) return err = "no video stream in the file", false;
  const json::Value &s = streams->arr[0];
  out.width = static_cast<int>(number_of(s.get("width")));
  out.height = static_cast<int>(number_of(s.get("height")));
  out.codec = s.get_string("codec_name") ? *s.get_string("codec_name") : "";
  // the frame rate: r_frame_rate, unless it is implausibly high next to a sane average
  const double r = rational(s.get_string("r_frame_rate")), avg = rational(s.get_string("avg_frame_rate"));
  out.fps = (avg > 0 && avg < 70 && r > 210) || r <= 0 ? avg : r;
  double dur = 0;
  if (const json::Value *fmt = v.get_object("format")) dur = number_of(fmt->get("duration"));
  if (dur <= 0) dur = number_of(s.get("duration"));
  out.duration = dur;
  out.total_frames = static_cast<int64_t>(number_of(s.get("nb_frames")));
  if (out.total_frames <= 0) out.total_frames = static_cast<int64_t>(std::floor(dur * out.fps + 0.5));
  if (const json::Value *sd = s.get_array("side_data_list"))
    for (const auto &e : sd->arr)
      if (const json::Value *rot = e.get("rotation")) out.rotation = ((static_cast<int>(number_of(rot)) % 360) + 360) % 360;
  if (out.width <= 0 || out.height <= 0 || out.fps <= 0 || out.total_frames <= 0)
    return err = "the video's size, frame rate or frame count cannot be read", false;
  return true;
}

bool decode_video_frames(const std::string &bytes, const VideoTools &tools, const std::vector<int64_t> &indices, double timeout_s,
                         const std::function<bool(size_t, Image &&)> &on_frame, size_t &delivered, std::string &err) {
  delivered = 0;
  if (indices.empty()) return true;
  const std::string demuxer = forced_demuxer(bytes);
  if (demuxer.empty()) return err = "not a readable video: unsupported container", false;
  Fd mf;
  if (!memfile(bytes, mf, err)) return false;
  std::string sel = "select=";
  append_select_sum(indices, sel);
  const std::vector<std::string> argv = {tools.ffmpeg,
                                         "-nostdin", "-hide_banner", "-loglevel", "error",
                                         "-protocol_whitelist", kProtocolWhitelist,
                                         "-f", demuxer,
                                         "-i", "/proc/self/fd/3",
                                         "-map", "0:v:0", "-an", "-sn", "-dn",
                                         "-vf", sel,
                                         "-fps_mode", "passthrough",
                                         "-sws_flags", "bicubic", "-pix_fmt", "rgb24",
                                         "-c:v", "ppm", "-f", "image2pipe", "-"};
  const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<long long>(timeout_s * 1000));
  // incremental binary PPM reader: "P6" ws W ws H ws 255 one-ws, then W x H x 3 bytes
  std::string buf;
  bool bad = false, stop = false;
  auto parse = [&]() {
    for (;;) {
      size_t p = 0;
      int fields[3] = {0, 0, 0};
      if (buf.size() < 2) return;
      if (buf[0] != 'P' || buf[1] != '6') return void(bad = true);
      p = 2;
      for (int f = 0; f < 3; ++f) {
        while (p < buf.size() && std::isspace(static_cast<unsigned char>(buf[p]))) ++p;
        if (p >= buf.size()) return;
        int v = 0;
        size_t q = p;
        while (q < buf.size() && buf[q] >= '0' && buf[q] <= '9') v = v * 10 + (buf[q++] - '0');
        if (q >= buf.size()) return;
        if (q == p) return void(bad = true);
        fields[f] = v;
        p = q;
      }
      ++p;  // the single whitespace after maxval
      if (fields[2] != 255 || fields[0] <= 0 || fields[1] <= 0) return void(bad = true);
      const size_t need = static_cast<size_t>(fields[0]) * fields[1] * 3;
      if (buf.size() < p + need) return;
      Image im;
      im.w = fields[0], im.h = fields[1];
      im.rgb.assign(buf.begin() + static_cast<std::ptrdiff_t>(p), buf.begin() + static_cast<std::ptrdiff_t>(p + need));
      buf.erase(0, p + need);
      if (!on_frame(delivered++, std::move(im)) || delivered >= indices.size()) return void(stop = true);
    }
  };
  std::string tail;
  bool ok = false;
  if (!run(argv, mf.fd, deadline,
           [&](const char *p, size_t n) {
             buf.append(p, n);
             parse();
             return !bad && !stop;
           },
           tail, ok, err)) {
    if (err.find("deadline") != std::string::npos) err = "decoding the video took longer than " + std::to_string(static_cast<int>(timeout_s)) + " s";
    return false;
  }
  if (bad) return err = "the video decoder wrote an unexpected frame format", false;
  if (!ok && delivered < indices.size()) return err = "the video cannot be decoded" + (tail.empty() ? std::string() : ": " + last_line(tail)), false;
  return true;
}

bool decode_image_ffmpeg(const std::string &bytes, const VideoTools &tools, double timeout_s, Image &out, std::string &err) {
  // the same hardening as the video path (ISSUE-9 item 3): a file-only protocol whitelist on both argvs and a
  // demuxer forced from the file's first bytes, so the uploaded bytes cannot make ffmpeg open network or nested
  // protocols or autodetect a playlist format (HLS, concat)
  const std::string demuxer = forced_image_demuxer(bytes);
  if (demuxer.empty()) return err = "not a readable image: unsupported format", false;
  // One budget and one memfile for probe then decode. The pixel cap is only as strong as the probe behind it, so the
  // probe is no longer best-effort: an image ffprobe cannot size — or that times out — is refused here, before ffmpeg
  // allocates for it, instead of being handed to the decoder with no cap applied. Probe and decode share the one
  // deadline, so the pair cannot run for twice timeout_s.
  Fd mf;
  if (!memfile(bytes, mf, err)) return false;
  const auto deadline = Clock::now() + std::chrono::milliseconds(static_cast<long long>(timeout_s * 1000));
  // the probe: width and height are mandatory
  {
    std::string text, ptail, perr;
    bool pok = false;
    const std::vector<std::string> pargv = {tools.ffprobe, "-v", "error", "-protocol_whitelist", kProtocolWhitelist,
                                            "-f", demuxer,
                                            "-show_entries", "stream=codec_type,width,height:stream_disposition=default:stream_groups",
                                            "-of", "json", "/proc/self/fd/3"};
    if (!run(pargv, mf.fd, deadline, [&](const char *p, size_t n) { text.append(p, n); return text.size() < (1u << 20); }, ptail, pok, perr)) {
      if (perr.find("deadline") != std::string::npos)
        return err = "probing the image took longer than " + std::to_string(static_cast<int>(timeout_s)) + " s", false;
      // the reason: the child's stderr tail, or — when no child ever ran — the spawn failure itself, as the decode
      // phase carries run()'s error through
      const std::string reason = ptail.empty() ? perr : last_line(ptail);
      return err = "the image could not be probed" + (reason.empty() ? std::string() : ": " + reason), false;
    }
    json::Value v;
    if (!pok || !json::parse(text, v)) return err = "the image could not be probed: the stream is unreadable", false;
    const json::Value *streams = v.get_array("streams");
    if (!streams || streams->arr.empty()) return err = "the image could not be probed: no video stream", false;
    // The stream to decode: the one flagged default, else the only video stream. A file with several video
    // streams and no default is a grid (a tiled image): when ffprobe reports a Tile Grid stream group the
    // compositor assembles it from the group's tiles, and otherwise ffmpeg would silently return one tile,
    // so the file is refused.
    int video_streams = 0;
    const json::Value *primary = nullptr, *only_video = nullptr;
    for (const json::Value &s : streams->arr) {
      const std::string *ct = s.get_string("codec_type");
      if (!ct || *ct != "video") continue;
      ++video_streams;
      only_video = &s;
      const json::Value *disp = s.get_object("disposition");
      const json::Value *dflt = disp ? disp->get("default") : nullptr;
      if (dflt && number_of(dflt) > 0 && !primary) primary = &s;
    }
    if (!primary) {
      if (video_streams > 1) {
        // Several video streams and no default: a tiled (grid) image when ffprobe reports a Tile Grid stream
        // group -- the compositor assembles it from the group's tiles -- and a refusal otherwise, rather than
        // letting ffmpeg silently return one tile.
        TileGroup g;
        if (parse_tile_group(v, streams->arr, g))
          return compose_tile_grid(bytes, tools, timeout_s, deadline, mf.fd, demuxer, g, out, err);
        return err = "tiled (grid) images are not supported", false;
      }
      primary = only_video ? only_video : &streams->arr[0];  // one stream, or none typed: the first, as before
    }
    const int w = static_cast<int>(number_of(primary->get("width")));
    const int h = static_cast<int>(number_of(primary->get("height")));
    if (w <= 0 || h <= 0) return err = "the image could not be probed: its dimensions are unknown", false;
    if (static_cast<int64_t>(w) * h > kImageMaxPixels)
      return err = "image too large (" + std::to_string(w) + " x " + std::to_string(h) + " pixels)", false;
  }
  // the decode, inside the same budget. -max_alloc is a backstop: the cap above bounds the dimensions, and this bounds
  // any single block ffmpeg allocates for them — set far past the largest image the cap allows, so it never refuses one
  std::string png, tail;
  bool ok = false, stop = false;
  const std::vector<std::string> argv = {tools.ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                                         "-protocol_whitelist", kProtocolWhitelist, "-max_alloc", "8589934592",
                                         "-f", demuxer,
                                         "-i", "/proc/self/fd/3", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"};
  if (!run(argv, mf.fd, deadline,
           [&](const char *p, size_t n) {
             png.append(p, n);
             if (png.size() >= (512u << 20)) { stop = true; return false; }  // 512 MiB of PNG is far past any real image
             return true;
           },
           tail, ok, err)) {
    if (err.find("deadline") != std::string::npos)
      err = "decoding the image took longer than " + std::to_string(static_cast<int>(timeout_s)) + " s";
    return false;
  }
  if (stop) return err = "the image is too large to decode", false;
  if (!ok || png.empty()) return err = "the image cannot be decoded" + (tail.empty() ? std::string() : ": " + last_line(tail)), false;
  // the PNG ffmpeg wrote goes back through the native decoder: the same pixels rules as a PNG upload
  return decode_image(reinterpret_cast<const uint8_t *>(png.data()), png.size(), out, err);
}

std::string data_url_type(const std::string &url) {
  if (url.rfind("data:", 0) != 0) return {};
  const size_t end = url.find_first_of(";,", 5);
  std::string t = url.substr(5, end == std::string::npos ? std::string::npos : end - 5);
  for (char &c : t) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return t;
}

}  // namespace xenithium:util
