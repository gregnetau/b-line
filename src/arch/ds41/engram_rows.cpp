// Xenithium · ds41: engram.json -> Plan, and the RowReader-backed RowSource. See engram_rows.hpp. Host only.
#include "engram_rows.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::ds41::engram {

namespace {
using json::Value;
std::vector<int64_t> ints(const Value *v, const char *what) {
  if (!v || !v->is_array()) throw std::runtime_error(std::string("engram.json: ") + what + " is missing or not an array");
  std::vector<int64_t> o;
  o.reserve(v->arr.size());
  for (const Value &x : v->arr) {
    if (!x.is_int()) throw std::runtime_error(std::string("engram.json: ") + what + " holds a non-integer");
    o.push_back(std::stoll(x.str));
  }
  return o;
}
int64_t one_int(const Value &o, const char *k) {
  const Value *v = o.get(k);
  if (!v || !v->is_int()) throw std::runtime_error(std::string("engram.json: ") + k + " is missing or not an integer");
  return std::stoll(v->str);
}
}  // namespace

Plan Plan::load(const std::string &path, bool layer1_only) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("engram.json: cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  Value j;
  std::string err;
  if (!json::parse(ss.str(), j, &err)) throw std::runtime_error("engram.json: " + err);
  const Value *fmt = j.get("format");
  if (!fmt || !fmt->is_string() || fmt->str != "ds41-engram-v1") throw std::runtime_error("engram.json: format is not ds41-engram-v1");
  if (one_int(j, "row_bytes") != 264) throw std::runtime_error("engram.json: row_bytes is not 264 (e4m3 x 256 + e8m0 x 8)");
  Plan p;
  for (int64_t x : ints(j.get("layer_ids"), "layer_ids")) p.layers.push_back(static_cast<int>(x));
  p.rows = ints(j.get("rows"), "rows");
  p.primes = ints(j.get("primes"), "primes");
  p.multipliers = ints(j.get("multipliers"), "multipliers");
  p.token_map = ints(j.get("token_map"), "token_map");
  p.pad = one_int(j, "pad_id");
  p.compressed_vocab = one_int(j, "compressed_vocab_size");
  if (p.rows.size() != p.layers.size()) throw std::runtime_error("engram.json: rows does not match layer_ids");
  for (int64_t m : p.token_map)
    if (m < -1 || m >= p.compressed_vocab) throw std::runtime_error("engram.json: token_map holds an id outside the compressed vocabulary");
  if (layer1_only) {
    size_t l1_idx = p.layers.size();
    for (size_t i = 0; i < p.layers.size(); ++i) {
      if (p.layers[i] == 1) {
        l1_idx = i;
        break;
      }
    }
    if (l1_idx == p.layers.size()) throw std::runtime_error("engram.json: layer1_only requested but layer 1 is not in layer_ids");
    const size_t nl = p.layers.size();
    if (nl == 0 || p.primes.size() % nl != 0 || p.multipliers.size() % nl != 0)
      throw std::runtime_error("engram.json: primes/multipliers size is not divisible by layer_ids count");
    const size_t primes_per_layer = p.primes.size() / nl;
    const size_t mult_per_layer = p.multipliers.size() / nl;
    p.layers = {1};
    p.rows = {p.rows[l1_idx]};
    p.primes.assign(p.primes.begin() + static_cast<std::ptrdiff_t>(l1_idx * primes_per_layer),
                    p.primes.begin() + static_cast<std::ptrdiff_t>((l1_idx + 1) * primes_per_layer));
    p.multipliers.assign(p.multipliers.begin() + static_cast<std::ptrdiff_t>(l1_idx * mult_per_layer),
                         p.multipliers.begin() + static_cast<std::ptrdiff_t>((l1_idx + 1) * mult_per_layer));
  }
  const Value *tabs = j.get_object("tables_in_place");
  if (!tabs) throw std::runtime_error("engram.json: tables_in_place missing");
  for (size_t i = 0; i < p.layers.size(); ++i) {
    File fl;
    fl.rows = p.rows[i];
    const Value *t = tabs->get(std::to_string(p.layers[i]));
    if (!t) throw std::runtime_error("engram.json: no table entry for layer " + std::to_string(p.layers[i]));
    const Value *miss = t->get("missing");
    if (!(miss && miss->is_bool() && miss->b)) {
      const std::string *pa = t->get_string("path");
      const Value *ts = t->get_object("tensors");
      if (!pa || !ts) throw std::runtime_error("engram.json: table entry of layer " + std::to_string(p.layers[i]) + " has no path / tensors");
      const std::string base = "layers." + std::to_string(p.layers[i]) + ".engram.embed.";
      const Value *tw = ts->get_object(base + "weight"), *tsc = ts->get_object(base + "scale");
      if (!tw || !tsc) throw std::runtime_error("engram.json: layer " + std::to_string(p.layers[i]) + " lacks embed.weight / embed.scale");
      const int64_t hb = one_int(*t, "header_bytes");
      auto off = [&](const Value *x, int64_t row_bytes, const char *nm) {
        const Value *d = x->get_array("data_offsets");
        if (!d || d->arr.size() != 2) throw std::runtime_error(std::string("engram.json: ") + nm + " data_offsets");
        const int64_t a = static_cast<int64_t>(d->arr[0].num), b = static_cast<int64_t>(d->arr[1].num);
        if (b - a != row_bytes * fl.rows) throw std::runtime_error(std::string("engram.json: ") + nm + " byte length is not rows x row bytes");
        return static_cast<uint64_t>(hb + a);
      };
      fl.path = *pa;
      fl.w_off = off(tw, 256, "embed.weight");
      fl.s_off = off(tsc, 8, "embed.scale");
    }
    p.files.push_back(std::move(fl));
  }
  return p;
}

FileRows::FileRows(const Plan &p, const Geometry &g, int threads) {
  g.check();
  for (size_t i = 0; i < p.layers.size(); ++i) {
    const Plan::File &f = p.files[i];
    if (f.path.empty()) throw std::runtime_error("engram: the table of layer " + std::to_string(p.layers[i]) + " is not on this disk");
    layers_.push_back(p.layers[i]);
    w_.push_back(std::make_unique<model::RowReader>(std::vector<model::RowReader::Segment>{{f.path, f.w_off, f.rows}}, static_cast<size_t>(g.row_w()), threads));
    s_.push_back(std::make_unique<model::RowReader>(std::vector<model::RowReader::Segment>{{f.path, f.s_off, f.rows}}, static_cast<size_t>(g.row_s()), threads));
  }
}

void FileRows::gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) {
  for (size_t i = 0; i < layers_.size(); ++i)
    if (layers_[i] == layer) {
      w_[i]->gather(ids, n, w);
      s_[i]->gather(ids, n, s);
      return;
    }
  throw std::out_of_range("engram: no table for layer " + std::to_string(layer));
}

int64_t FileRows::rows(int layer) const {
  for (size_t i = 0; i < layers_.size(); ++i)
    if (layers_[i] == layer) return w_[i]->rows();
  return 0;
}

size_t FileRows::make_resident(uint64_t reserve_bytes, int threads) {
  size_t b = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    b += w_[i]->make_resident(reserve_bytes, threads);
    b += s_[i]->make_resident(reserve_bytes, threads);
  }
  return b;
}

}  // namespace xenithium::ds41::engram
