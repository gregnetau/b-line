// Xenithium · ds41: the Engram tables as a RowSource, read in place with model::RowReader (c360, ds41-ready). Host only.
// Two readers per layer, both over the table's safetensors file: the e4m3 weight rows (256 B) and the e8m0 scale rows (8 B). engram.json
// (converter output) names the files and the data offsets; the 2 x 95 GiB tables are never copied. XEN_DS41_ENGRAM_RESIDENT=1 would pin them in host RAM
// (make_resident, like Qwen4's PLE table: 190 GiB, only with RAM to spare - octo has about 500 GiB but the expert tier wants most of it, see docs/ds41/PRESETS.md).
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "engram_flow.hpp"
#include "xenithium/model/row_reader.hpp"

namespace xenithium::ds41::engram {

// Everything engram.json holds that the flow needs.
struct Plan {
  std::vector<int> layers;
  std::vector<int64_t> rows, primes, multipliers, token_map;
  int64_t pad = 2, compressed_vocab = 0;
  struct File {
    std::string path;
    uint64_t w_off = 0, s_off = 0;  // absolute file offsets of the weight / scale rows (header base + data_offsets[0])
    int64_t rows = 0;
  };
  std::vector<File> files;  // per layer, same order as `layers`; an empty path = the table is not on this disk
  static Plan load(const std::string &engram_json, bool layer1_only = false);  // throws std::runtime_error with the reason
};

class FileRows : public RowSource {
 public:
  FileRows(const Plan &p, const Geometry &g, int threads);
  void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) override;
  int64_t rows(int layer) const override;
  // XEN_DS41_ENGRAM_RESIDENT=1 path: copy the tables into host memory (refused below table + reserve of MemAvailable)
  size_t make_resident(uint64_t reserve_bytes, int threads);

 private:
  std::vector<int> layers_;
  std::vector<std::unique_ptr<model::RowReader>> w_, s_;
};

}  // namespace xenithium::ds41::engram
