// Offline single-sequence correctness and throughput runner. Job rows:
// name, input token count, output cap, mode (0 EOS, 1 fixed, 2 score, 3 check prefill, 4 check commits, 5 final prompt logits),
// depth (only with an MTP directory), token IDs.
#include "xenithium/arch/nemochonk/model.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
using namespace std;
static double now() {
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

#include <cmath>
#include <cstring>
#include <sstream>

static float bf16_to_f32_host(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static int run_flag_mode(int argc, char **argv) {
  std::string model_dir, capture_dir, jobs_path, drafter_dir, bench_prefill_csv, dump_logits_path;
  std::string kv_str = "int8-v4";
  int tp = 2, ctx = 16384, capture_align = 0, drafter_depth = 0, graphs = 1, bench_verify = 0;
  double drafter_cut = 0.0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&](const char *k) -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + k);
      return argv[++i];
    };
    if (a == "--model") model_dir = need("--model");
    else if (a == "--capture-dir") capture_dir = need("--capture-dir");
    else if (a == "--jobs") jobs_path = need("--jobs");
    else if (a == "--drafter" || a == "--drafter-model" || a == "--drafter-path") drafter_dir = need(a.c_str());
    else if (a == "--drafter-depth") drafter_depth = std::stoi(need("--drafter-depth"));
    else if (a == "--drafter-cut") drafter_cut = std::stod(need("--drafter-cut"));
    else if (a == "--tp") tp = std::stoi(need("--tp"));
    else if (a == "--kv") kv_str = need("--kv");
    else if (a == "--context") ctx = std::stoi(need("--context"));
    else if (a == "--graphs") graphs = std::stoi(need("--graphs"));
    else if (a == "--capture-align") capture_align = std::stoi(need("--capture-align"));
    else if (a == "--bench-verify") bench_verify = 1;
    else if (a == "--bench-prefill") bench_prefill_csv = need("--bench-prefill");
    else if (a == "--dump-logits") dump_logits_path = need("--dump-logits");
    else throw std::invalid_argument("unknown flag: " + a);
  }
  if (model_dir.empty()) throw std::invalid_argument("--model is required");
  if (tp != 1 && tp != 2 && tp != 4) throw std::invalid_argument("--tp must be 1, 2, or 4");
  const auto kv_mode = (kv_str == "int4")    ? xenithium::arch::nemochonk::KvMode::int4
                     : (kv_str == "int8-v4") ? xenithium::arch::nemochonk::KvMode::int8_v4
                     : (kv_str == "fp16")    ? xenithium::arch::nemochonk::KvMode::fp16
                                             : throw std::invalid_argument("--kv must be fp16, int8-v4, or int4");
  xenithium::nemochonk::DFlashParams dp;
  if (!drafter_dir.empty()) {
    dp.dir = drafter_dir;
    dp.depth = drafter_depth;
    dp.dense_bytes = 1;
    dp.cut = drafter_cut;
  }
  const double t_load0 = now();
  xenithium::nemochonk::Model native(model_dir, ctx, 0, graphs != 0, "", 0, kv_mode, 0, 1, false, tp, dp);
  printf("loaded model in %.2fs (tp=%d kv=%s ctx=%d dflash=%d depth=%d)\n",
         now() - t_load0, tp, kv_str.c_str(), ctx, native.has_dflash() ? 1 : 0, native.draft_depth(1));

  if (!bench_prefill_csv.empty()) {
    // Warmup 256 tokens so JIT/AOT pipelines and caches are hot
    std::vector<int32_t> warm(256);
    for (int i = 0; i < 256; ++i) warm[static_cast<size_t>(i)] = 100 + (i * 37) % 30000;
    native.begin(0);
    native.prefill(0, warm.data(), 256, -1);
    (void)native.prefill_pick();

    std::stringstream ss(bench_prefill_csv);
    std::string tok;
    bool dumped = false;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      const int L = std::stoi(tok);
      if (L <= 0) throw std::invalid_argument("--bench-prefill length must be > 0");
      std::vector<int32_t> ids(static_cast<size_t>(L));
      for (int i = 0; i < L; ++i) ids[static_cast<size_t>(i)] = 1000 + (i * 131 + 17) % 50000;
      native.begin(0);
      const double t0 = now();
      native.prefill(0, ids.data(), L, -1);
      const double t_pf = now() - t0;
      const int32_t pick = native.prefill_pick();
      const double t_all = now() - t0;
      printf("BENCH_PREFILL L=%d prefill_ms=%.2f prefill_tok_s=%.2f total_ms=%.2f total_tok_s=%.2f pick=%d\n",
             L, t_pf * 1e3, L / t_pf, t_all * 1e3, L / t_all, pick);
      fflush(stdout);
      if (!dump_logits_path.empty() && !dumped) {
        std::vector<float> logits;
        native.prefill_logits(logits);
        std::ofstream lf(dump_logits_path, std::ios::binary);
        lf.write(reinterpret_cast<const char *>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        printf("DUMPED_LOGITS path=%s count=%zu pick=%d\n", dump_logits_path.c_str(), logits.size(), pick);
        dumped = true;
      }
    }
    return 0;
  }

  if (!capture_dir.empty()) {
    if (jobs_path.empty()) throw std::invalid_argument("--capture-dir requires --jobs TSV");
    std::filesystem::create_directories(capture_dir);
    std::ifstream jf(jobs_path);
    if (!jf) throw std::invalid_argument("cannot open --jobs " + jobs_path);
    native.capture_enable(true);
    std::string line;
    int done = 0;
    const int H = 3072, V = 262144;
    while (std::getline(jf, line)) {
      if (line.empty() || line[0] == '#') continue;
      // Format: name \t prompt_len \t id0,id1,id2,...
      const size_t t1 = line.find('\t');
      const size_t t2 = (t1 == std::string::npos) ? std::string::npos : line.find('\t', t1 + 1);
      if (t1 == std::string::npos || t2 == std::string::npos) throw std::invalid_argument("bad TSV line");
      const std::string name = line.substr(0, t1);
      const int prompt_len = std::stoi(line.substr(t1 + 1, t2 - t1 - 1));
      std::vector<int32_t> ids;
      std::stringstream ss(line.substr(t2 + 1));
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back(static_cast<int32_t>(std::stoi(tok)));
      }
      const int T = static_cast<int>(ids.size());
      if (T < 2 || T > ctx || prompt_len < 1 || prompt_len >= T)
        throw std::invalid_argument("invalid T/prompt_len for " + name);
      const std::string raw_path = capture_dir + "/" + name + ".raw";
      const std::string meta_path = capture_dir + "/" + name + ".json";
      if (std::filesystem::exists(raw_path) && std::filesystem::exists(meta_path)) {
        printf("[%s] exists, skipped\n", name.c_str());
        continue;
      }

      const double tc0 = now();
      std::vector<uint16_t> taps_all, head_all;
      std::vector<int32_t> picks_all;
      std::vector<float> logp_all;
      taps_all.reserve(size_t(T) * 5 * H);
      head_all.reserve(size_t(T) * H);
      picks_all.reserve(static_cast<size_t>(T));
      logp_all.reserve(static_cast<size_t>(T));

      native.begin(0);
      std::vector<uint16_t> tp_buf, hd_buf;
      std::vector<int32_t> pk_buf;
      std::vector<float> lp_buf;
      if (capture_align) {
        for (int at = 0; at < T; at += 16) {
          const int n = std::min(16, T - at);
          native.verify({{0, ids.data() + at, n, nullptr}});
          native.capture_take(n, tp_buf, hd_buf, &pk_buf, &lp_buf);
          taps_all.insert(taps_all.end(), tp_buf.begin(), tp_buf.end());
          head_all.insert(head_all.end(), hd_buf.begin(), hd_buf.end());
          picks_all.insert(picks_all.end(), pk_buf.begin(), pk_buf.end());
          logp_all.insert(logp_all.end(), lp_buf.begin(), lp_buf.end());
          std::vector<int32_t> acc_next(static_cast<size_t>(n));
          for (int r = 0; r < n; ++r)
            acc_next[static_cast<size_t>(r)] = (at + r + 1 < T) ? ids[static_cast<size_t>(at + r + 1)] : 0;
          native.accept({{n, acc_next.data(), 0, nullptr}});
        }
      } else {
        const int cstep = std::max(1, native.capture_chunk());
        for (int at = 0; at < T; at += cstep) {
          const int n = std::min(cstep, T - at);
          native.prefill(0, ids.data() + at, n, -1);
          native.capture_take(n, tp_buf, hd_buf, &pk_buf, &lp_buf);
          taps_all.insert(taps_all.end(), tp_buf.begin(), tp_buf.end());
          head_all.insert(head_all.end(), hd_buf.begin(), hd_buf.end());
          picks_all.insert(picks_all.end(), pk_buf.begin(), pk_buf.end());
          logp_all.insert(logp_all.end(), lp_buf.begin(), lp_buf.end());
        }
      }
      const double cap_ms = (now() - tc0) * 1e3;

      // Compute quality stats (argmax_match on reply tokens, hd_rms, tap_rms, finite check)
      int reply_checked = 0, reply_match = 0;
      for (int t = prompt_len - 1; t + 1 < T; ++t) {
        ++reply_checked;
        if (picks_all[static_cast<size_t>(t)] == ids[static_cast<size_t>(t + 1)]) ++reply_match;
      }
      double hd_sq = 0.0, tp_sq = 0.0;
      int non_finite = 0;
      for (uint16_t b : head_all) {
        const float v = bf16_to_f32_host(b);
        if (!std::isfinite(v)) ++non_finite;
        else hd_sq += double(v) * double(v);
      }
      for (uint16_t b : taps_all) {
        const float v = bf16_to_f32_host(b);
        if (!std::isfinite(v)) ++non_finite;
        else tp_sq += double(v) * double(v);
      }
      const double hd_rms = std::sqrt(hd_sq / std::max<size_t>(1, head_all.size()));
      const double tp_rms = std::sqrt(tp_sq / std::max<size_t>(1, taps_all.size()));
      const double match_rate = reply_checked > 0 ? double(reply_match) / double(reply_checked) : 0.0;

      // Atomic write: NEMOCAP1 binary + JSON metadata
      const std::string tmp = raw_path + ".tmp";
      std::FILE *f = std::fopen(tmp.c_str(), "wb");
      if (!f) throw std::runtime_error("cannot write " + tmp);
      const char magic[8] = {'N', 'E', 'M', 'O', 'C', 'A', 'P', '1'};
      const uint32_t hdr[6] = {static_cast<uint32_t>(T), static_cast<uint32_t>(prompt_len), static_cast<uint32_t>(H),
                               5u, static_cast<uint32_t>(V), static_cast<uint32_t>(T - prompt_len)};
      bool ok = std::fwrite(magic, 1, 8, f) == 8 && std::fwrite(hdr, 4, 6, f) == 6 &&
                std::fwrite(ids.data(), 4, ids.size(), f) == ids.size() &&
                std::fwrite(taps_all.data(), 2, taps_all.size(), f) == taps_all.size() &&
                std::fwrite(head_all.data(), 2, head_all.size(), f) == head_all.size() &&
                std::fwrite(picks_all.data(), 4, picks_all.size(), f) == picks_all.size() &&
                std::fwrite(logp_all.data(), 4, logp_all.size(), f) == logp_all.size();
      if (std::fclose(f) != 0) ok = false;
      if (!ok) throw std::runtime_error("short write on " + tmp);
      if (std::rename(tmp.c_str(), raw_path.c_str()) != 0) throw std::runtime_error("rename failed: " + raw_path);

      std::FILE *mf = std::fopen(meta_path.c_str(), "wb");
      if (!mf) throw std::runtime_error("cannot write " + meta_path);
      std::fprintf(mf,
                   "{\"name\":\"%s\",\"T\":%d,\"prompt_len\":%d,\"gen_len\":%d,\"hidden\":%d,\"taps\":5,\"vocab\":%d,"
                   "\"align\":%d,\"capture_ms\":%.2f,\"argmax_match\":%.6f,\"reply_match\":%d,\"reply_checked\":%d,"
                   "\"hd_rms\":%.6f,\"tap_rms\":%.6f,\"non_finite\":%d}\n",
                   name.c_str(), T, prompt_len, T - prompt_len, H, V, capture_align, cap_ms, match_rate, reply_match,
                   reply_checked, hd_rms, tp_rms, non_finite);
      std::fclose(mf);
      printf("capture [%s] T=%d P=%d G=%d match=%.4f (%d/%d) hd_rms=%.4f tap_rms=%.4f non_finite=%d ms=%.1f\n",
             name.c_str(), T, prompt_len, T - prompt_len, match_rate, reply_match, reply_checked, hd_rms, tp_rms,
             non_finite, cap_ms);
      ++done;
    }
    native.capture_enable(false);
    printf("capture done: %d records\n", done);
    return 0;
  }

  if (bench_verify) {
    // Measure verify latency slope across rows = 1, 4, 6, 8, 10, 12 + per-step drafter latency!
    if (!native.has_dflash()) native.capture_enable(true); // enables verify_tapes(16) even without drafter
    const std::vector<int32_t> prompt = {1, 3, 1000, 1001, 1002, 1003, 1004, 1005, 4};
    const int test_rows[] = {1, 4, 6, 8, 10, 12};
    for (int r : test_rows) {
      if (native.has_dflash() && r > native.max_rows()) continue;
      native.begin(0);
      native.prefill(0, prompt.data(), static_cast<int>(prompt.size()), -1);
      int32_t cur = native.prefill_pick();
      std::vector<int32_t> vtoks(static_cast<size_t>(r), cur);
      std::vector<int32_t> picks(static_cast<size_t>(r));
      // Warmup 3 steps (records SYCL verify graph for rows=r)
      for (int w = 0; w < 3; ++w) {
        native.verify({{0, vtoks.data(), r, nullptr}});
        native.picks(r, picks.data());
        int32_t nx = picks[0];
        native.accept({{1, &nx, 0, nullptr}});
        vtoks[0] = nx;
      }
      const int iters = 20;
      const double t0 = now();
      for (int it = 0; it < iters; ++it) {
        native.verify({{0, vtoks.data(), r, nullptr}});
        native.picks(r, picks.data());
        int32_t nx = picks[0];
        native.accept({{1, &nx, 0, nullptr}});
        vtoks[0] = nx;
      }
      const double dt_ms = (now() - t0) * 1e3 / double(iters);
      printf("verify_slope rows=%2d ms_per_step=%.3f\n", r, dt_ms);
    }
    if (native.has_dflash()) {
      // Measure pure drafter latency per pass + lossless greedy parity (5 prompts x 48 tok)
      const int D = native.draft_depth(1);
      const std::vector<std::vector<int32_t>> prompts = {
          {1, 3, 1050, 2040, 3030, 4020, 4},
          {1, 3, 1100, 2200, 3300, 4400, 4},
          {1, 3, 1200, 2400, 3600, 4800, 4},
          {1, 3, 1300, 2600, 3900, 5200, 4},
          {1, 3, 1400, 2800, 4200, 5600, 4},
      };
      int total_toks = 0, total_diffs = 0;
      double draft_ms0 = native.dflash_draft_ms();
      int passes0 = native.dflash_passes();
      for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto &pr = prompts[pi];
        const int gen_n = 48;
        // 1) Plain greedy reference (depth = 0)
        native.set_depth(0);
        native.begin(0);
        native.prefill(0, pr.data(), static_cast<int>(pr.size()), -1);
        std::vector<int32_t> ref_out;
        int32_t tok = native.prefill_pick();
        ref_out.push_back(tok);
        for (int g = 1; g < gen_n; ++g) {
          native.step({0}, &tok);
          native.picks(1, &tok);
          ref_out.push_back(tok);
        }
        // 2) Speculative greedy with DBlaze-2 (depth = D)
        native.set_depth(D);
        native.begin(0);
        native.prefill(0, pr.data(), static_cast<int>(pr.size()), -1);
        std::vector<int32_t> spec_out;
        tok = native.prefill_pick();
        spec_out.push_back(tok);
        auto drafts = native.first_drafts(0, tok, D, 1);
        while (static_cast<int>(spec_out.size()) < gen_n) {
          std::vector<int32_t> vtoks;
          vtoks.push_back(tok);
          vtoks.insert(vtoks.end(), drafts.begin(), drafts.end());
          const int vr = static_cast<int>(vtoks.size());
          native.verify({{0, vtoks.data(), vr, nullptr}});
          std::vector<int32_t> pk(static_cast<size_t>(vr));
          native.picks(vr, pk.data());
          std::vector<int32_t> nx;
          int keep = 0;
          for (int r = 0; r < vr; ++r) {
            nx.push_back(pk[static_cast<size_t>(r)]);
            spec_out.push_back(pk[static_cast<size_t>(r)]);
            ++keep;
            if (static_cast<int>(spec_out.size()) >= gen_n) break;
            if (r + 1 >= vr || pk[static_cast<size_t>(r)] != vtoks[static_cast<size_t>(r + 1)]) break;
          }
          tok = nx.back();
          const bool more = static_cast<int>(spec_out.size()) < gen_n;
          auto res = native.accept({{keep, nx.data(), more ? D : 0, nullptr}});
          drafts = res.empty() ? std::vector<int32_t>{} : std::move(res[0]);
        }
        int diffs = 0;
        for (int g = 0; g < gen_n; ++g)
          if (ref_out[static_cast<size_t>(g)] != spec_out[static_cast<size_t>(g)]) ++diffs;
        total_toks += gen_n;
        total_diffs += diffs;
        printf("lossless_check prompt=%zu gen=%d ndiff=%d\n", pi, gen_n, diffs);
      }
      const double dms = native.dflash_draft_ms() - draft_ms0;
      const int dp_cnt = native.dflash_passes() - passes0;
      printf("dflash_summary prompts=%zu total_toks=%d total_ndiff=%d passes=%d avg_draft_ms=%.3f\n",
             prompts.size(), total_toks, total_diffs, dp_cnt, dp_cnt > 0 ? dms / double(dp_cnt) : 0.0);
      if (total_diffs != 0) throw std::runtime_error("LOSSLESS PARITY FAILED!");
    }
    return 0;
  }
  return 0;
}

int main(int argc, char **argv) try {
  if (argc >= 2 && argv[1][0] == '-')
    return run_flag_mode(argc, argv);
  if (argc != 5 && argc != 6)
    throw invalid_argument("usage: xenithium-nemochonk MODEL_DIR CTX JOBS OUT_DIR [MTP_DIR]");
  setbuf(stdout, nullptr);
  int ctx = stoi(argv[2]);
  ifstream jobs(argv[3]);
  filesystem::path out(argv[4]);
  if (!jobs || !filesystem::is_directory(out))
    throw invalid_argument("invalid job file or results directory");
  const char *kv = std::getenv("XEN_NEMO_KV");
  const bool v4 = kv && string(kv) == "int8-v4";
  if (kv && !v4 && string(kv) != "fp16")
    throw invalid_argument("XEN_NEMO_KV must be fp16 or int8-v4");
  const auto *timing = std::getenv("XEN_NEMO_VERIFY_TIMING");
  const bool time_verify = timing && string(timing) == "1";
  double start = now();
  printf("phase %.6f load\n", start);
  const char *tp_env = std::getenv("XEN_NEMO_TP");
  const int tp_width = tp_env && *tp_env ? stoi(tp_env) : 2;
  if (tp_width != 1 && tp_width != 2 && tp_width != 4)
    throw invalid_argument("XEN_NEMO_TP must be 1, 2, or 4");
  xenithium::nemochonk::Model native(argv[1], ctx, 0,
                                     std::getenv("XEN_NEMO_GRAPHS") && string(std::getenv("XEN_NEMO_GRAPHS")) == "1",
                                     argc == 6 ? argv[5] : "", 0, v4, 0, tp_width);
  xenithium::core::StepModel &model = native;
  printf("loaded %.5f\n", now() - start);
  set<string> seen;
  string name;
  while (jobs >> name) {
    int n, cap, mode;
    if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != string::npos ||
        !seen.insert(name).second || !(jobs >> n >> cap >> mode) || n < 1 || n > ctx || cap < 1 || cap > ctx - n ||
        mode < 0 || mode > 5)
      throw invalid_argument("invalid request " + name);
    // With an MTP directory each job includes depth before token IDs.
    // Mode 4 exercises all four commit lengths against serial target logits.
    int depth = 0;
    if (argc == 6 && (!(jobs >> depth) || depth < 0 || depth > 3))
      throw invalid_argument("bad depth");
    if (mode == 4 && (!depth || cap < 5))
      throw invalid_argument("rollback check needs MTP and five spare positions");
    vector<int32_t> ids(n);
    for (auto &id : ids)
      if (!(jobs >> id) || id < 0 || id >= model.vocab())
        throw invalid_argument("bad token");
    auto path = out / (name + ((mode == 2 || mode == 5) ? ".logits" : ".tokens"));
    if (filesystem::exists(path))
      throw invalid_argument("refusing to overwrite " + path.string());
    ofstream reply(path, ios::binary);
    reply.exceptions(ios::failbit | ios::badbit);
    model.begin(0);
    native.set_depth(depth);
    printf("phase %.6f prefill %s %d\n", now(), name.c_str(), n);
    double t = now();
    if (mode == 2) {
      vector<float> row;
      for (int j = 0; j < n; j++) {
        model.prefill(0, &ids[j], 1, -1);
        model.prefill_logits(row);
        reply.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
      }
      reply.close();
      printf("teacher %s %d\n", name.c_str(), n);
      continue;
    }
    if (mode == 3) {
      // Compare exactly the same token IDs. Check the entire vocabulary at
      // each chunk boundary, including the very last partial batch.
      vector<vector<float>> reference;
      for (int j = 0; j < n; ++j) {
        model.prefill(0, &ids[j], 1, -1);
        if ((j + 1) % model.prefill_chunk() == 0 || j + 1 == n) {
          reference.emplace_back();
          model.prefill_logits(reference.back());
        }
      }
      model.begin(0);
      vector<float> row;
      for (int j = 0; j < n; j += model.prefill_chunk()) {
        const int b = min(n - j, model.prefill_chunk());
        model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
        model.prefill_logits(row);
        if (row != reference[j / model.prefill_chunk()])
          throw runtime_error("prefill mismatch at " + to_string(j + b));
        if (model.prefill_pick() != max_element(row.begin(), row.end()) - row.begin())
          throw runtime_error("greedy pick mismatch");
      }
      reply << model.prefill_pick() << " ";
      reply.close();
      printf("parity %s %d ok\n", name.c_str(), n);
      continue;
    }
    auto fill = [&] {
      for (int j = 0; j < n; j += model.prefill_chunk()) {
        int b = min(n - j, model.prefill_chunk());
        model.prefill(0, ids.data() + j, b, j + b < n ? ids[j + b] : -1);
        if (n >= 512)
          printf("progress %s %d %.4f\n", name.c_str(), j + b, now() - t);
      }
    };
    if (mode == 5) {
      // Keep the actual batched prefill path, including a partial final tile.
      fill();
      const int pick = model.prefill_pick();
      const double end = now();
      printf("prefill_only %s %d %.6f %.6f %.6f %d\n", name.c_str(), n, end, end - t, n / (end - t), pick);
      vector<float> row;
      model.prefill_logits(row);
      reply.write(reinterpret_cast<const char *>(row.data()), row.size() * sizeof(float));
      reply.close();
      printf("batched %s %d\n", name.c_str(), n);
      continue;
    }
    if (mode == 4) {
      vector<vector<float>> ref(5);
      int32_t chain[6];
      native.set_depth(0);
      fill();
      chain[0] = model.prefill_pick();
      for (int j = 0; j < 5; j++) {
        model.step({0}, chain + j);
        model.logits(1, ref[j]);
        model.picks(1, chain + j + 1);
      }
      for (int keep = 1; keep <= 4; ++keep) {
        model.begin(0);
        native.set_depth(depth);
        fill();
        if (model.prefill_pick() != chain[0])
          throw runtime_error("prefill pick mismatch");
        model.first_drafts(0, chain[0], depth, 1);
        int32_t forced[4], picks[4];
        copy_n(chain, 4, forced);
        for (int j = keep; j < 4; ++j)
          forced[j] = (forced[j] + 17) % model.vocab();
        model.verify({{0, forced, 4}});
        vector<float> rows;
        model.logits(4, rows);
        model.picks(4, picks);
        for (int j = 0; j < keep; j++) {
          if (picks[j] != chain[j + 1] || !equal(ref[j].begin(), ref[j].end(), rows.begin() + j * model.vocab()))
            throw runtime_error("verify logits mismatch at row " + to_string(j));
        }
        auto proposals = model.accept({{keep, picks, depth}}).at(0);
        model.verify({{0, chain + keep, 1}});
        model.logits(1, rows);
        if (rows != ref[keep])
          throw runtime_error("rollback mismatch at " + to_string(keep));
        model.accept({{1, chain + keep + 1, 0}});
        // Compare repaired draft KV to a fresh target prefix at the same point.
        model.begin(0);
        fill();
        model.prefill(0, chain, keep, chain[keep]);
        if (model.first_drafts(0, chain[keep], depth, 1) != proposals)
          throw runtime_error("draft cache mismatch");
        printf("rollback %s %d ok\n", name.c_str(), keep);
      }
      continue;
    }
    std::array<vector<double>, 4> verify_ms;
    fill();
    int32_t token = model.prefill_pick();
    double first = now();
    printf("phase %.6f decode %s %.4f t/s\n", first, name.c_str(), n / (first - t));
    int count = 0, eos = 0;
    double to_eos = 0;
    auto emit = [&](int32_t id) {
      reply << id << " " << flush;
      ++count;
      if (id == 2 && !eos) {
        eos = count;
        to_eos = now() - first;
      }
      return count == cap || (mode == 0 && eos);
    };
    bool done = emit(token);
    int steps = 0, proposed = 0, accepted = 0;
    int commits[4] = {};
    auto remaining = [&] { return done ? 0 : min(depth, cap - count - 1); };
    vector<int32_t> drafts;
    if (depth && !done)
      drafts = model.first_drafts(0, token, remaining(), 1);
    while (!done) {
      ++steps;
      if (!depth) {
        model.step({0}, &token);
        model.picks(1, &token);
        done = emit(token);
        continue;
      }
      int32_t inputs[4] = {token}, picks[4];
      copy(drafts.begin(), drafts.end(), inputs + 1);
      int rows = 1 + int(drafts.size());
      proposed += rows - 1;
      const double before = time_verify ? now() : 0;
      model.verify({{0, inputs, rows}});
      model.picks(rows, picks);
      if (time_verify)
        verify_ms[rows - 1].push_back(1000 * (now() - before));
      int keep = 0;
      while (keep < rows) {
        token = picks[keep++];
        done = emit(token);
        if (keep == rows || token != inputs[keep])
          break;
        ++accepted;
        if (done)
          break;
      }
      ++commits[keep - 1];
      drafts = model.accept({{keep, picks, remaining()}}).at(0);
    }
    double elapsed = now() - first;
    reply.close();
    // Print samples outside the timed interval. No extra queue synchronization.
    if (time_verify) {
      for (int i = 0; i < 4; ++i)
        for (double ms : verify_ms[i])
          printf("verify_ms %s %d %.6f\n", name.c_str(), i + 1, ms);
    }
    if (proposed)
      printf("draft_ms %s %.6f %.6f\n", name.c_str(), 1000 * native.draft_seconds(),
             1000 * native.draft_seconds() / proposed);
    if (eos > 1)
      printf("to_eos %s %d %.5f %.5f\n", name.c_str(), eos, to_eos, (eos - 1) / to_eos);
    printf("spec %s %d %d %d %d %d %d %d %d\n", name.c_str(), depth, steps, proposed, accepted, commits[0], commits[1],
           commits[2], commits[3]);
    printf("result %s %d %d %.5f %.5f %.5f %d\n", name.c_str(), n, count, first - t, n / (first - t),
           count == 1 ? 0 : (count - 1) / elapsed, eos);
  }
  if (seen.empty())
    throw runtime_error("no jobs");
  printf("phase %.6f unload\n", now());
  return 0;
} catch (const exception &e) {
  fprintf(stderr, "NemoChonk: %s\n", e.what());
  return 1;
}
