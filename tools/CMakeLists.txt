# Executables. SYCL unless HOST (cmake/Xenithium.cmake: xenithium_tool).
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

# The OpenAI-compatible server (docs/server-env.md): options, then the arch's serving backend. build_rev.cpp holds the
# checkout's `git describe` (cmake/BuildRev.cmake, refreshed at every build, rewritten only when it changes): the
# server reports it in GET /v1/models. Without a checkout (a Docker build) -DXENITHIUM_BUILD_REV=REV gives it.
set(XENITHIUM_BUILD_REV "" CACHE STRING "The revision to report when the source has no git checkout (Docker builds)")
set(XENITHIUM_BUILD_REV_CPP ${CMAKE_CURRENT_BINARY_DIR}/build_rev.cpp)
add_custom_target(xenithium-build-rev
  COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DREV=${XENITHIUM_BUILD_REV} -DOUT=${XENITHIUM_BUILD_REV_CPP} -P ${PROJECT_SOURCE_DIR}/cmake/BuildRev.cmake
  BYPRODUCTS ${XENITHIUM_BUILD_REV_CPP}
  COMMENT "Reading the build's git revision"
  VERBATIM)
xenithium_tool(xenithium-server SOURCES server/main.cpp server/options.cpp ${XENITHIUM_BUILD_REV_CPP} LIBS xenithium_gpu_engine)
add_dependencies(xenithium-server xenithium-build-rev)
add_custom_command(TARGET xenithium-server POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    $<TARGET_FILE_NAME:xenithium-server>
    $<TARGET_FILE_DIR:xenithium-server>/bline-server
  COMMENT "Linking bline-server -> xenithium-server"
  VERBATIM)
add_custom_target(bline-server DEPENDS xenithium-server)

# Checkpoint catalog, arch validation and the byte budget.
# c220: DeepSeek-V4.1 arch module probe: host only (config, roles, shard headers, validate); never opens a card
xenithium_tool(xenithium-ds41-probe HOST SOURCES probe/ds41.cpp LIBS xenithium_model)
# c220 ds41 runtime, host mode: --plan / --dry-run prints the per-card VRAM plan (truncated and full model) from the config; opens no device
xenithium_tool(xenithium-ds41-run HOST SOURCES ../src/arch/ds41/runtime_main.cpp LIBS xenithium_model)
target_include_directories(xenithium-ds41-run PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41)
target_compile_definitions(xenithium-ds41-run PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# c220 m7: the pipeline planner, host only: --plan prints per-card VRAM, pinned host RAM and the expected PCIe bytes per token of PP3 x TP2
xenithium_tool(xenithium-ds41-pipe HOST SOURCES ../src/arch/ds41/pipeline_main.cpp LIBS xenithium_model)
target_include_directories(xenithium-ds41-pipe PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels)
target_compile_definitions(xenithium-ds41-pipe PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_tool(xenithium-inspect HOST SOURCES inspect/main.cpp LIBS xenithium_model)
# nemo arch host forward (M1 port): greedy + per-step logits from token ids, for the llama.cpp reference comparison.
xenithium_tool(xenithium-nemo-forward HOST SOURCES nemo-forward/main.cpp LIBS xenithium_model)


# muse arch host forward (M1 / CPU preview): Muse-Glimmer-1.5-30B text-only, greedy decode; tokenizes a prompt
# with the checkpoint's tokenizer (GPT-4o word pattern + ignore_merges) or takes token ids; dumps logits for the
# reference comparison (tests/muse_ref.py --compare-ref).
xenithium_tool(xenithium-muse-forward HOST SOURCES muse-forward/main.cpp LIBS xenithium_model xenithium_text)
# muse arch, engine path (B70, W4 ct_zp g32 XMX GEMMs + the Muse attention kernels): parity dumps + prefill/decode timing
xenithium_tool(xenithium-muse-engine SOURCES muse-engine/main.cpp LIBS xenithium_gpu_engine)

# A chat-format golden from the engine's Jinja interpreter over a checkpoint's chat template (or --check one).
xenithium_tool(xenithium-gen-chat-golden HOST SOURCES gen_chat_golden/main.cpp LIBS xenithium_model xenithium_text)

# a chat request -> the prompt text and token ids the server builds, offline (the template parity check against vLLM).
xenithium_tool(xenithium-render-tokens HOST SOURCES render_tokens/main.cpp LIBS xenithium_model xenithium_text)

# The interactive launcher (scripts/launch.sh, docs/launcher.md): server.env settings, model pick, launch and live
# status. Host only, no curses: its own terminal layer. A library so tests/test_launch.cpp links the same code.
add_library(xenithium_launch STATIC launch/term.cpp launch/settings.cpp launch/proc.cpp launch/gpu.cpp launch/chat.cpp launch/bench.cpp launch/job.cpp launch/app.cpp)
xenithium_host(xenithium_launch)
target_include_directories(xenithium_launch PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/launch)
target_link_libraries(xenithium_launch PUBLIC xenithium_model xenithium_util Threads::Threads)
xenithium_tool(xenithium-launch HOST SOURCES launch/main.cpp LIBS xenithium_launch)

# The benchmark (tools/bench/main.cpp, docs/bench.md): scenarios against any OpenAI-compatible endpoint. Host only, no
# engine code: JSON and TLS from xenithium_util. The corpus (bench/corpus/<set>/<kind>/<file>, sets engine and generic) is
# embedded through a generator built first, so the tool is one binary. A library so tests/test_bench.cpp and the launcher's Bench tab share the code.
xenithium_tool(xenithium-bench-embed HOST SOURCES bench/embed/main.cpp)
file(GLOB_RECURSE XENITHIUM_BENCH_CORPUS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/bench/corpus/*/*/*)
set(XENITHIUM_BENCH_CORPUS_CPP ${CMAKE_CURRENT_BINARY_DIR}/bench_corpus_data.cpp)
add_custom_command(OUTPUT ${XENITHIUM_BENCH_CORPUS_CPP}
  COMMAND xenithium-bench-embed ${CMAKE_CURRENT_SOURCE_DIR}/bench/corpus ${XENITHIUM_BENCH_CORPUS_CPP}
  DEPENDS xenithium-bench-embed ${XENITHIUM_BENCH_CORPUS}
  COMMENT "Embedding the benchmark corpus")
add_library(xenithium_bench STATIC
  bench/stats.cpp bench/format.cpp bench/http_stream.cpp bench/client.cpp bench/corpus.cpp bench/prompts.cpp bench/params.cpp
  bench/counters.cpp bench/power.cpp bench/image.cpp bench/quality.cpp bench/session.cpp bench/report.cpp bench/svg_charts.cpp
  bench/html_assets.cpp bench/html_report.cpp bench/runner.cpp bench/registry.cpp
  bench/scenarios/common.cpp bench/scenarios/decode.cpp bench/scenarios/concurrency.cpp bench/scenarios/prefill.cpp
  bench/scenarios/deep_decode.cpp bench/scenarios/turns.cpp bench/scenarios/burst.cpp bench/scenarios/late_arrival.cpp
  bench/scenarios/mixed.cpp bench/scenarios/needle.cpp bench/scenarios/repeat.cpp bench/scenarios/structured.cpp
  bench/scenarios/arrivals.cpp bench/scenarios/vision.cpp bench/scenarios/quality.cpp bench/scenarios/long_agents.cpp
  bench/scenarios/prefill_decode.cpp bench/scenarios/chat_sessions.cpp bench/scenarios/rag.cpp bench/scenarios/autocomplete.cpp
  bench/scenarios/tool_calls.cpp bench/scenarios/long_reply.cpp
  ${XENITHIUM_BENCH_CORPUS_CPP})
xenithium_host(xenithium_bench)
target_include_directories(xenithium_bench PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/bench)
target_link_libraries(xenithium_bench PUBLIC xenithium_util Threads::Threads)
xenithium_tool(xenithium-bench HOST SOURCES bench/main.cpp LIBS xenithium_bench)
add_custom_command(TARGET xenithium-bench POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    $<TARGET_FILE_NAME:xenithium-bench>
    $<TARGET_FILE_DIR:xenithium-bench>/bline-bench
  COMMENT "Linking bline-bench -> xenithium-bench"
  VERBATIM)
add_custom_target(bline-bench DEPENDS xenithium-bench)

# Downstream gate: GSM8K / HumanEval / needle against a running server.
xenithium_tool(xenithium-evalrun HOST SOURCES evalrun/main.cpp LIBS xenithium_quant xenithium_util Threads::Threads)

# The host side of the KL gate: the reference dumps, dump vs dump comparison.
xenithium_tool(xenithium-kl HOST SOURCES kl/main.cpp LIBS xenithium_eval)

xenithium_tool(xenithium-quant HOST SOURCES quant/main.cpp LIBS xenithium_model)

# Offline bake (docs: references/offline-bake.md in the engine skill).
xenithium_tool(xenithium-bake
  SOURCES bake/main.cpp bake/synth.cpp bake/experts.cpp bake/ple.cpp bake/calib_run.cpp bake/assemble.cpp bake/mtp.cpp bake/head.cpp bake/prompts.cpp bake/dense.cpp
  LIBS xenithium_quant_gpu xenithium_quant xenithium_arch xenithium_model xenithium_eval)

# Host reference of the MTP drafter, scored on the target's hiddens (probe --hidden-out).
xenithium_tool(xenithium-mtp-ref SOURCES mtp_ref/main.cpp LIBS xenithium_kernels xenithium_model)
target_compile_options(xenithium-mtp-ref PRIVATE -O3)

# Offline scoring of prefill routing predictors on a probe --pf-route-trace capture.
xenithium_tool(xenithium-lookahead HOST SOURCES lookahead/main.cpp LIBS xenithium_model)
target_compile_options(xenithium-lookahead PRIVATE -O3)

# Benchmarks and gates on the cards: one subcommand per op / model (tools/probe/main.cpp lists them).
xenithium_tool(xenithium-probe
  SOURCES probe/main.cpp probe/flags.cpp probe/moe.cpp probe/gdn.cpp probe/qsa.cpp probe/ple.cpp probe/model.cpp probe/pf_graphs.cpp probe/pf_exact.cpp probe/pf_dfctx.cpp probe/mtp.cpp probe/seqs.cpp probe/serve.cpp
          probe/prefix.cpp probe/qwen35.cpp probe/qwen35_gdn.cpp probe/qwen35_attn.cpp probe/qwen35_model.cpp probe/qwen35_dflash.cpp
          probe/qwen35_prefix.cpp probe/qwen35_select.cpp probe/qwen35_headx.cpp probe/llama.cpp probe/flint.cpp probe/rank.cpp probe/dflash38.cpp
  LIBS xenithium_kernels xenithium_arch xenithium_eval xenithium_gpu_engine)

# The DeepSeek-V4.1-Flash-1214 engine process (tools/ds41_serve, scripts/start-ds41.sh): token ids in and out over loopback HTTP; B-Line's server fronts it.
# xenithium-ds41-1214 = DeepSeek's own fp4 experts (RAM pool + per-card slab + AVX2 CPU experts), xenithium-ds41-1214-iq = the compact IQ quant, every expert
# resident in VRAM. cpu_experts.cpp is the AVX2 host kernel, built with its own flags (strict IEEE, no contraction). Compile-and-link only here: nothing runs at build.
add_library(xenithium_ds41_cpu OBJECT ../src/arch/ds41/cpu_experts.cpp)
target_include_directories(xenithium_ds41_cpu PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src/arch/ds41)
target_compile_options(xenithium_ds41_cpu PRIVATE -O2 -mavx2 -mf16c -mfma -ffp-contract=off -fno-fast-math)
foreach(ds41_srv xenithium-ds41-1214:ds41_serve/ds41_1214_server.cpp xenithium-ds41-1214-iq:ds41_serve/iq/ds41_1214_iq_server.cpp)
  string(REPLACE ":" ";" ds41_pair "${ds41_srv}")
  list(GET ds41_pair 0 ds41_name)
  list(GET ds41_pair 1 ds41_src)
  # xenithium_text: c762 constrained requests (tokenizer + text::WireConstraints)
  xenithium_tool(${ds41_name} SOURCES ${ds41_src} $<TARGET_OBJECTS:xenithium_ds41_cpu> LIBS xenithium_ds41 xenithium_text)
  target_include_directories(${ds41_name} PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve ${PROJECT_SOURCE_DIR}/tools/ds41_serve/iq/inc ${PROJECT_SOURCE_DIR}/tools/ds41_m3
                             ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
endforeach()
target_compile_definitions(xenithium-ds41-1214-iq PRIVATE XEN_DS41_IQ=1)
# c763: one-card gate + microbench of the grouped DPAS MoE prefill on a TP4 expert slice vs the exact c676 kernels (real weights of one layer)
xenithium_tool(xenithium-ds41-pf-moe-bench SOURCES ds41_serve/iq/ds41_pf_moe_bench.cpp LIBS xenithium_ds41)
target_include_directories(xenithium-ds41-pf-moe-bench PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve ${PROJECT_SOURCE_DIR}/tools/ds41_serve/iq/inc ${PROJECT_SOURCE_DIR}/tools/ds41_m3
                           ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(xenithium-ds41-pf-moe-bench PRIVATE XEN_DS41_IQ=1)
# c770: one-card identity bench of the XMX tiled expert path vs the exact path (real layer slices through iq_load_layer, c693 taps); runs only when started
xenithium_tool(xenithium-ds41-c770-xmx-identity SOURCES ds41_serve/iq/ds41_c770_xmx_identity.cpp LIBS xenithium_ds41)
target_include_directories(xenithium-ds41-c770-xmx-identity PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve ${PROJECT_SOURCE_DIR}/tools/ds41_serve/iq/inc ${PROJECT_SOURCE_DIR}/tools/ds41_m3
                           ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(xenithium-ds41-c770-xmx-identity PRIVATE XEN_DS41_IQ=1)
xenithium_tool(xenithium-ds41-c794-mixed-gateup SOURCES ds41_serve/iq/ds41_c794_mixed_gateup_test.cpp LIBS xenithium_ds41)
target_include_directories(xenithium-ds41-c794-mixed-gateup PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve ${PROJECT_SOURCE_DIR}/tools/ds41_serve/iq/inc ${PROJECT_SOURCE_DIR}/tools/ds41_m3)
target_compile_definitions(xenithium-ds41-c794-mixed-gateup PRIVATE XEN_DS41_IQ=1)
# c751: exchange-only probe of the TP4 peer collectives (4 cards, real Exchange + Fabric mailboxes, every collective verified word by word); no model
xenithium_tool(xenithium-ds41-tp4-peer-probe SOURCES ds41_serve/iq/ds41_tp4_peer_probe.cpp LIBS xenithium_ds41)
target_include_directories(xenithium-ds41-tp4-peer-probe PRIVATE ${PROJECT_SOURCE_DIR}/tools/ds41_serve ${PROJECT_SOURCE_DIR}/src/arch/ds41 ${PROJECT_SOURCE_DIR}/src/kernels ${PROJECT_SOURCE_DIR}/src)
# c765: ONE-card check of the exchange kernels (send / take / broadcast / reduce at any row count, no peers) + a plain-range ESIMD diagnostic of DPC++ range rounding
xenithium_tool(xenithium-ds41-peer-kernels-1card SOURCES ds41_serve/iq/ds41_peer_kernels_1card.cpp LIBS xenithium_rt)
target_include_directories(xenithium-ds41-peer-kernels-1card PRIVATE ${PROJECT_SOURCE_DIR}/src/arch/ds41)
if(XENITHIUM_NEMOCHONK)
  xenithium_tool(xenithium-nemochonk SOURCES nemochonk.cpp LIBS xenithium_arch xenithium_serve)
endif()
