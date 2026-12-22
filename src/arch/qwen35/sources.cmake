# qwen35: the qwen35 runtime: the dense Qwen3.8-27B (Gated DeltaNet + gated GQA), which also runs the llama and flint archs.
xenithium_arch_sources(
  HOST   arch.cpp lora_plan.cpp trained_qsa.cpp
  DEVICE head.cpp mlp.cpp gdn.cpp attn.cpp lora.cpp model.cpp mtp.cpp trained_qsa_device.cpp kv_spill.cpp
  SERVE  step_model.cpp serve.cpp)
