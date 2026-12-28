target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/model.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/lora.cpp"
)
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fmm/adapter.cu"
  "${CMAKE_CURRENT_LIST_DIR}/fmm/nope_fmm_volta.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/kv_format.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/rank_team.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/vision_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/dflash2.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/gqa16_attention.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/muse_vision_volta.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/norms_rope.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/nvfp4_lm_head.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/nvfp4_prefill.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/osf_mlp_volta.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/prefill_glue.cu"
  "${CMAKE_CURRENT_LIST_DIR}/volta/ridge_fill.cu"
)
