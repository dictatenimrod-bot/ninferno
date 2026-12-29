set(_ninfer_basalt_v70_headers
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70_project.h"
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70/v70_mma884.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70/v70_direct_product.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70/v70_moe_grouped.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70/v70_narrow_deterministic.cuh"
  "${CMAKE_CURRENT_LIST_DIR}/basalt_v70/v70_q8_hmma_dp4a.cuh"
)
# Headers only: listed for build-graph visibility, never compiled as translation units.
target_sources(ninfer_ops PRIVATE ${_ninfer_basalt_v70_headers})
set_source_files_properties(${_ninfer_basalt_v70_headers} PROPERTIES HEADER_FILE_ONLY TRUE)

target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/sm70_dequantize.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sm70_gemm.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sm70_integer.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sm70_project.cu"
  "${CMAKE_CURRENT_LIST_DIR}/sm70_small.cu"
)
# Basalt/Lapilli in-place dequant -> shared -> mma884 dense alternative (NINFER_BASALT_V70,
# OFF by default).  sm_70 device code only; non-Volta builds keep the cuBLAS wide route.
if(NINFER_ARCH_VOLTA)
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/basalt_v70_project.cu")
endif()
