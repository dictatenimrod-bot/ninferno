// Canonical implementation lives in ops/common/volta_mma.cuh (API superset; this
// path kept as a thin wrapper so existing FMM includes keep working).
// NOTE: canonical includes ops/common/memory.cuh. fmm/memory.cuh is a separate,
// smaller pre-sm80 fallback used only by code that includes it directly.
#include "ops/common/volta_mma.cuh"
