// Canonical C-ABI Contract: crates/tominer-hal/include/prl_hal_abi.h (PRL_HAL_ABI_V1)
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRL_HAL_ABI_V1 1u

typedef enum prl_status_t {
    PRL_OK                   = 0,
    PRL_ERR_DRIVER_MISSING   = 1,
    PRL_ERR_INVALID_ARG      = 2,
    PRL_ERR_BUNDLE_VERIFY    = 3,
    PRL_ERR_DEVICE_LOST      = 4,   // Triggers worker exit 72 + VRAM quarantine
    PRL_ERR_OOM              = 5,
    PRL_ERR_UNSUPPORTED_ARCH = 6,
    PRL_ERR_INTERNAL         = 7
} prl_status_t;

typedef struct prl_pci_bdf_t {
    uint16_t domain;
    uint8_t  bus;
    uint8_t  device;
    uint8_t  function;
} prl_pci_bdf_t;

typedef struct prl_device_desc_t {
    uint32_t      vendor;           // 1 = NVIDIA, 2 = AMD
    uint32_t      arch_code;        // NVIDIA: sm*10 (890 = sm_89); AMD: gfx numeric (1031 = gfx1031)
    uint32_t      compute_units;    // SMs (NVIDIA) or CUs (AMD)
    uint32_t      l2_cache_bytes;
    uint64_t      total_vram_bytes;
    prl_pci_bdf_t bdf;
    char          name[128];        // Null-terminated marketing name
    char          uuid[64];         // Null-terminated GPU UUID (or empty)
} prl_device_desc_t;

typedef struct prl_graph_spec_t {
    uint64_t module_handle;
    uint64_t jobprep_module_handle;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t rank;                  // Must equal 128
    uint32_t flags;                 // bit0: conditional_cancel, bit1: shadow_stream
} prl_graph_spec_t;

typedef struct prl_slice_args_t {
    uint64_t job_generation;
    uint64_t nonce_offset;
    uint32_t slice_rows;
    uint32_t flags;
} prl_slice_args_t;

typedef struct prl_hal_ctx   prl_hal_ctx_t;
typedef struct prl_hal_dev   prl_hal_dev_t;
typedef struct prl_hal_graph prl_hal_graph_t;

// 1. ABI Handshake, Lifecycle & Discovery
uint32_t     prl_hal_abi_version(void);
prl_status_t prl_hal_init(uint32_t flags, prl_hal_ctx_t **out_ctx);
prl_status_t prl_hal_enumerate(prl_hal_ctx_t *ctx, prl_device_desc_t *buf, uint32_t cap, uint32_t *out_len);
void         prl_hal_shutdown(prl_hal_ctx_t *ctx);

// 2. Device Open, Verified `.prlkb` Module Load & L2 A-Band Persistence
prl_status_t prl_hal_device_open(prl_hal_ctx_t *ctx, const prl_pci_bdf_t *bdf, prl_hal_dev_t **out_dev);
prl_status_t prl_hal_module_load(prl_hal_dev_t *dev, const uint8_t *code_obj, size_t len, uint32_t kind, uint64_t *out_mod);
prl_status_t prl_hal_l2_persist(prl_hal_dev_t *dev, uint64_t stream, uint64_t ptr, size_t bytes, float hit_ratio);

// 3. CUDA/HIP Graph Execution & Calibrated Spin-Then-Sleep Event Sync
prl_status_t prl_hal_graph_create(prl_hal_dev_t *dev, const prl_graph_spec_t *spec, prl_hal_graph_t **out_graph);
prl_status_t prl_hal_graph_launch(prl_hal_graph_t *graph, uint64_t stream, const prl_slice_args_t *args);
prl_status_t prl_hal_event_wait(
    prl_hal_dev_t *dev,
    uint64_t event,
    const uint32_t *cancel_epoch_ptr,
    uint32_t expected_epoch,
    uint32_t mode,
    uint64_t *out_wait_ns
);

// 4. Post-Fault 4-Pass VRAM Quarantine
prl_status_t prl_hal_vram_quarantine(
    prl_hal_dev_t *dev,
    uint32_t margin_mib,
    uint32_t *out_failed_mib,
    uint32_t *out_tested_mib
);

#ifdef __cplusplus
}
#endif
