//! NVIDIA persisting L2 cache A-band pinning for Ada (`sm_89` 64 MiB L2), Ampere, Hopper,
//! and Blackwell GPUs (Doc 03 §4.3).

use std::ffi::c_void;
use std::ptr;

use crate::cuda::loader::CudaApi;
use crate::cuda::sys::{
    cu_check, CUaccessPolicyWindow, CUstream, CUstreamAttrValue, CU_ACCESS_PROPERTY_NORMAL,
    CU_ACCESS_PROPERTY_PERSISTING, CU_ACCESS_PROPERTY_STREAMING, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
    CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW,
};
use crate::error::HalError;

const BYTES_PER_MIB: usize = 1024 * 1024;
/// PearlHash A-band row count must be a multiple of 128 (`m % 128 == 0`).
const A_BAND_ROW_GRANULARITY: usize = 128;

/// Computed persisting L2 cache budget and A-band tiling plan for an NVIDIA GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L2PersistPlan {
    pub enabled: bool,
    pub l2_cache_bytes: usize,
    pub max_persist_bytes: usize,
    pub target_persist_bytes: usize,
    pub a_band_rows: u32,
    pub a_band_persist_bytes: usize,
}

/// Computes the deterministic persisting L2 A-band plan (Doc 03 §4.3):
///
/// - `target_persist = min(max_persist_bytes, config_mb_or_7_8ths)`
/// - `a_band_rows` = largest multiple of `128` whose byte footprint (`rows * k_bytes`) fits
///   within `target_persist`
/// - `a_band_persist_bytes = a_band_rows * k_bytes`
///
/// Returns a disabled plan when `max_persist_bytes == 0` (e.g. Turing `sm_75`),
/// `k_bytes == 0`, or `config_l2_persist_mb == Some(0)`.
pub fn compute_l2_persist_plan(
    l2_cache_bytes: usize,
    max_persist_bytes: usize,
    k_bytes: usize,
    config_l2_persist_mb: Option<u32>,
) -> L2PersistPlan {
    if max_persist_bytes == 0 || k_bytes == 0 || config_l2_persist_mb == Some(0) {
        return L2PersistPlan {
            enabled: false,
            l2_cache_bytes,
            max_persist_bytes,
            target_persist_bytes: 0,
            a_band_rows: 0,
            a_band_persist_bytes: 0,
        };
    }

    let default_target = ((max_persist_bytes as u128 * 7) / 8) as usize;
    let requested = match config_l2_persist_mb {
        Some(mb) => (mb as usize).saturating_mul(BYTES_PER_MIB),
        None => default_target,
    };
    let target_persist_bytes = max_persist_bytes.min(requested);

    let max_fit_rows = target_persist_bytes / k_bytes;
    let aligned_rows = (max_fit_rows / A_BAND_ROW_GRANULARITY) * A_BAND_ROW_GRANULARITY;
    let a_band_rows = aligned_rows.min(u32::MAX as usize) as u32;
    let a_band_persist_bytes = (a_band_rows as usize).saturating_mul(k_bytes);
    let enabled = a_band_rows > 0 && a_band_persist_bytes > 0;

    L2PersistPlan {
        enabled,
        l2_cache_bytes,
        max_persist_bytes,
        target_persist_bytes,
        a_band_rows,
        a_band_persist_bytes,
    }
}

/// Reserves persisting L2 budget on the current CUDA context and binds a
/// `CU_ACCESS_PROPERTY_PERSISTING` / `CU_ACCESS_PROPERTY_STREAMING` access policy window
/// to `stream` for the A-band device pointer range `[base_ptr, base_ptr + bytes)`.
///
/// Returns the number of bytes actually pinned (`0` if unsupported or disabled).
///
/// # Safety
/// `stream` must be a valid `CUstream` belonging to the currently bound `CUcontext`.
pub unsafe fn configure_stream_l2_persistence(
    api: &CudaApi,
    stream: CUstream,
    base_ptr: u64,
    bytes: usize,
    hit_ratio: f32,
) -> Result<usize, HalError> {
    if bytes == 0 || base_ptr == 0 {
        return Ok(0);
    }

    let Some(set_attr) = api.cu_stream_set_attribute else {
        return Ok(0);
    };

    // SAFETY: Caller has made the owning `CUcontext` current; `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`
    // reserves `bytes` of set-aside L2 cache on Ampere/Ada/Hopper/Blackwell contexts.
    cu_check(
        unsafe { (api.cu_ctx_set_limit)(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, bytes) },
        "cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)",
    )?;

    let mut attr = CUstreamAttrValue::default();
    attr.access_policy_window = CUaccessPolicyWindow {
        base_ptr: base_ptr as usize as *mut c_void,
        num_bytes: bytes,
        hit_ratio: hit_ratio.clamp(0.0, 1.0),
        hit_prop: CU_ACCESS_PROPERTY_PERSISTING,
        miss_prop: CU_ACCESS_PROPERTY_STREAMING,
    };

    // SAFETY: `stream` is a valid `CUstream` on the current context and `attr` is a properly
    // initialized `CUstreamAttrValue` containing `CUaccessPolicyWindow`.
    cu_check(
        unsafe { set_attr(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr) },
        "cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)",
    )?;

    Ok(bytes)
}

/// Rank-128 compact basis width (`128 B` per searched row of `U_A`).
pub const COMPACT128_BASIS_A_ROW_BYTES: usize = 128;

/// Computes the persisting L2 plan scoped strictly to compact128 `U_A` (`search_m * 128 * batch_size`,
/// e.g. `640 KiB * batch` at `search_m = 5120`), which fits entirely inside L2 on `sm_80..120`.
pub fn compute_basis_a_l2_plan(
    l2_cache_bytes: usize,
    max_persist_bytes: usize,
    search_m: u32,
    batch_size: u32,
) -> L2PersistPlan {
    let total_u_a_bytes = (search_m as usize)
        .saturating_mul(COMPACT128_BASIS_A_ROW_BYTES)
        .saturating_mul(batch_size as usize);
    if max_persist_bytes == 0 || total_u_a_bytes == 0 {
        return L2PersistPlan {
            enabled: false,
            l2_cache_bytes,
            max_persist_bytes,
            target_persist_bytes: 0,
            a_band_rows: 0,
            a_band_persist_bytes: 0,
        };
    }

    let pinned_bytes = total_u_a_bytes.min(max_persist_bytes);
    let pinned_rows = (pinned_bytes / COMPACT128_BASIS_A_ROW_BYTES).min(u32::MAX as usize) as u32;
    L2PersistPlan {
        enabled: pinned_bytes > 0,
        l2_cache_bytes,
        max_persist_bytes,
        target_persist_bytes: pinned_bytes,
        a_band_rows: pinned_rows,
        a_band_persist_bytes: pinned_bytes,
    }
}

/// Pins the compact128 `U_A` basis buffer (`640 KiB * batch` at `M_search = 5120`) in the
/// persisting L2 cache window on `stream` (`hit_ratio = 1.0`, `CU_ACCESS_PROPERTY_PERSISTING` /
/// `CU_ACCESS_PROPERTY_STREAMING`).
///
/// Returns the number of bytes actually pinned (`0` if unsupported or disabled).
///
/// # Safety
/// `stream` must be a valid `CUstream` belonging to the currently bound `CUcontext`.
pub unsafe fn pin_basis_a_l2(
    api: &CudaApi,
    stream: CUstream,
    u_a_base_ptr: u64,
    u_a_bytes: usize,
    max_persist_bytes: usize,
) -> Result<usize, HalError> {
    if max_persist_bytes == 0 || u_a_bytes == 0 || u_a_base_ptr == 0 {
        return Ok(0);
    }
    let clamped = u_a_bytes.min(max_persist_bytes);
    // SAFETY: Caller guarantees `stream` belongs to the currently bound `CUcontext`.
    unsafe { configure_stream_l2_persistence(api, stream, u_a_base_ptr, clamped, 1.0) }
}

/// Clears the stream's L2 access policy window (`num_bytes = 0`) and invokes
/// `cuCtxResetPersistingL2Cache()` so stale A-band lines do not leak across geometry changes.
///
/// # Safety
/// `stream` must be a valid `CUstream` belonging to the currently bound `CUcontext`.
pub unsafe fn reset_stream_l2_persistence(api: &CudaApi, stream: CUstream) -> Result<(), HalError> {
    if let Some(set_attr) = api.cu_stream_set_attribute {
        let mut attr = CUstreamAttrValue::default();
        attr.access_policy_window = CUaccessPolicyWindow {
            base_ptr: ptr::null_mut(),
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: CU_ACCESS_PROPERTY_NORMAL,
            miss_prop: CU_ACCESS_PROPERTY_NORMAL,
        };
        // SAFETY: `stream` is a valid `CUstream` on the current context; setting `num_bytes = 0`
        // disables the access policy window per CUDA Driver API documentation.
        cu_check(
            unsafe { set_attr(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr) },
            "cuStreamSetAttribute(reset L2 window)",
        )?;
    }

    if let Some(reset_l2) = api.cu_ctx_reset_persisting_l2_cache {
        // SAFETY: Resets all persisting L2 cache lines on the current CUDA context.
        cu_check(unsafe { reset_l2() }, "cuCtxResetPersistingL2Cache")?;
    }

    Ok(())
}
