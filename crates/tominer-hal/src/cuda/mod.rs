//! NVIDIA CUDA Driver API backend (M1 dynamic probe stub; full CUDA Graphs/L2/405 lands in M2).
//!
//! Dynamically probes `libcuda.so.1` / `nvcuda.dll` via `libloading` without compile-time linking.
//! Returns `Err(HalError::DriverMissing(...))` cleanly on AMD-only hosts.

use libloading::Library;

use crate::device::{GpuIdentity, Vendor};
use crate::error::HalError;
use crate::traits::{ComputeBackend, GpuDevice};

/// Dynamic NVIDIA CUDA Driver backend.
pub struct CudaBackend {
    _lib: Library,
    driver_version: (u32, u32),
}

impl CudaBackend {
    /// Attempts to dynamically `dlopen` the NVIDIA CUDA driver (`libcuda.so.1` on Linux,
    /// `nvcuda.dll` on Windows).
    ///
    /// Sets `CUDA_MODULE_LOADING=LAZY` and `CUDA_DEVICE_ORDER=PCI_BUS_ID` before `dlopen`
    /// unless `TOMINER_KEEP_CUDA_ENV=1` is set.
    pub fn load() -> Result<Self, HalError> {
        if std::env::var_os("TOMINER_KEEP_CUDA_ENV").is_none() {
            // SAFETY: Single-threaded initialization prior to `dlopen("libcuda.so.1")`; setting
            // CUDA driver env vars before the driver initializes is required by Doc 03 §2.2.
            unsafe {
                std::env::set_var("CUDA_MODULE_LOADING", "LAZY");
                std::env::set_var("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
            }
        }

        #[cfg(target_os = "linux")]
        let candidates = ["libcuda.so.1", "libcuda.so"];
        #[cfg(target_os = "windows")]
        let candidates = ["nvcuda.dll"];
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        let candidates: [&str; 0] = [];

        let mut last_err = String::from("unsupported OS for CUDA");
        for name in candidates {
            // SAFETY: Loading the system NVIDIA CUDA user-mode driver shared library via `dlopen`.
            // No symbols are executed until verified.
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    return Ok(Self {
                        _lib: lib,
                        driver_version: (0, 0),
                    });
                }
                Err(e) => {
                    last_err = format!("{name}: {e}");
                }
            }
        }

        Err(HalError::DriverMissing(format!(
            "NVIDIA CUDA driver not available ({last_err})"
        )))
    }
}

impl ComputeBackend for CudaBackend {
    fn vendor(&self) -> Vendor {
        Vendor::Nvidia
    }

    fn driver_version(&self) -> (u32, u32) {
        self.driver_version
    }

    fn enumerate_devices(&self) -> Result<Vec<GpuIdentity>, HalError> {
        // Full CUDA device enumeration + Graphs/L2/405 lands in Milestone M2.
        Ok(Vec::new())
    }

    fn open_device(&self, id: &GpuIdentity) -> Result<Box<dyn GpuDevice>, HalError> {
        Err(HalError::UnsupportedArch(format!(
            "CUDA execution backend for {} ({}) is scheduled for Milestone M2",
            id.name, id.pci_bdf
        )))
    }
}
