//! Minimal zero-overhead Rust `dlopen` wrapper over AMD ROCm `libhiprtc.so` +
//! `libamdhip64.so` for compiling and launching bare-metal RDNA 4 (`gfx1201`) HIP C++
//! megakernels with zero SONAME / `LD_LIBRARY_PATH` fragility.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::OnceLock;

type HipError = c_int;
type HiprtcResult = c_int;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

const DEFAULT_ROCM_LIB_DIR: &str =
    "/home/marvin/Documents/repositories/cleanrl/.venv/lib/python3.10/site-packages/torch/lib";

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

struct HipApi {
    hip_init: unsafe extern "C" fn(c_uint) -> HipError,
    hip_set_device: unsafe extern "C" fn(c_int) -> HipError,
    hip_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    hip_free: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    hip_sync: unsafe extern "C" fn() -> HipError,
    hip_mod_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError,
    hip_mod_unload: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_mod_get_fn: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError,
    hip_mod_launch: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
    hip_stream_create: unsafe extern "C" fn(*mut *mut c_void) -> HipError,
    hip_stream_destroy: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_stream_sync: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_stream_begin_capture: unsafe extern "C" fn(*mut c_void, c_int) -> HipError,
    hip_stream_end_capture: unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> HipError,
    hip_graph_instantiate: unsafe extern "C" fn(
        *mut *mut c_void,
        *mut c_void,
        *mut *mut c_void,
        *mut c_char,
        usize,
    ) -> HipError,
    hip_graph_destroy: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_graph_exec_destroy: unsafe extern "C" fn(*mut c_void) -> HipError,
    hip_graph_launch: unsafe extern "C" fn(*mut c_void, *mut c_void) -> HipError,

    rtc_create: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> HiprtcResult,
    rtc_compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> HiprtcResult,
    rtc_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> HiprtcResult,
    rtc_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> HiprtcResult,
    rtc_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> HiprtcResult,
    rtc_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> HiprtcResult,
    rtc_destroy: unsafe extern "C" fn(*mut *mut c_void) -> HiprtcResult,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

static HIP_API: OnceLock<Result<HipApi, String>> = OnceLock::new();

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = dlsym(handle, c.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing symbol {name}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn api() -> Result<&'static HipApi, String> {
    HIP_API
        .get_or_init(|| unsafe {
            let dir = std::env::var("ROCM_LIB_DIR")
                .unwrap_or_else(|_| DEFAULT_ROCM_LIB_DIR.to_string());
            let open_lib = |fname: &str| -> Result<*mut c_void, String> {
                let p = CString::new(format!("{dir}/{fname}")).unwrap();
                let h = dlopen(p.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
                if h.is_null() {
                    let e = dlerror();
                    let msg = if e.is_null() {
                        "unknown dlopen error".into()
                    } else {
                        CStr::from_ptr(e).to_string_lossy().into_owned()
                    };
                    return Err(format!("dlopen({dir}/{fname}) failed: {msg}"));
                }
                Ok(h)
            };
            let h_hip = open_lib("libamdhip64.so")?;
            let h_rtc = open_lib("libhiprtc.so")?;
            Ok(HipApi {
                hip_init: load_sym(h_hip, "hipInit")?,
                hip_set_device: load_sym(h_hip, "hipSetDevice")?,
                hip_malloc: load_sym(h_hip, "hipMalloc")?,
                hip_free: load_sym(h_hip, "hipFree")?,
                hip_memcpy: load_sym(h_hip, "hipMemcpy")?,
                hip_sync: load_sym(h_hip, "hipDeviceSynchronize")?,
                hip_mod_load: load_sym(h_hip, "hipModuleLoadData")?,
                hip_mod_unload: load_sym(h_hip, "hipModuleUnload")?,
                hip_mod_get_fn: load_sym(h_hip, "hipModuleGetFunction")?,
                hip_mod_launch: load_sym(h_hip, "hipModuleLaunchKernel")?,
                hip_stream_create: load_sym(h_hip, "hipStreamCreate")?,
                hip_stream_destroy: load_sym(h_hip, "hipStreamDestroy")?,
                hip_stream_sync: load_sym(h_hip, "hipStreamSynchronize")?,
                hip_stream_begin_capture: load_sym(h_hip, "hipStreamBeginCapture")?,
                hip_stream_end_capture: load_sym(h_hip, "hipStreamEndCapture")?,
                hip_graph_instantiate: load_sym(h_hip, "hipGraphInstantiate")?,
                hip_graph_destroy: load_sym(h_hip, "hipGraphDestroy")?,
                hip_graph_exec_destroy: load_sym(h_hip, "hipGraphExecDestroy")?,
                hip_graph_launch: load_sym(h_hip, "hipGraphLaunch")?,
                rtc_create: load_sym(h_rtc, "hiprtcCreateProgram")?,
                rtc_compile: load_sym(h_rtc, "hiprtcCompileProgram")?,
                rtc_log_size: load_sym(h_rtc, "hiprtcGetProgramLogSize")?,
                rtc_log: load_sym(h_rtc, "hiprtcGetProgramLog")?,
                rtc_code_size: load_sym(h_rtc, "hiprtcGetCodeSize")?,
                rtc_code: load_sym(h_rtc, "hiprtcGetCode")?,
                rtc_destroy: load_sym(h_rtc, "hiprtcDestroyProgram")?,
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
}

fn check_hip(err: HipError, ctx: &str) -> Result<(), String> {
    if err == 0 {
        Ok(())
    } else {
        Err(format!("HIP error {err} in {ctx}"))
    }
}

pub fn hip_init_device(dev: i32) -> Result<(), String> {
    let a = api()?;
    unsafe {
        check_hip((a.hip_init)(0), "hipInit")?;
        check_hip((a.hip_set_device)(dev), "hipSetDevice")?;
    }
    Ok(())
}

pub fn hip_sync() -> Result<(), String> {
    let a = api()?;
    unsafe { check_hip((a.hip_sync)(), "hipDeviceSynchronize") }
}

pub struct HipBuffer<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Copy> HipBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        let a = api()?;
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let mut ptr = ptr::null_mut();
        unsafe { check_hip((a.hip_malloc)(&mut ptr, bytes), "hipMalloc")? };
        Ok(Self {
            ptr,
            len,
            _marker: std::marker::PhantomData,
        })
    }

    pub fn from_slice(data: &[T]) -> Result<Self, String> {
        let mut buf = Self::alloc(data.len())?;
        buf.copy_from_slice(data)?;
        Ok(buf)
    }

    pub fn copy_from_slice(&mut self, data: &[T]) -> Result<(), String> {
        assert_eq!(data.len(), self.len, "HipBuffer H2D length mismatch");
        if self.len == 0 {
            return Ok(());
        }
        let a = api()?;
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            check_hip(
                (a.hip_memcpy)(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ),
                "hipMemcpy H2D",
            )
        }
    }

    pub fn copy_prefix_from_slice(&mut self, data: &[T]) -> Result<(), String> {
        assert!(data.len() <= self.len, "HipBuffer H2D prefix overflow ({} > {})", data.len(), self.len);
        if data.is_empty() {
            return Ok(());
        }
        let a = api()?;
        let bytes = data.len() * std::mem::size_of::<T>();
        unsafe {
            check_hip(
                (a.hip_memcpy)(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    bytes,
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ),
                "hipMemcpy H2D prefix",
            )
        }
    }

    pub fn copy_to_vec(&self) -> Result<Vec<T>, String>
    where
        T: Default,
    {
        let mut out = vec![T::default(); self.len];
        if self.len > 0 {
            let a = api()?;
            let bytes = self.len * std::mem::size_of::<T>();
            unsafe {
                check_hip(
                    (a.hip_memcpy)(
                        out.as_mut_ptr() as *mut c_void,
                        self.ptr,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    ),
                    "hipMemcpy D2H",
                )?;
            }
        }
        Ok(out)
    }

    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl<T> Drop for HipBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Ok(a) = api() {
                unsafe {
                    let _ = (a.hip_free)(self.ptr);
                }
            }
        }
    }
}

pub struct HipModule {
    module: *mut c_void,
}

impl HipModule {
    pub fn compile_and_load(src: &str, name: &str, arch: &str) -> Result<Self, String> {
        let a = api()?;
        let c_src = CString::new(src).map_err(|e| format!("nul in kernel source: {e}"))?;
        let c_name = CString::new(name).map_err(|e| format!("nul in kernel name: {e}"))?;
        let opt_arch = CString::new(format!("--offload-arch={arch}")).unwrap();
        let opt_o3 = CString::new("-O3").unwrap();
        let opts = [opt_arch.as_ptr(), opt_o3.as_ptr()];

        let mut prog = ptr::null_mut();
        unsafe {
            let rc = (a.rtc_create)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            );
            if rc != 0 {
                return Err(format!("hiprtcCreateProgram failed: {rc}"));
            }
            let comp_rc = (a.rtc_compile)(prog, opts.len() as c_int, opts.as_ptr());
            if comp_rc != 0 {
                let mut log_sz = 0usize;
                (a.rtc_log_size)(prog, &mut log_sz);
                let mut log_buf = vec![0u8; log_sz.max(1)];
                (a.rtc_log)(prog, log_buf.as_mut_ptr() as *mut c_char);
                (a.rtc_destroy)(&mut prog);
                let log = CStr::from_bytes_until_nul(&log_buf)
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| String::from_utf8_lossy(&log_buf).into_owned());
                return Err(format!("hiprtcCompileProgram({name}) failed ({comp_rc}):\n{log}"));
            }
            let mut code_sz = 0usize;
            (a.rtc_code_size)(prog, &mut code_sz);
            let mut code = vec![0u8; code_sz];
            (a.rtc_code)(prog, code.as_mut_ptr() as *mut c_char);
            (a.rtc_destroy)(&mut prog);

            let mut module = ptr::null_mut();
            check_hip(
                (a.hip_mod_load)(&mut module, code.as_ptr() as *const c_void),
                "hipModuleLoadData",
            )?;
            Ok(Self { module })
        }
    }

    pub fn get_function(&self, fn_name: &str) -> Result<HipFunction, String> {
        let a = api()?;
        let c_name = CString::new(fn_name).map_err(|e| format!("nul in fn name: {e}"))?;
        let mut func = ptr::null_mut();
        unsafe {
            check_hip(
                (a.hip_mod_get_fn)(&mut func, self.module, c_name.as_ptr()),
                fn_name,
            )?;
        }
        Ok(HipFunction { func })
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            if let Ok(a) = api() {
                unsafe {
                    let _ = (a.hip_mod_unload)(self.module);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct HipFunction {
    func: *mut c_void,
}

impl HipFunction {
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        self.launch_on_stream(grid, block, shared_bytes, ptr::null_mut(), params)
    }

    pub unsafe fn launch_on_stream(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let a = api()?;
        check_hip(
            (a.hip_mod_launch)(
                self.func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_bytes,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
        )
    }
}

pub struct HipStream {
    stream: *mut c_void,
}

impl HipStream {
    pub fn new() -> Result<Self, String> {
        let a = api()?;
        let mut stream = ptr::null_mut();
        unsafe { check_hip((a.hip_stream_create)(&mut stream), "hipStreamCreate")? };
        Ok(Self { stream })
    }

    pub fn raw(&self) -> *mut c_void {
        self.stream
    }

    pub fn sync(&self) -> Result<(), String> {
        let a = api()?;
        unsafe { check_hip((a.hip_stream_sync)(self.stream), "hipStreamSynchronize") }
    }

    pub fn begin_capture(&self) -> Result<(), String> {
        let a = api()?;
        unsafe {
            check_hip(
                (a.hip_stream_begin_capture)(self.stream, 0),
                "hipStreamBeginCapture",
            )
        }
    }

    pub fn end_capture(&self) -> Result<HipGraphExec, String> {
        let a = api()?;
        let mut graph = ptr::null_mut();
        let mut exec = ptr::null_mut();
        unsafe {
            check_hip(
                (a.hip_stream_end_capture)(self.stream, &mut graph),
                "hipStreamEndCapture",
            )?;
            let rc = (a.hip_graph_instantiate)(
                &mut exec,
                graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            );
            let _ = (a.hip_graph_destroy)(graph);
            check_hip(rc, "hipGraphInstantiate")?;
        }
        Ok(HipGraphExec { exec })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            if let Ok(a) = api() {
                unsafe {
                    let _ = (a.hip_stream_destroy)(self.stream);
                }
            }
        }
    }
}

pub struct HipGraphExec {
    exec: *mut c_void,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<(), String> {
        let a = api()?;
        unsafe { check_hip((a.hip_graph_launch)(self.exec, stream.raw()), "hipGraphLaunch") }
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            if let Ok(a) = api() {
                unsafe {
                    let _ = (a.hip_graph_exec_destroy)(self.exec);
                }
            }
        }
    }
}
