//! Zero-overhead Rust FFI wrapper around real `libmujoco.so.2.3.3` for exact
//! `HalfCheetah-v4` simulation (`frame_skip = 5`, `dt = 0.05`, `ctrl_cost = 0.1 * ||a||^2`).
//!
//! `HcModel` wraps a read-only `mjModel*` (`Send + Sync` per MuJoCo's threading
//! contract); each Rayon worker owns a reusable `HcEnv` (`mjData*`) with zero
//! per-step or per-episode allocations.

use std::ffi::{c_char, c_double, c_int, c_void, CStr, CString};
use std::path::Path;
use std::sync::Arc;

use rand::Rng;

pub const HC_OBS_DIM: usize = 17;
pub const HC_ACT_DIM: usize = 6;
pub const HC_FRAME_SKIP: c_int = 5;
pub const HC_EPISODE_LEN: usize = 1000;
pub const HC_RESET_NOISE: f64 = 0.1;

pub const DEFAULT_HC_XML: &str = "/home/marvin/Documents/repositories/cleanrl/.venv/lib/python3.10/site-packages/gymnasium/envs/mujoco/assets/half_cheetah.xml";

extern "C" {
    fn hc_mj_load_xml(xml_path: *const c_char, err_buf: *mut c_char, err_sz: c_int) -> *mut c_void;
    fn hc_mj_free_model(m: *mut c_void);
    fn hc_mj_make_data(m: *const c_void) -> *mut c_void;
    fn hc_mj_free_data(d: *mut c_void);
    fn hc_mj_nq(m: *const c_void) -> c_int;
    fn hc_mj_nv(m: *const c_void) -> c_int;
    fn hc_mj_nu(m: *const c_void) -> c_int;
    fn hc_mj_timestep(m: *const c_void) -> c_double;
    fn hc_mj_reset(
        m: *const c_void,
        d: *mut c_void,
        qpos_noise: *const c_double,
        qvel_noise: *const c_double,
        obs_out: *mut c_double,
    );
    fn hc_mj_step(
        m: *const c_void,
        d: *mut c_void,
        action: *const c_double,
        frame_skip: c_int,
        obs_out: *mut c_double,
    ) -> c_double;
}

/// Shared read-only MuJoCo `mjModel` for `HalfCheetah-v4`.
pub struct HcModel {
    raw: *mut c_void,
}

// MuJoCo guarantees `const mjModel*` is immutable during `mj_resetData`/`mj_forward`/`mj_step`.
unsafe impl Send for HcModel {}
unsafe impl Sync for HcModel {}

impl HcModel {
    pub fn load(xml_path: impl AsRef<Path>) -> Result<Arc<Self>, String> {
        let s = xml_path
            .as_ref()
            .to_str()
            .ok_or_else(|| "non-UTF-8 XML path".to_string())?;
        let c_path = CString::new(s).map_err(|e| format!("invalid XML path: {e}"))?;
        let mut err = [0 as c_char; 1024];
        let raw = unsafe { hc_mj_load_xml(c_path.as_ptr(), err.as_mut_ptr(), err.len() as c_int) };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("mj_loadXML({s}) failed: {msg}"));
        }
        let nq = unsafe { hc_mj_nq(raw) };
        let nv = unsafe { hc_mj_nv(raw) };
        let nu = unsafe { hc_mj_nu(raw) };
        if nq != 9 || nv != 9 || nu != 6 {
            unsafe { hc_mj_free_model(raw) };
            return Err(format!(
                "unexpected HalfCheetah dims: nq={nq}, nv={nv}, nu={nu} (expected 9, 9, 6)"
            ));
        }
        Ok(Arc::new(Self { raw }))
    }

    pub fn load_default() -> Result<Arc<Self>, String> {
        let path = std::env::var("HC_XML").unwrap_or_else(|_| DEFAULT_HC_XML.to_string());
        Self::load(path)
    }

    pub fn timestep(&self) -> f64 {
        unsafe { hc_mj_timestep(self.raw) }
    }
}

impl Drop for HcModel {
    fn drop(&mut self) {
        unsafe { hc_mj_free_model(self.raw) };
    }
}

/// Thread-local reusable MuJoCo `mjData` workspace for `HalfCheetah-v4`.
pub struct HcEnv {
    model: Arc<HcModel>,
    data: *mut c_void,
}

unsafe impl Send for HcEnv {}

impl HcEnv {
    pub fn new(model: Arc<HcModel>) -> Self {
        let data = unsafe { hc_mj_make_data(model.raw) };
        assert!(!data.is_null(), "mj_makeData returned null");
        Self { model, data }
    }

    #[inline]
    pub fn reset_with_noise(
        &mut self,
        qpos_noise: &[f64; 9],
        qvel_noise: &[f64; 9],
    ) -> [f64; HC_OBS_DIM] {
        let mut obs = [0.0f64; HC_OBS_DIM];
        unsafe {
            hc_mj_reset(
                self.model.raw,
                self.data,
                qpos_noise.as_ptr(),
                qvel_noise.as_ptr(),
                obs.as_mut_ptr(),
            );
        }
        obs
    }

    #[inline]
    pub fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> [f64; HC_OBS_DIM] {
        let mut qp = [0.0f64; 9];
        let mut qv = [0.0f64; 9];
        for i in 0..9 {
            qp[i] = rng.gen_range(-HC_RESET_NOISE..HC_RESET_NOISE);
            qv[i] = HC_RESET_NOISE * gauss_f64(rng);
        }
        self.reset_with_noise(&qp, &qv)
    }

    #[inline]
    pub fn step(&mut self, action: &[f64; HC_ACT_DIM]) -> ([f64; HC_OBS_DIM], f64) {
        let mut obs = [0.0f64; HC_OBS_DIM];
        let r = unsafe {
            hc_mj_step(
                self.model.raw,
                self.data,
                action.as_ptr(),
                HC_FRAME_SKIP,
                obs.as_mut_ptr(),
            )
        };
        (obs, r)
    }
}

impl Drop for HcEnv {
    fn drop(&mut self) {
        unsafe { hc_mj_free_data(self.data) };
    }
}

#[inline]
fn gauss_f64<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    let u1: f64 = rng.gen::<f64>().max(1e-12);
    let u2: f64 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::stream_rng;

    #[test]
    fn half_cheetah_loads_and_steps_deterministically() {
        let model = HcModel::load_default().expect("load half_cheetah.xml");
        assert!((model.timestep() - 0.01).abs() < 1e-12);
        let mut env = HcEnv::new(model.clone());
        let obs0 = env.reset_with_noise(&[0.0; 9], &[0.0; 9]);
        assert!(obs0.iter().all(|v| v.is_finite()));
        let mut total_r = 0.0;
        for t in 0..200 {
            let phase = (t as f64) * 0.25;
            let act = [
                phase.sin(),
                (phase + 0.5).cos(),
                (phase + 1.0).sin(),
                (phase + 1.5).cos(),
                (phase + 2.0).sin(),
                (phase + 2.5).cos(),
            ];
            let (obs, r) = env.step(&act);
            assert!(obs.iter().all(|v| v.is_finite()));
            assert!(r.is_finite());
            total_r += r;
        }
        // Re-run with identical initial noise and verify exact determinism.
        let mut env2 = HcEnv::new(model);
        let obs0_b = env2.reset_with_noise(&[0.0; 9], &[0.0; 9]);
        assert_eq!(obs0, obs0_b);
        let mut total_r2 = 0.0;
        for t in 0..200 {
            let phase = (t as f64) * 0.25;
            let act = [
                phase.sin(),
                (phase + 0.5).cos(),
                (phase + 1.0).sin(),
                (phase + 1.5).cos(),
                (phase + 2.0).sin(),
                (phase + 2.5).cos(),
            ];
            let (_, r) = env2.step(&act);
            total_r2 += r;
        }
        assert_eq!(total_r, total_r2);

        // Quick seeded reset sanity check.
        let mut rng = stream_rng(42, 0);
        let obs_r = env2.reset(&mut rng);
        assert!(obs_r.iter().all(|v| v.is_finite()));
    }
}
