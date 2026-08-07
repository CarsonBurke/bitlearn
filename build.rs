//! Compile CUDA kernel to PTX when the `cuda` feature is enabled.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/eval_agents.cu");
    println!("cargo:rerun-if-changed=build.rs");

    let cuda = env::var("CARGO_FEATURE_CUDA").is_ok();
    if !cuda {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("eval_agents.ptx");
    let cu = PathBuf::from("kernels/eval_agents.cu");

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".into());

    // Prefer sm_120 (RTX 50-series); fall back to portable PTX for compute_90.
    let arch_flags: &[&[&str]] = &[
        &["-arch=sm_120"],
        &["-arch=sm_90"],
        &["-arch=compute_90", "-code=compute_90"],
        &["-gencode", "arch=compute_80,code=compute_80"],
    ];

    let mut last_err = String::new();
    let mut ok = false;
    for arch in arch_flags {
        let mut cmd = Command::new(&nvcc);
        cmd.arg("-ptx")
            .arg("-O3")
            .arg("-std=c++17")
            .arg("--fmad=false") // closer parity with Rust f32
            .args(*arch)
            .arg(&cu)
            .arg("-o")
            .arg(&ptx_path);
        match cmd.output() {
            Ok(out) if out.status.success() => {
                println!("cargo:rustc-env=BITLEARN_PTX={}", ptx_path.display());
                println!(
                    "cargo:warning=bitlearn: compiled CUDA PTX with {:?}",
                    arch
                );
                ok = true;
                break;
            }
            Ok(out) => {
                last_err = format!(
                    "nvcc {:?} failed:\n{}\n{}",
                    arch,
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            Err(e) => {
                last_err = format!("failed to spawn nvcc ({nvcc}): {e}");
                break;
            }
        }
    }

    if !ok {
        // Soft-fail: still build crate; runtime will report CUDA unavailable.
        println!("cargo:warning=bitlearn: CUDA PTX compile failed — GPU eval disabled: {last_err}");
        // include_str! requires a file to exist
        let _ = std::fs::write(
            &ptx_path,
            format!(
                "// bitlearn PTX compile failed — GPU eval unavailable\n// {last_err}\n.version 8.0\n.target sm_80\n.address_size 64\n"
            ),
        );
        let _ = std::fs::write(out_dir.join("eval_agents.ptx.missing"), &last_err);
    }
    println!("cargo:rustc-env=BITLEARN_PTX={}", ptx_path.display());
}
