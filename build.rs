//! Compile the independent VM and soft-logic graph CUDA kernels to PTX.

use std::env;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

fn compile_ptx(source: &Path, ptx: &Path) -> Result<(), String> {
    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if Path::new("/opt/cuda/bin/nvcc").exists() {
            "/opt/cuda/bin/nvcc".into()
        } else {
            "nvcc".into()
        }
    });
    // Prefer sm_120 (RTX 50-series); retain the existing portable fallbacks.
    let arch_flags: &[&[&str]] = &[
        &["-arch=sm_120"],
        &["-arch=sm_90"],
        &["-arch=compute_90", "-code=compute_90"],
        &["-gencode", "arch=compute_80,code=compute_80"],
    ];
    let mut last_error = String::new();
    for arch in arch_flags {
        let output = Command::new(&nvcc)
            .arg("-ptx")
            .arg("-O3")
            .arg("-std=c++17")
            .arg("--fmad=false") // Match the CPU reference's unfused f32 arithmetic.
            .args(*arch)
            .arg(source)
            .arg("-o")
            .arg(ptx)
            .output();
        match output {
            Ok(output) if output.status.success() => {
                println!(
                    "cargo:warning=bitlearn: compiled {} with {:?}",
                    source.display(),
                    arch
                );
                return Ok(());
            }
            Ok(output) => {
                last_error = format!(
                    "nvcc {} {:?} failed:\n{}\n{}",
                    source.display(),
                    arch,
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Err(error) => return Err(format!("failed to spawn nvcc ({nvcc}): {error}")),
        }
    }
    Err(last_error)
}

fn main() {
    println!("cargo:rerun-if-changed=kernels/eval_agents.cu");
    println!("cargo:rerun-if-changed=kernels/eval_graph.cu");
    println!("cargo:rerun-if-changed=kernels/collective.cu");
    println!("cargo:rerun-if-changed=kernels/substrate.cu");
    println!("cargo:rerun-if-changed=kernels/softcpu.cu");
    println!("cargo:rerun-if-changed=kernels/graph_common.cuh");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=NVCC");
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    for (name, variable) in [
        ("eval_agents", "BITLEARN_PTX"),
        ("eval_graph", "BITLEARN_GRAPH_PTX"),
        ("collective", "BITLEARN_COLLECTIVE_PTX"),
        ("substrate", "BITLEARN_SUBSTRATE_PTX"),
        ("softcpu", "BITLEARN_SOFTCPU_PTX"),
    ] {
        let source = PathBuf::from(format!("kernels/{name}.cu"));
        let ptx = out_dir.join(format!("{name}.ptx"));
        let error = compile_ptx(&source, &ptx).err().unwrap_or_default();
        if !error.is_empty() {
            // Keep CPU-reference builds possible, but make device use fail
            // closed. Empty PTX cannot be confused with a working kernel; the
            // graph runtime reports the exact stored compiler error first.
            println!("cargo:warning=bitlearn: {name} CUDA PTX compilation failed: {error}");
            std::fs::write(&ptx, "").expect("write unavailable PTX marker");
        }
        std::fs::write(out_dir.join(format!("{name}.error")), &error)
            .expect("write CUDA compilation status");
        println!("cargo:rustc-env={variable}={}", ptx.display());
    }
}
