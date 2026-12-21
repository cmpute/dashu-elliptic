//! Compiles the CUDA kernels with nvcc and has the crate embed them.
//!
//! One fatbin per (family, L) variant, each holding SASS for the target
//! architectures and PTX for the highest of them (so that a newer GPU can
//! still JIT it).  The kernels are loaded at run time through the CUDA
//! driver; nothing is linked.
//!
//! The families are solo, warp and wide (the schoolbook kernels of
//! gpu_mont.cuh, L the limbs a thread holds) and the transform family
//! (kernels/nmul_kernels.cuh), whose L is the log2 of the transform length.
//!
//! Environment:
//!
//! - `DASHU_MONTY_CUDA_ARCH`: target architectures, `89` or several
//!   (`80;89`).  Default: what `nvidia-smi` reports for this machine.
//! - `DASHU_MONTY_CUDA_PROFILE`: `min` or `full` (default `full`).
//! - `DASHU_MONTY_CUDA_NVCC`: path of nvcc.
//! - `DASHU_MONTY_CUDA_JOBS`: how many nvcc processes to run at once.
//! - `DASHU_MONTY_CUDA_LADDER_MAX_L`: the largest L the ladder kernels are
//!   built for (default 16; 0 for none).
//! - `DASHU_MONTY_CUDA_POW_W`: the window of the power kernels, for every
//!   variant: 1 to 4 (default: what [`pow_window`] picks for the variant).
//!
//! The transform family is in both profiles, whatever the ladder limit;
//! its ladder kernels follow the limit like the others' (its L is 10 to
//! 12, so the default build has them).

use std::collections::VecDeque;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const ENV_VARS: &[&str] = &[
    "DASHU_MONTY_CUDA_ARCH",
    "DASHU_MONTY_CUDA_PROFILE",
    "DASHU_MONTY_CUDA_NVCC",
    "DASHU_MONTY_CUDA_JOBS",
    "DASHU_MONTY_CUDA_LADDER_MAX_L",
    "DASHU_MONTY_CUDA_POW_W",
];

const LADDER_MAX_L: u32 = 16;

/// The window of the power kernels of a variant: the bits of the exponent a
/// round handles, with W + 1 products (kernels/pow.cuh).  A wider window is
/// fewer products a bit, and 2^W - 1 numbers more in registers.
///
/// Timed on an L20, batches of one to 256 instances, 1 to 24000 bits: W = 4
/// was the fastest of 1 to 4 for every family and L but two, where W = 3
/// was faster: the warp family at L = 5, by 13 to 15 %, and the solo family
/// from L = 18 on, by 4 to 7 %.
fn pow_window(family: u8, l: u32) -> u32 {
    match (family, l) {
        (0, 18..) | (1, 5) => 3,
        _ => 4,
    }
}

/// The transform lengths of the transform family, as their log2: 1024 to
/// 4096 digits, one block of D / 8 threads an instance.  LG 10 to 12 take
/// moduli from 14300 to 81884 bits (kernels/nmul_kernels.cuh).
pub const NMUL_LGS: &[u32] = &[10, 11, 12];

/// The variants of a profile as (family, L): family 0 is solo, 1 warp, 2
/// wide, 3 the transform family.
///
/// `min` stops at L = 16 and leaves out the wide family; `full` covers the
/// ranges of the reference kernels (solo: odd L only up to 16).  The
/// transform family is in both.
fn variants(profile: &str) -> Vec<(u8, u32)> {
    let (solo_max, warp_max, wide) = match profile {
        "min" => (16, 16, false),
        "full" => (28, 24, true),
        other => panic!("DASHU_MONTY_CUDA_PROFILE must be min or full, not {other:?}"),
    };
    let mut v = Vec::new();
    for l in 1..=solo_max {
        if l % 2 == 0 || l <= 16 {
            v.push((0, l));
        }
    }
    v.extend((1..=warp_max).map(|l| (1, l)));
    if wide {
        v.extend((2..=warp_max).map(|l| (2, l)));
    }
    v.extend(NMUL_LGS.iter().map(|&l| (3, l)));
    v
}

fn family_letter(family: u8) -> &'static str {
    match family {
        0 => "s",
        1 => "w",
        2 => "W",
        3 => "n",
        _ => unreachable!(),
    }
}

fn find_nvcc() -> PathBuf {
    if let Some(p) = env::var_os("DASHU_MONTY_CUDA_NVCC") {
        let p = PathBuf::from(p);
        assert!(
            p.is_file(),
            "DASHU_MONTY_CUDA_NVCC: {} is not a file",
            p.display()
        );
        return p;
    }
    if let Some(path) = env::var_os("PATH") {
        for dir in env::split_paths(&path) {
            let c = dir.join("nvcc");
            if c.is_file() {
                return c;
            }
        }
    }
    let mut candidates: Vec<PathBuf> = ["CUDA_HOME", "CUDA_PATH"]
        .iter()
        .filter_map(env::var_os)
        .map(|base| PathBuf::from(base).join("bin").join("nvcc"))
        .collect();
    candidates.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    candidates.into_iter().find(|c| c.is_file()).expect(
        "nvcc not found: install the CUDA toolkit, or set DASHU_MONTY_CUDA_NVCC \
         to the path of nvcc",
    )
}

/// The CUDA version of the toolkit, as nvcc reports it: 13000 for 13.0.
fn toolkit_version(nvcc: &Path) -> u32 {
    let out = Command::new(nvcc)
        .arg("--version")
        .output()
        .expect("cannot run nvcc --version");
    let text = String::from_utf8_lossy(&out.stdout);
    let release = text
        .lines()
        .find_map(|l| l.split_once("release "))
        .map(|(_, r)| r);
    let Some(release) = release else {
        panic!("cannot find the release in the output of nvcc --version:\n{text}");
    };
    let mut it = release.split(|c: char| c == '.' || !c.is_ascii_digit());
    let major: u32 = it.next().unwrap().parse().expect("nvcc release major");
    let minor: u32 = it.next().unwrap().parse().expect("nvcc release minor");
    major * 1000 + minor
}

/// The architectures to compile for, from DASHU_MONTY_CUDA_ARCH or nvidia-smi.
fn target_arches() -> Vec<u32> {
    if let Some(list) = env::var_os("DASHU_MONTY_CUDA_ARCH") {
        let list = list.to_string_lossy();
        let mut arches: Vec<u32> = list
            .split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .map(|s| {
                let a: u32 = s
                    .parse()
                    .expect("DASHU_MONTY_CUDA_ARCH must hold numbers like 89");
                assert!(a / 10 >= 5 && a % 10 < 10, "not a compute capability: {a}");
                a
            })
            .collect();
        arches.sort_unstable();
        arches.dedup();
        assert!(!arches.is_empty(), "DASHU_MONTY_CUDA_ARCH is empty");
        return arches;
    }
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output();
    let text = match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ => panic!(
            "cannot find the GPU architecture with nvidia-smi; \
             set DASHU_MONTY_CUDA_ARCH (for example 89)"
        ),
    };
    let mut arches: Vec<u32> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (maj, min) = l
                .split_once('.')
                .unwrap_or_else(|| panic!("unexpected compute capability {l:?}"));
            format!("{maj}{min}").parse().expect("compute capability")
        })
        .collect();
    arches.sort_unstable();
    arches.dedup();
    assert!(
        !arches.is_empty(),
        "nvidia-smi reports no GPU; set DASHU_MONTY_CUDA_ARCH"
    );
    arches
}

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=build.rs");
    for v in ENV_VARS {
        println!("cargo:rerun-if-env-changed={v}");
    }

    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let kernels = manifest.join("kernels");
    let cubin_dir = out.join("fatbin");
    fs::create_dir_all(&cubin_dir).expect("create OUT_DIR/fatbin");

    let nvcc = find_nvcc();
    let toolkit = toolkit_version(&nvcc);
    let arches = target_arches();
    let profile = env::var("DASHU_MONTY_CUDA_PROFILE").unwrap_or_else(|_| "full".into());
    let variants = variants(&profile);
    let ladder_max_l: u32 = env::var("DASHU_MONTY_CUDA_LADDER_MAX_L")
        .ok()
        .map(|l| {
            let l: u32 = l
                .parse()
                .expect("DASHU_MONTY_CUDA_LADDER_MAX_L must be a number");
            assert!(l <= 28, "DASHU_MONTY_CUDA_LADDER_MAX_L is at most 28");
            l
        })
        .unwrap_or(LADDER_MAX_L);
    let pow_w: Option<u32> = env::var("DASHU_MONTY_CUDA_POW_W").ok().map(|w| {
        let w: u32 = w.parse().expect("DASHU_MONTY_CUDA_POW_W must be a number");
        assert!((1..=4).contains(&w), "DASHU_MONTY_CUDA_POW_W is 1 to 4");
        w
    });
    let jobs: usize = env::var("DASHU_MONTY_CUDA_JOBS")
        .ok()
        .map(|j| j.parse().expect("DASHU_MONTY_CUDA_JOBS must be a number"))
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        });

    // SASS for every architecture; PTX for the highest, for JIT on newer GPUs.
    let mut gencode: Vec<String> = arches
        .iter()
        .map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}"))
        .collect();
    let top = arches[arches.len() - 1];
    gencode.push(format!("-gencode=arch=compute_{top},code=compute_{top}"));

    let queue: Arc<Mutex<VecDeque<(u8, u32)>>> = Arc::new(Mutex::new(variants.clone().into()));
    let failures = Arc::new(Mutex::new(Vec::new()));
    let started = Instant::now();

    thread::scope(|scope| -> () {
        let workers = jobs.min(variants.len()).max(1);
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let queue = Arc::clone(&queue);
            let failures = Arc::clone(&failures);
            let gencode = &gencode;
            let nvcc = &nvcc;
            let cubin_dir = &cubin_dir;
            let kernels = &kernels;
            handles.push(scope.spawn(move || loop {
                let Some((family, l)) = queue.lock().unwrap().pop_front() else {
                    return;
                };
                let name = format!("{}{l}.fatbin", family_letter(family));
                let out_file = cubin_dir.join(&name);
                let output = Command::new(nvcc)
                    .arg("-fatbin")
                    .arg("-O3")
                    .arg("-std=c++17")
                    .args(gencode.iter())
                    .arg(format!("-I{}", kernels.display()))
                    .arg(format!("-DDMC_FAMILY={family}"))
                    .arg(format!("-DDMC_L={l}"))
                    .arg(format!("-DDMC_LADDERS={}", u8::from(l <= ladder_max_l)))
                    .arg(format!(
                        "-DDMC_POW_W={}",
                        pow_w.unwrap_or_else(|| pow_window(family, l))
                    ))
                    .arg("-o")
                    .arg(&out_file)
                    .arg(kernels.join("inst.cu"))
                    .output();
                match output {
                    Ok(o) if o.status.success() => {}
                    Ok(o) => failures.lock().unwrap().push(format!(
                        "nvcc failed for family {family}, L {l}:\n{}\n{}",
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr),
                    )),
                    Err(e) => failures
                        .lock()
                        .unwrap()
                        .push(format!("cannot run nvcc for family {family}, L {l}: {e}")),
                }
            }));
        }
        for h in handles {
            h.join().expect("nvcc worker panicked");
        }
    });

    let failures = failures.lock().unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));

    // The table the crate includes.
    let mut table = String::new();
    table.push_str("pub const TOOLKIT: u32 = ");
    table.push_str(&toolkit.to_string());
    table.push_str(";\npub const ARCHES: &[u32] = &[");
    for a in &arches {
        table.push_str(&a.to_string());
        table.push(',');
    }
    table.push_str("];\npub struct Variant {\n    pub family: u32,\n    pub l: u32,\n    pub fatbin: &'static [u8],\n    /// whether the ladder kernels are in it\n    pub ladders: bool,\n    /// the window of the power kernel: bits of the exponent a round handles\n    pub pow_w: u32,\n}\n");
    table.push_str("pub const LADDER_MAX_L: u32 = ");
    table.push_str(&ladder_max_l.to_string());
    table.push_str(";\n");
    table.push_str("pub static VARIANTS: &[Variant] = &[\n");
    let mut total = 0usize;
    for &(family, l) in &variants {
        let name = format!("{}{l}.fatbin", family_letter(family));
        let path = cubin_dir.join(&name);
        total += fs::metadata(&path).unwrap().len() as usize;
        table.push_str(&format!(
            "    Variant {{ family: {family}, l: {l}, fatbin: include_bytes!({:?}), ladders: {}, pow_w: {} }},\n",
            path.to_str().unwrap(),
            l <= ladder_max_l,
            pow_w.unwrap_or_else(|| pow_window(family, l)),
        ));
    }
    table.push_str("];\n");
    fs::write(out.join("variants.rs"), table).expect("write OUT_DIR/variants.rs");

    println!("cargo:rustc-env=DASHU_MONTY_CUDA_TOOLKIT={toolkit}");
    println!(
        "cargo:warning=dashu-monty-cuda: {} kernel variants for sm {:?} (profile {profile}, ladders up to L = {ladder_max_l}, power window {}, CUDA toolkit {toolkit}, {} KiB embedded) compiled in {:.1}s",
        variants.len(),
        arches,
        pow_w.map_or_else(|| "by L".to_string(), |w| w.to_string()),
        total / 1024,
        started.elapsed().as_secs_f64(),
    );
}
