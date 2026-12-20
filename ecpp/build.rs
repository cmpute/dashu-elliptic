//! The commit the crate is built from, as `DASHU_ECPP_COMMIT` for the code.

use std::process::Command;

fn main() {
    let commit = std::env::var("DASHU_ECPP_COMMIT").ok().or_else(git_commit).unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=DASHU_ECPP_COMMIT={commit}");
}

/// The short hash of the commit at the head of the checkout, `-dirty` when it
/// has changes; `None` when git is not there or the directory is not one.
fn git_commit() -> Option<String> {
    let hash = String::from_utf8(Command::new("git").args(["log", "-1", "--format=%h"]).output().ok()?.stdout).ok()?;
    let hash = hash.trim();
    if hash.is_empty() {
        return None;
    }
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .map(|out| !out.stdout.is_empty())
        .unwrap_or(false);
    Some(format!("{hash}{}", if dirty { "-dirty" } else { "" }))
}
