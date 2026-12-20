//! The commit the crate is built from, as `DASHU_ECPP_COMMIT` for the code.

use std::process::Command;
use std::path::PathBuf;

fn main() {
    let commit = std::env::var("DASHU_ECPP_COMMIT").ok().or_else(git_commit).unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=DASHU_ECPP_COMMIT={commit}");
    // the head moves without a change of the files of the package (a commit
    // of another crate, a checkout): the build script has to run again for
    // the hash to follow it
    let (git_dir, common_dir) = (git_dir(&["--git-dir"]), git_dir(&["--git-common-dir"]));
    if let Some(head) = git_dir.as_ref().map(|dir| dir.join("HEAD")) {
        println!("cargo:rerun-if-changed={}", head.display());
        if let Some(reference) = std::fs::read_to_string(&head).ok().and_then(|head| head.strip_prefix("ref: ").map(str::to_string)) {
            let reference = reference.trim().to_string();
            let dir = common_dir.as_ref().unwrap_or(git_dir.as_ref().expect("a git dir"));
            println!("cargo:rerun-if-changed={}", dir.join(&reference).display());
        }
    }
}

/// The directory of git that the option names, absolute, from the crate.
fn git_dir(options: &[&str]) -> Option<PathBuf> {
    let mut command = Command::new("git");
    command.args(["rev-parse"]).args(options);
    let out = String::from_utf8(command.output().ok()?.stdout).ok()?;
    let dir = PathBuf::from(out.trim());
    Some(if dir.is_absolute() { dir } else { std::env::current_dir().ok()?.join(dir) })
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
