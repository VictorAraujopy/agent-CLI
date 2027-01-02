//! The memory a scheduled task waits for: no one is there to close what takes it, so the model loads once it fits.

use std::fs::{self, File};
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use crate::AppResult;

const GIB: u64 = 1024 * 1024 * 1024;

/// Wait for the task that runs now to end and for the memory the model needs, for up to 6 hours. The next task waits
/// for as long as the file returned is kept.
pub fn wait_for_memory(model_path: &Path) -> AppResult<File> {
    let model_file = File::open(model_path).map_err(|error| format!("{}: {error}", model_path.display()))?;
    model_file.lock()?;
    // The weights and, for the context and the rest of the machine, what the loading also leaves free.
    let memory_needed = model_file.metadata()?.len() + 3 * GIB;
    let give_up_at = Instant::now() + Duration::from_secs(6 * 60 * 60);
    while free_memory()? < memory_needed {
        if Instant::now() >= give_up_at {
            return Err("the task did not run: the memory the model needs was not free in 6 hours".into());
        }
        thread::sleep(Duration::from_secs(60));
    }
    Ok(model_file)
}

/// Return how many bytes of memory the system can give to a program now.
fn free_memory() -> AppResult<u64> {
    let free = if cfg!(target_os = "macos") {
        let finished = Command::new("memory_pressure").arg("-Q").output()?;
        free_memory_of_a_mac(&String::from_utf8_lossy(&finished.stdout))
    } else {
        free_memory_of_linux(&fs::read_to_string("/proc/meminfo")?)
    };
    free.ok_or_else(|| "the system did not tell how much memory is free".into())
}

/// Return the free bytes that memory_pressure tells, as a percentage of the whole memory.
fn free_memory_of_a_mac(told: &str) -> Option<u64> {
    let (_, after_the_label) = told.split_once("The system has ")?;
    let total: u64 = after_the_label.split(' ').next()?.parse().ok()?;
    let (_, percentage) = told.split_once("free percentage: ")?;
    let percentage: u64 = percentage.trim().strip_suffix('%')?.parse().ok()?;
    Some(total / 100 * percentage)
}

/// Return the free bytes that /proc/meminfo tells, in KiB.
fn free_memory_of_linux(told: &str) -> Option<u64> {
    let (_, after_the_label) = told.split_once("MemAvailable:")?;
    let kibibytes: u64 = after_the_label.split_whitespace().next()?.parse().ok()?;
    Some(kibibytes * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each system tells its free memory in a form of its own, and a text in neither form is not taken as a number.
    #[test]
    fn free_memory_is_read_as_each_system_tells_it() {
        let mac = "The system has 17179869184 (1048576 pages with a page size of 16384).\n\
                   System-wide memory free percentage: 50%\n";
        assert_eq!(free_memory_of_a_mac(mac), Some(17_179_869_184 / 100 * 50));
        let linux = "MemTotal:       16303412 kB\nMemFree:          812340 kB\nMemAvailable:    9000000 kB\n";
        assert_eq!(free_memory_of_linux(linux), Some(9_000_000 * 1024));
        assert_eq!((free_memory_of_a_mac("?"), free_memory_of_linux("?")), (None, None));
        assert!(free_memory().unwrap() > 0);
    }
}
