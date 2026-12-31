//! A request to stop, made in the thread of the screen and seen by main while it waits for a reply or runs a tool.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// A flag that threads share: a stop asked for in one copy is seen in all of them.
#[derive(Clone, Default)]
pub struct StopFlag {
    asked: Arc<AtomicBool>,
}

impl StopFlag {
    /// Ask whoever looks at the flag to stop.
    pub fn ask(&self) {
        self.asked.store(true, Ordering::SeqCst);
    }

    /// Tell whether a stop was asked for since the flag was last cleared.
    pub fn was_asked(&self) -> bool {
        self.asked.load(Ordering::SeqCst)
    }

    /// Forget the stop, because something new starts.
    pub fn clear(&self) {
        self.asked.store(false, Ordering::SeqCst);
    }
}
