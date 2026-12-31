//! The pieces of agent-CLI that main puts together: the settings, the models, the conversation, the tools, the history
//! and the screen.

pub mod agent;
pub mod arguments;
pub mod commands;
pub mod config;
pub mod history;
pub mod inference;
pub mod paths;
pub mod rag;
pub mod resume;
pub mod screen;
pub mod stop;
#[cfg(test)]
pub mod testing;
pub mod tools;
pub mod turn;

use std::error::Error;
use std::fmt;

/// The Result used in the whole project: any kind of error fits in it, and it can go from one thread to another.
pub type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// The error that ends the program. Rust writes it in the terminal with its Debug, which here is only the message.
pub struct Failure(Box<dyn Error + Send + Sync>);

impl fmt::Debug for Failure {
    /// Write the message.
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl From<Box<dyn Error + Send + Sync>> for Failure {
    /// Take the error of any function of the project, as the ? in main does.
    fn from(error: Box<dyn Error + Send + Sync>) -> Failure {
        Failure(error)
    }
}
