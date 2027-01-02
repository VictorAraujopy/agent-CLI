//! The model: what the conversation asks of it, the llama-server that holds it, and how its replies are read.

pub mod chat_completions;
pub mod generation;
pub mod http;
pub mod loader;
pub mod memory;
pub mod model;
