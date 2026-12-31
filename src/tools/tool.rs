//! What every tool offers: its description for the model, what the user sees of a call, and what runs it.

use std::fmt::Display;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::AppResult;
use crate::paths::{with_home_expanded, with_links_followed};
use crate::stop::StopFlag;

/// How a tool call ended: it ran, it failed, the user refused it, or the turn stopped before it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ending {
    Done,
    Failed,
    Denied,
    NotRun,
}

/// What a tool call gave: the text the model reads, a short summary for the screen, and how it ended.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    pub text: String,
    pub summary: String,
    pub ending: Ending,
}

/// A tool the model can ask for, acting from the folder the session started in.
pub trait Tool: Send + Sync {
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str;

    /// Return what the model reads about the tool.
    fn description(&self) -> String;

    /// Return the JSON Schema of the arguments of the tool.
    fn parameters(&self) -> Value;

    /// Return what the call acts on, for the screen: a path or a command.
    fn summary(&self, arguments: &Value) -> String;

    /// Return the lines the call would change, each marked + or -; none for a call that changes nothing.
    fn preview(&self, _arguments: &Value) -> Vec<String> {
        Vec::new()
    }

    /// Tell whether the user has to allow the call before it runs; a path that cannot be used is an error.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool>;

    /// Do what the call asks and return its result, or why it could not. A long run ends at a stop.
    fn run(&self, arguments: &Value, stop_requested: &StopFlag) -> AppResult<ToolResult>;
}

impl Ending {
    /// Return the ending in words, as the history keeps it.
    pub fn in_words(self) -> &'static str {
        match self {
            Ending::Done => "done",
            Ending::Failed => "failed",
            Ending::Denied => "denied",
            Ending::NotRun => "not run",
        }
    }

    /// Return the ending that the history kept in words, or None for words that are not of an ending.
    pub fn from_words(words: &str) -> Option<Ending> {
        let endings = [Ending::Done, Ending::Failed, Ending::Denied, Ending::NotRun];
        endings.into_iter().find(|ending| ending.in_words() == words)
    }
}

/// Return the tool as it is offered to the model, in the chat completions format.
pub fn schema_of(tool: &dyn Tool) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": tool.name(),
            "description": tool.description(),
            "parameters": tool.parameters(),
        },
    })
}

/// Return an argument that is a text. The toolbox checks every argument first, so only an optional one can be empty.
pub fn text_argument<'a>(arguments: &'a Value, name: &str) -> &'a str {
    arguments[name].as_str().unwrap_or_default()
}

/// Return the path a call names, links followed: ~ is the home folder, and a relative path starts at the working one.
pub fn path_in(working_folder: &Path, path_written: &str) -> AppResult<PathBuf> {
    let unusable = |reason: &dyn Display| format!("{path_written:?} is not a path that can be used: {reason}");
    if path_written.contains('\0') {
        return Err(unusable(&"it has a null character").into());
    }
    let expanded = with_home_expanded(path_written).map_err(|error| unusable(&error))?;
    let path = with_links_followed(&working_folder.join(expanded)).map_err(|error| unusable(&error))?;
    Ok(path)
}

/// Tell whether the path is of a secret, by its own name or by where its links lead; one that cannot be used counts.
pub fn leads_to_a_secret(path: &Path) -> bool {
    match with_links_followed(path) {
        Ok(followed) => is_secret(path) || is_secret(&followed),
        Err(_) => true,
    }
}

/// Tell whether the path is in a folder of keys, such as .ssh, or is a file of secrets, such as .env.local.
pub fn is_secret(path: &Path) -> bool {
    // In lower case, because the disk of a Mac opens .ENV as .env.
    let path_in_lower_case = PathBuf::from(path.to_string_lossy().to_lowercase());
    for part in &path_in_lower_case {
        if [".ssh", ".gnupg", ".aws", ".agent-cli"].iter().any(|folder| part == *folder) {
            return true;
        }
    }
    let Some(name) = path_in_lower_case.file_name() else {
        return false;
    };
    let name = name.to_string_lossy();
    name == ".env" || name == ".netrc" || name.starts_with(".env.")
}

/// Return the lines of the text, each with its line break; a lone \r is one too, as progress bars write it.
pub fn lines_with_breaks(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some(position) = rest.find(['\n', '\r']) {
        let break_length = if rest[position..].starts_with("\r\n") { 2 } else { 1 };
        let (line, after_the_line) = rest.split_at(position + break_length);
        lines.push(line);
        rest = after_the_line;
    }
    if !rest.is_empty() {
        lines.push(rest);
    }
    lines
}

/// Return the lines of the text without their line breaks.
pub fn lines_of(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    for line in lines_with_breaks(text) {
        lines.push(line.trim_end_matches(['\n', '\r']));
    }
    lines
}

/// Return how many lines the text has, in words.
pub fn count_of_lines(text: &str) -> String {
    match lines_with_breaks(text).len() {
        1 => "1 line".to_string(),
        count => format!("{count} lines"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::files::ReadFile;

    /// A relative path starts at the working folder, an absolute one stays, and ~ is the home folder.
    #[test]
    fn paths_of_a_call_start_at_the_working_folder() {
        let folder = tempfile::tempdir().unwrap();
        let working_folder = with_links_followed(folder.path()).unwrap();
        let home = with_links_followed(&with_home_expanded("~").unwrap()).unwrap();
        assert_eq!(path_in(&working_folder, "a/../b.txt").unwrap(), working_folder.join("b.txt"));
        assert_eq!(path_in(&working_folder, "/no/such.txt").unwrap(), PathBuf::from("/no/such.txt"));
        assert_eq!(path_in(&working_folder, "~/no-such.txt").unwrap(), home.join("no-such.txt"));
    }

    /// The model is told that a path is wrong, instead of the turn breaking.
    #[test]
    fn path_that_cannot_be_used_is_an_error() {
        for path_written in ["~someone/notes.txt", "notes\0.txt"] {
            let error = path_in(Path::new("/"), path_written).unwrap_err().to_string();
            assert!(error.contains("is not a path that can be used"), "{error}");
        }
    }

    /// Keys, passwords and the history are secrets by the names on the path, in any case of letters.
    #[test]
    fn secrets_are_told_by_the_names_on_the_path() {
        for path in ["/h/.ssh/id", "/h/.aws/x", "/h/.gnupg/a/b", "/h/.agent-cli/history.db", "/h/.netrc", "/p/.ENV"] {
            assert!(is_secret(Path::new(path)), "{path}");
        }
        assert!(is_secret(Path::new("/p/.env.local")));
        for path in ["/p/.env/lib.py", "/p/env", "/p/.environment", "/p/my.env", "/", "/p/ssh/key"] {
            assert!(!is_secret(Path::new(path)), "{path}");
        }
    }

    /// Lines end at \n, at \r\n or at a lone \r, and are counted in words.
    #[test]
    fn lines_are_split_and_counted() {
        assert_eq!(lines_with_breaks("a\nb\r\nc\rd"), ["a\n", "b\r\n", "c\r", "d"]);
        assert_eq!(lines_of("a\n\nb\n"), ["a", "", "b"]);
        assert_eq!((count_of_lines(""), count_of_lines("one")), ("0 lines".into(), "1 line".into()));
        assert_eq!(count_of_lines("one\ntwo\n"), "2 lines");
    }

    /// A tool goes to the model as a function with its name, its description and the schema of its arguments.
    #[test]
    fn tool_is_offered_in_the_chat_completions_format() {
        let tool = ReadFile::new(Path::new("/"));
        let schema = schema_of(&tool);
        assert_eq!(schema["type"], "function");
        assert_eq!(schema["function"]["name"], "read_file");
        assert_eq!(schema["function"]["description"], tool.description());
        assert_eq!(schema["function"]["parameters"], tool.parameters());
    }
}
