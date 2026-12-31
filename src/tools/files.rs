//! The tools that read and change files: read_file, write_file and edit_file.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::AppResult;
use crate::stop::StopFlag;
use crate::tools::tool::{
    Ending, Tool, ToolResult, count_of_lines, is_secret, lines_of, lines_with_breaks, path_in, text_argument,
};

/// Reads a text file, in parts when it is long; it asks first only for a secret, such as a .env file.
pub struct ReadFile {
    working_folder: PathBuf,
}

/// Creates a file, or replaces the whole content of one, after the user allows it.
pub struct WriteFile {
    working_folder: PathBuf,
}

/// Replaces one piece of a file's text with another, after the user allows it.
pub struct EditFile {
    working_folder: PathBuf,
}

impl ReadFile {
    /// Keep the folder that relative paths start at.
    pub fn new(working_folder: &Path) -> ReadFile {
        ReadFile { working_folder: working_folder.to_path_buf() }
    }
}

impl WriteFile {
    /// Keep the folder that relative paths start at.
    pub fn new(working_folder: &Path) -> WriteFile {
        WriteFile { working_folder: working_folder.to_path_buf() }
    }
}

impl EditFile {
    /// Keep the folder that relative paths start at.
    pub fn new(working_folder: &Path) -> EditFile {
        EditFile { working_folder: working_folder.to_path_buf() }
    }
}

impl Tool for ReadFile {
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "read_file"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        "Read a text file. A long file comes in parts, and the end of each part says how to read the next one."
            .to_string()
    }

    /// Return the schema of the arguments: the path and, for a long file, the line to start at.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": path_parameter(),
                "start_line": {
                    "type": "integer",
                    "description": "The line to start at, counting from 1. Defaults to 1.",
                },
            },
            "required": ["path"],
        })
    }

    /// Return the path of the file.
    fn summary(&self, arguments: &Value) -> String {
        text_argument(arguments, "path").to_string()
    }

    /// Ask only for a secret, such as a key in .ssh or a .env file, even when a link is what reaches it.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        let path_written = text_argument(arguments, "path");
        let path = path_in(&self.working_folder, path_written)?;
        Ok(is_secret(Path::new(path_written)) || is_secret(&path))
    }

    /// Return the part of the file that starts at the line asked, and how to read on when there is more.
    fn run(&self, arguments: &Value, _stop_requested: &StopFlag) -> AppResult<ToolResult> {
        let path = path_in(&self.working_folder, text_argument(arguments, "path"))?;
        let text = text_of(&path)?.replace("\r\n", "\n");
        let lines = lines_with_breaks(&text);
        if lines.is_empty() {
            return Ok(done("(the file is empty)".to_string(), "empty file".to_string()));
        }
        let start_line = arguments["start_line"].as_i64().unwrap_or(1);
        let Some(first_index) = index_of_line(start_line, lines.len()) else {
            let last_line = lines.len();
            let path = path.display();
            return Err(format!("start_line must be between 1 and {last_line}, the lines of {path}").into());
        };
        Ok(part_of_the_file(&text, &lines, first_index))
    }
}

impl Tool for WriteFile {
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "write_file"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        "Create a file with the content given, or replace the whole content of an existing file. \
         Folders missing on the way are created."
            .to_string()
    }

    /// Return the schema of the arguments: the path and the whole content.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": path_parameter(),
                "content": {"type": "string", "description": "The whole text of the file."},
            },
            "required": ["path", "content"],
        })
    }

    /// Return the path of the file.
    fn summary(&self, arguments: &Value) -> String {
        text_argument(arguments, "path").to_string()
    }

    /// Return the first lines of the content the file will have.
    fn preview(&self, arguments: &Value) -> Vec<String> {
        marked_lines("+", text_argument(arguments, "content"))
    }

    /// Always ask: the file may be new, or the old content lost.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        path_in(&self.working_folder, text_argument(arguments, "path"))?;
        Ok(true)
    }

    /// Write the content to the file, creating the folders it needs, and say whether it was new.
    fn run(&self, arguments: &Value, _stop_requested: &StopFlag) -> AppResult<ToolResult> {
        let path = path_in(&self.working_folder, text_argument(arguments, "path"))?;
        let content = text_argument(arguments, "content");
        if path.is_dir() {
            return Err(format!("{} is a folder", path.display()).into());
        }
        let what_happened = if path.exists() { "replaced" } else { "created" };
        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder).map_err(|error| about(folder, error))?;
        }
        fs::write(&path, content).map_err(|error| about(&path, error))?;

        let lines_written = count_of_lines(content);
        let text = format!("{} was {what_happened}, with {lines_written}.", path.display());
        Ok(done(text, format!("{what_happened}, {lines_written}")))
    }
}

impl Tool for EditFile {
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "edit_file"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        "Replace a piece of text in a file. old_text must match the file exactly, spaces and line breaks \
         included, and appear in it only once: when it appears more often, add the lines around it."
            .to_string()
    }

    /// Return the schema of the arguments: the path, the text that leaves and the one that comes.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": path_parameter(),
                "old_text": {
                    "type": "string",
                    "description": "The text to replace, exactly as it is in the file.",
                },
                "new_text": {"type": "string", "description": "The text to put in its place."},
            },
            "required": ["path", "old_text", "new_text"],
        })
    }

    /// Return the path of the file.
    fn summary(&self, arguments: &Value) -> String {
        text_argument(arguments, "path").to_string()
    }

    /// Return the lines that leave the file, marked -, and the lines that come in, marked +.
    fn preview(&self, arguments: &Value) -> Vec<String> {
        let mut lines = marked_lines("-", text_argument(arguments, "old_text"));
        lines.extend(marked_lines("+", text_argument(arguments, "new_text")));
        lines
    }

    /// Always ask: the file changes.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        path_in(&self.working_folder, text_argument(arguments, "path"))?;
        Ok(true)
    }

    /// Replace the one place where the old text is; an error when it is in no place or in more than one.
    fn run(&self, arguments: &Value, _stop_requested: &StopFlag) -> AppResult<ToolResult> {
        let path = path_in(&self.working_folder, text_argument(arguments, "path"))?;
        let text = text_of(&path)?;
        // The model writes \n: in a file from Windows its text is matched, and stays, with \r\n.
        let line_break = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let old_text = with_line_breaks(text_argument(arguments, "old_text"), line_break);
        let new_text = with_line_breaks(text_argument(arguments, "new_text"), line_break);
        check_found_once(&old_text, &text, &path)?;
        fs::write(&path, text.replace(&old_text, &new_text)).map_err(|error| about(&path, error))?;

        let change = format!("{} replaced by {}", count_of_lines(&old_text), count_of_lines(&new_text));
        Ok(done(format!("{} was changed: {change}.", path.display()), change))
    }
}

/// Return the schema of the argument that every tool of files has.
fn path_parameter() -> Value {
    json!({"type": "string", "description": "The file, relative to the working folder or absolute."})
}

/// Return the result of a call that ran.
fn done(text: String, summary: String) -> ToolResult {
    ToolResult { text, summary, ending: Ending::Done }
}

/// Return the error of the system with the path it is about, which the system leaves out.
fn about(path: &Path, error: io::Error) -> String {
    format!("{}: {error}", path.display())
}

/// Return the text of a file; an error when there is no file there or it is not text.
fn text_of(path: &Path) -> AppResult<String> {
    if !path.is_file() {
        return Err(format!("there is no file at {}", path.display()).into());
    }
    let content = fs::read(path).map_err(|error| about(path, error))?;
    match String::from_utf8(content) {
        Ok(text) => Ok(text),
        Err(_) => Err(format!("{} is not a text file in UTF-8", path.display()).into()),
    }
}

/// Return the index of a line counted from 1, or None when the file has no such line.
fn index_of_line(line: i64, how_many_lines: usize) -> Option<usize> {
    let index = usize::try_from(line).ok()?.checked_sub(1)?;
    (index < how_many_lines).then_some(index)
}

/// Return the lines from the first one asked, at most 500 of them and 40,000 characters in all.
fn lines_that_fit(lines: &[&str], first_index: usize) -> Vec<String> {
    let most_characters = 40_000;
    let mut part = Vec::new();
    let mut characters = 0;
    for line in lines.iter().skip(first_index).take(500) {
        characters += line.chars().count();
        if characters > most_characters {
            if part.is_empty() {
                // A single line longer than the limit, as in a minified file, comes cut, and says so.
                let start_of_line: String = line.chars().take(most_characters).collect();
                part.push(format!("{start_of_line}\n[this line goes on: cut at {most_characters} characters]\n"));
            }
            break;
        }
        part.push(line.to_string());
    }
    part
}

/// Return the result of reading from that line: the whole file, or a part that says where the next one starts.
fn part_of_the_file(text: &str, lines: &[&str], first_index: usize) -> ToolResult {
    let part = lines_that_fit(lines, first_index);
    let text_of_the_part = part.concat();
    if text_of_the_part == text {
        return done(text_of_the_part, count_of_lines(text));
    }
    let start_line = first_index + 1;
    let end_line = first_index + part.len();
    let last_line = lines.len();
    let place = format!("lines {start_line}-{end_line} of {last_line}");
    let how_to_read_on = if end_line == last_line {
        format!("[{place}: the end of the file.]")
    } else {
        format!("[{place}. To read on, call read_file with start_line={}.]", end_line + 1)
    };
    done(format!("{text_of_the_part}\n{how_to_read_on}"), place)
}

/// Return the first eight lines of the text, each after the mark, and how many more there are.
fn marked_lines(mark: &str, text: &str) -> Vec<String> {
    let most_lines = 8;
    let lines = lines_of(text);
    let mut marked = Vec::new();
    for line in lines.iter().take(most_lines) {
        marked.push(format!("{mark} {line}"));
    }
    if lines.len() > most_lines {
        marked.push(format!("  … {} more lines", lines.len() - most_lines));
    }
    marked
}

/// Return the text with every line break written the way given.
fn with_line_breaks(text: &str, line_break: &str) -> String {
    text.replace("\r\n", "\n").replace('\n', line_break)
}

/// Return an error unless the old text is in the file exactly once.
fn check_found_once(old_text: &str, text: &str, path: &Path) -> AppResult<()> {
    let path = path.display();
    let times_found = if old_text.is_empty() { 0 } else { text.matches(old_text).count() };
    match times_found {
        1 => Ok(()),
        0 => Err(format!("old_text was not found in {path}: read the file and copy the text exactly").into()),
        _ => Err(format!("old_text appears {times_found} times in {path}: add the lines around it").into()),
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use tempfile::TempDir;

    use super::*;

    /// Return a folder with one file in it.
    fn folder_with(name: &str, content: &str) -> TempDir {
        let folder = tempfile::tempdir().unwrap();
        fs::write(folder.path().join(name), content).unwrap();
        folder
    }

    /// Run a tool with those arguments.
    fn run(tool: &dyn Tool, arguments: Value) -> AppResult<ToolResult> {
        tool.run(&arguments, &StopFlag::default())
    }

    /// Read the file of the folder from that line.
    fn read_from(folder: &TempDir, name: &str, start_line: i64) -> AppResult<ToolResult> {
        run(&ReadFile::new(folder.path()), json!({"path": name, "start_line": start_line}))
    }

    /// Return a text of that many lines, each saying its number.
    fn numbered_lines(count: usize) -> String {
        (1..=count).map(|number| format!("line {number}\n")).collect()
    }

    /// A file that fits in one part comes as it is, with the line breaks of Windows as plain ones.
    #[test]
    fn short_file_is_read_whole() {
        let folder = folder_with("notes.txt", "one\r\ntwo\n");
        let result = run(&ReadFile::new(folder.path()), json!({"path": "notes.txt"})).unwrap();
        assert_eq!((result.text.as_str(), result.summary.as_str()), ("one\ntwo\n", "2 lines"));
        let empty = folder_with("empty.txt", "");
        assert_eq!(read_from(&empty, "empty.txt", 1).unwrap().text, "(the file is empty)");
    }

    /// Each part says which lines it has, and how to read the next one.
    #[test]
    fn long_file_comes_in_parts_of_500_lines() {
        let folder = folder_with("long.txt", &numbered_lines(1200));
        let first = read_from(&folder, "long.txt", 1).unwrap();
        assert!(first.text.starts_with("line 1\n") && first.text.contains("line 500\n\n[lines 1-500 of 1200. "));
        assert!(first.text.ends_with("To read on, call read_file with start_line=501.]"));
        assert_eq!(first.summary, "lines 1-500 of 1200");
        let last = read_from(&folder, "long.txt", 1001).unwrap();
        assert!(last.text.starts_with("line 1001\n"));
        assert!(last.text.ends_with("line 1200\n\n[lines 1001-1200 of 1200: the end of the file.]"));
    }

    /// Long lines end a part before 500 of them, and a line longer than a part comes cut.
    #[test]
    fn part_stops_at_40000_characters() {
        let folder = folder_with("wide.txt", &format!("{}\n", "x".repeat(999)).repeat(100));
        assert_eq!(read_from(&folder, "wide.txt", 1).unwrap().summary, "lines 1-40 of 100");
        let folder = folder_with("minified.js", &"é".repeat(100_000));
        let result = read_from(&folder, "minified.js", 1).unwrap();
        assert_eq!(result.text.matches('é').count(), 40_000);
        assert!(result.text.contains("[this line goes on: cut at 40000 characters]"));
    }

    /// What cannot be read tells the model why: a line that is not there, a folder, nothing, or bytes that are no text.
    #[test]
    fn file_that_cannot_be_read_says_why() {
        let folder = folder_with("notes.txt", "one\ntwo\n");
        fs::create_dir(folder.path().join("folder")).unwrap();
        fs::write(folder.path().join("image.png"), b"\x89PNG\r\n\x1a\n\xff\xfe").unwrap();
        for (name, start_line, reason) in [
            ("notes.txt", 3, "start_line must be between 1 and 2"),
            ("notes.txt", 0, "start_line must be between 1 and 2"),
            ("notes.txt", -1, "start_line must be between 1 and 2"),
            ("missing.txt", 1, "there is no file at"),
            ("folder", 1, "there is no file at"),
            ("image.png", 1, "is not a text file in UTF-8"),
        ] {
            let error = read_from(&folder, name, start_line).unwrap_err().to_string();
            assert!(error.contains(reason), "{name}: {error}");
        }
    }

    /// Any file reads at once, in the folder or out of it; a secret asks, by its name or by where a link leads.
    #[test]
    fn reading_asks_only_for_a_secret() {
        let folder = folder_with("settings", "KEY=1");
        fs::create_dir(folder.path().join(".ssh")).unwrap();
        symlink(folder.path().join(".ssh"), folder.path().join("keys")).unwrap();
        fs::create_dir(folder.path().join("linked")).unwrap();
        symlink(folder.path().join("settings"), folder.path().join("linked/.env")).unwrap();
        let tool = ReadFile::new(folder.path());
        for path in ["notes.txt", "/etc/hosts", "../notes.txt", "settings"] {
            assert!(!tool.asks_permission(&json!({"path": path})).unwrap(), "{path}");
        }
        for path in ["~/.ssh/id", "keys/id", ".env", "config/.env.local", "~/.netrc", "~/.aws/c", "linked/.env"] {
            assert!(tool.asks_permission(&json!({"path": path})).unwrap(), "{path}");
        }
    }

    /// A new file is created with its folders, and an old one gets only the new content.
    #[test]
    fn write_creates_or_replaces_a_file() {
        let folder = folder_with("old.txt", "old\ncontent\n");
        let tool = WriteFile::new(folder.path());
        let created = run(&tool, json!({"path": "a/b/new.py", "content": "print(1)\n"})).unwrap();
        assert_eq!(created.summary, "created, 1 line");
        assert_eq!(fs::read_to_string(folder.path().join("a/b/new.py")).unwrap(), "print(1)\n");
        let replaced = run(&tool, json!({"path": "old.txt", "content": "new\n"})).unwrap();
        assert_eq!(replaced.summary, "replaced, 1 line");
        assert_eq!(fs::read_to_string(folder.path().join("old.txt")).unwrap(), "new\n");
        let error = run(&tool, json!({"path": "a", "content": "x"})).unwrap_err().to_string();
        assert!(error.ends_with("is a folder"), "{error}");
    }

    /// The preview shows what comes in and what leaves, eight lines of each at most.
    #[test]
    fn previews_mark_the_lines_and_count_the_rest() {
        let write = WriteFile::new(Path::new("/"));
        let preview = write.preview(&json!({"path": "new.txt", "content": numbered_lines(10)}));
        assert_eq!((preview.len(), preview[0].as_str(), preview[8].as_str()), (9, "+ line 1", "  … 2 more lines"));
        let edit = EditFile::new(Path::new("/"));
        let preview = edit.preview(&json!({"path": "a", "old_text": "a\nb", "new_text": "c"}));
        assert_eq!(preview, ["- a", "- b", "+ c"]);
    }

    /// The old text is replaced where it is, and the rest of the file stays, the line breaks of Windows included.
    #[test]
    fn edit_replaces_the_one_place_of_the_old_text() {
        for (before, after) in [
            ("Thsi is\na line.\nAnother.\n", "This is\none line.\nAnother.\n"),
            ("Thsi is\r\na line.\r\nAnother.\r\n", "This is\r\none line.\r\nAnother.\r\n"),
        ] {
            let folder = folder_with("notes.txt", before);
            let arguments = json!({"path": "notes.txt", "old_text": "Thsi is\na", "new_text": "This is\none"});
            let result = run(&EditFile::new(folder.path()), arguments).unwrap();
            assert_eq!(fs::read_to_string(folder.path().join("notes.txt")).unwrap(), after);
            assert_eq!(result.summary, "2 lines replaced by 2 lines");
        }
    }

    /// Old text that is nowhere, empty, or in more than one place changes nothing and says why.
    #[test]
    fn edit_refuses_old_text_that_is_not_in_one_place() {
        let folder = folder_with("notes.txt", "a line\nanother line\n");
        for (old_text, reason) in [("missing", "was not found"), ("", "was not found"), ("line", "appears 2 times")] {
            let arguments = json!({"path": "notes.txt", "old_text": old_text, "new_text": "x"});
            let error = run(&EditFile::new(folder.path()), arguments).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        }
        assert_eq!(fs::read_to_string(folder.path().join("notes.txt")).unwrap(), "a line\nanother line\n");
    }

    /// A change asks even inside the working folder.
    #[test]
    fn tools_that_change_a_file_always_ask() {
        assert!(WriteFile::new(Path::new("/")).asks_permission(&json!({"path": "a"})).unwrap());
        assert!(EditFile::new(Path::new("/")).asks_permission(&json!({"path": "a"})).unwrap());
    }
}
