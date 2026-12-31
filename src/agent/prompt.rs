//! The system prompt: the text of the file the user configured, or the project's default one.

use std::fs;
use std::path::Path;

use crate::AppResult;

/// Return the text of the system prompt: of the file configured, which cannot be empty, or the default without one.
pub fn read_system_prompt(configured_file: Option<&Path>) -> AppResult<String> {
    let Some(file) = configured_file else {
        return Ok(include_str!("default_system_prompt.md").trim().to_string());
    };
    let text = fs::read_to_string(file)
        .map_err(|error| format!("the system prompt file {} cannot be read: {error}", file.display()))?;
    if text.trim().is_empty() {
        return Err(format!("the system prompt file is empty: {}", file.display()).into());
    }
    Ok(text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prompt is the text of the file configured, or the default; an empty file is an error that names it.
    #[test]
    fn prompt_is_the_one_configured_or_the_default() {
        assert!(read_system_prompt(None).unwrap().starts_with("You are an assistant running inside agent-CLI"));
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("prompt.md");
        fs::write(&file, "\nBe brief.\n\n").unwrap();
        assert_eq!(read_system_prompt(Some(&file)).unwrap(), "Be brief.");
        fs::write(&file, " \n").unwrap();
        let error = read_system_prompt(Some(&file)).unwrap_err().to_string();
        assert_eq!(error, format!("the system prompt file is empty: {}", file.display()));
        assert!(read_system_prompt(Some(folder.path())).unwrap_err().to_string().contains("cannot be read"));
    }
}
