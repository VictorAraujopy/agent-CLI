//! Configuration: reads the AGENT_CLI_ variables. It is the only module that reads them.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::AppResult;
use crate::paths::with_home_expanded;

/// The variables read, each value by its name.
pub type Variables = HashMap<String, String>;

/// What the user configured.
pub struct Settings {
    pub model_path: PathBuf,
    pub embedding_model_path: Option<PathBuf>,
    pub system_prompt_path: Option<PathBuf>,
}

/// Return the folder of the project, where the .env is and where a relative path of the settings starts.
pub fn project_folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Return a value without the quotes around it or, when it has none, without the comment after it.
fn value_written(value: &str) -> &str {
    for quote in ['"', '\''] {
        if let Some(after_the_quote) = value.strip_prefix(quote)
            && let Some((quoted, _)) = after_the_quote.split_once(quote)
        {
            return quoted;
        }
    }
    match value.split_once(" #") {
        Some((before_the_comment, _)) => before_the_comment.trim_end(),
        None => value,
    }
}

/// Return the variables a .env file sets, one on each line; a comment or a line with no = sets none.
pub fn variables_in(text: &str) -> Variables {
    let mut variables = Variables::new();
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim_start_matches("export ").trim();
        variables.insert(name.to_string(), value_written(value.trim()).to_string());
    }
    variables
}

/// Return the variables of the .env file, replaced by the environment where both set one; the file may be missing.
pub fn read_variables(env_file: &Path, environment: Variables) -> AppResult<Variables> {
    let text = match fs::read_to_string(env_file) {
        Ok(text) => text,
        Err(error) if error.kind() == ErrorKind::NotFound => String::new(),
        Err(error) => return Err(format!("{} cannot be read: {error}", env_file.display()).into()),
    };
    let mut variables = variables_in(&text);
    variables.extend(environment);
    Ok(variables)
}

/// Return the variables of the environment that are text, which leaves out none of the ones read here.
fn environment() -> Variables {
    let mut variables = Variables::new();
    for (name, value) in env::vars_os() {
        if let (Ok(name), Ok(value)) = (name.into_string(), value.into_string()) {
            variables.insert(name, value);
        }
    }
    variables
}

/// Return a variable as a path, or None when it is blank or missing.
fn path_or_none(variables: &Variables, name: &str) -> AppResult<Option<PathBuf>> {
    let path_written = match variables.get(name) {
        Some(value) if !value.trim().is_empty() => value.trim(),
        _ => return Ok(None),
    };
    let path = with_home_expanded(path_written).map_err(|error| format!("{name}: {error}"))?;
    Ok(Some(project_folder().join(path)))
}

/// Build the settings from the variables, giving each value its type. Without a model there is no session.
pub fn build_settings(variables: &Variables) -> AppResult<Settings> {
    let Some(model_path) = path_or_none(variables, "AGENT_CLI_MODEL_PATH")? else {
        return Err("no model configured. Set AGENT_CLI_MODEL_PATH in the .env file.".into());
    };
    Ok(Settings {
        model_path,
        embedding_model_path: path_or_none(variables, "AGENT_CLI_EMBEDDING_MODEL_PATH")?,
        system_prompt_path: path_or_none(variables, "AGENT_CLI_SYSTEM_PROMPT_PATH")?,
    })
}

/// Read the .env file of the project folder and the environment, and return the settings.
pub fn load_settings() -> AppResult<Settings> {
    let env_file = project_folder().join(".env");
    build_settings(&read_variables(&env_file, environment())?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Return the settings that those variables give, or why they give none.
    fn settings_of(variables: &[(&str, &str)]) -> Result<Settings, String> {
        let mut all = Variables::new();
        for (name, value) in variables {
            all.insert(name.to_string(), value.to_string());
        }
        build_settings(&all).map_err(|error| error.to_string())
    }

    /// The model is the only variable a session needs, and a blank one counts as missing.
    #[test]
    fn only_the_model_is_needed() {
        for variables in [vec![], vec![("AGENT_CLI_MODEL_PATH", "   ")]] {
            let problem = settings_of(&variables).err().unwrap();
            assert_eq!(problem, "no model configured. Set AGENT_CLI_MODEL_PATH in the .env file.");
        }
        let blank = [("AGENT_CLI_EMBEDDING_MODEL_PATH", " "), ("AGENT_CLI_SYSTEM_PROMPT_PATH", "")];
        for others in [&[][..], &blank[..]] {
            let settings = settings_of(&[&[("AGENT_CLI_MODEL_PATH", "model.gguf")], others].concat()).unwrap();
            assert_eq!((settings.embedding_model_path, settings.system_prompt_path), (None, None));
        }
    }

    /// A path loses the spaces around it, ~ is the home folder, and a relative one starts at the project folder.
    #[test]
    fn paths_start_at_the_home_or_at_the_project_folder() {
        let settings = settings_of(&[
            ("AGENT_CLI_MODEL_PATH", " ~/models/small.gguf "),
            ("AGENT_CLI_SYSTEM_PROMPT_PATH", "storage/prompt.md"),
        ])
        .unwrap();
        assert_eq!(settings.model_path, env::home_dir().unwrap().join("models/small.gguf"));
        assert_eq!(settings.system_prompt_path, Some(project_folder().join("storage/prompt.md")));
    }

    /// A line of the file sets a variable, with or without quotes, spaces, export and a comment.
    #[test]
    fn env_file_is_read_line_by_line() {
        let variables = variables_in(
            "# a comment\nexport A=1\nB = \"x # y\" # note\nC='z'\nD=one, two\nE=\nF=a#b # note\r\nnot a variable\n",
        );
        let expected = [("A", "1"), ("B", "x # y"), ("C", "z"), ("D", "one, two"), ("E", ""), ("F", "a#b")];
        for (name, value) in expected {
            assert_eq!(variables[name], value, "{name}");
        }
        assert_eq!(variables.len(), expected.len());
    }

    /// When both set a variable the environment wins, even empty, and the rest of the file is kept.
    #[test]
    fn environment_replaces_the_env_file_which_may_be_missing() {
        let folder = tempfile::tempdir().unwrap();
        let env_file = folder.path().join(".env");
        let environment = Variables::from([("AGENT_CLI_EMBEDDING_MODEL_PATH".to_string(), String::new())]);
        assert_eq!(read_variables(&env_file, environment.clone()).unwrap(), environment);
        fs::write(&env_file, "AGENT_CLI_EMBEDDING_MODEL_PATH=a.gguf\nAGENT_CLI_MODEL_PATH=b.gguf\n").unwrap();
        let variables = read_variables(&env_file, environment).unwrap();
        assert_eq!(variables["AGENT_CLI_EMBEDDING_MODEL_PATH"], "");
        assert_eq!(variables["AGENT_CLI_MODEL_PATH"], "b.gguf");
    }

    /// The .env is the one of the project folder, whatever folder the program is called from.
    #[test]
    fn project_folder_holds_the_env_example() {
        assert!(project_folder().join(".env.example").is_file());
        assert!(project_folder().join("Cargo.toml").is_file());
    }

    /// The error of a wrong path names the variable to correct.
    #[test]
    fn error_of_a_wrong_path_names_its_variable() {
        let problem = settings_of(&[("AGENT_CLI_MODEL_PATH", "~someone/model.gguf")]).err().unwrap();
        assert_eq!(problem, "AGENT_CLI_MODEL_PATH: only ~ alone or ~/ stand for a home folder");
    }

    /// The example file and the code name the same variables: none unread, none missing.
    #[test]
    fn every_variable_of_the_env_example_reaches_the_settings() {
        let example = fs::read_to_string(project_folder().join(".env.example")).unwrap();
        let mut variables = variables_in(&example);
        for (name, value) in &mut variables {
            *value = name.to_lowercase();
        }
        let settings = build_settings(&variables).unwrap();
        assert_eq!(variables.len(), 3);
        assert_eq!(settings.model_path, project_folder().join("agent_cli_model_path"));
        assert_eq!(settings.embedding_model_path, Some(project_folder().join("agent_cli_embedding_model_path")));
        assert_eq!(settings.system_prompt_path, Some(project_folder().join("agent_cli_system_prompt_path")));
    }
}
