//! The tools a session offers the model, and how a call the model wrote is read, checked and run.

use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};

use crate::AppResult;
use crate::paths::with_links_followed;
use crate::stop::StopFlag;
use crate::tools::command::RunCommand;
use crate::tools::schedule_task::ScheduleTask;
use crate::tools::files::{EditFile, ReadFile, WriteFile};
use crate::tools::tool::{Ending, Tool, ToolResult, schema_of};

/// A call the model wrote, as the toolbox read it: what the user sees of it, and what runs it.
#[derive(Clone, Debug)]
pub struct ToolUse {
    pub name: String,
    pub summary: String,
    pub preview: Vec<String>,
    pub asks_permission: bool,
    arguments: Value,
    /// Why the call cannot run, when it cannot.
    pub problem: Option<String>,
}

/// The tools of a session: reading, writing and editing files, and running commands, from one working folder.
pub struct Toolbox {
    tools: Vec<Box<dyn Tool>>,
}

impl Toolbox {
    /// Make every tool act from the working folder, the one relative paths start at and commands run in.
    pub fn new(working_folder: &Path) -> AppResult<Toolbox> {
        // With its links followed, because every path a call names is compared to it that way.
        let working_folder = with_links_followed(working_folder)?;
        let time_limit_of_a_command = Duration::from_secs(120);
        Ok(Toolbox {
            tools: vec![
                Box::new(ReadFile::new(&working_folder)),
                Box::new(WriteFile::new(&working_folder)),
                Box::new(ScheduleTask),
                Box::new(EditFile::new(&working_folder)),
                Box::new(RunCommand::new(&working_folder, time_limit_of_a_command)),
            ],
        })
    }

    /// Return the tools without the one that schedules tasks, so that no task schedules another.
    pub fn without_scheduling(mut self) -> Toolbox {
        self.tools.retain(|tool| tool.name() != "schedule_task");
        self
    }

    /// Return every tool as it is offered to the model.
    pub fn schemas(&self) -> Vec<Value> {
        let mut schemas = Vec::new();
        for tool in &self.tools {
            schemas.push(schema_of(tool.as_ref()));
        }
        schemas
    }

    /// Return the call as the toolbox reads it; one that cannot run says why, and shows what the model wrote.
    pub fn read(&self, name: &str, arguments_written: &str) -> ToolUse {
        match self.use_of(name, arguments_written) {
            Ok(tool_use) => tool_use,
            Err(problem) => ToolUse {
                name: name.to_string(),
                summary: arguments_written.to_string(),
                preview: Vec::new(),
                asks_permission: false,
                arguments: json!({}),
                problem: Some(problem.to_string()),
            },
        }
    }

    /// Run the call and return its result; a call that cannot run, or a tool that fails, gives the reason.
    pub fn run(&self, tool_use: &ToolUse, stop_requested: &StopFlag) -> ToolResult {
        if let Some(problem) = &tool_use.problem {
            return failure(problem);
        }
        let result = self.tool_named(&tool_use.name).and_then(|tool| tool.run(&tool_use.arguments, stop_requested));
        match result {
            Ok(result) => result,
            Err(error) => failure(&error.to_string()),
        }
    }

    /// Return the call ready to be shown and run, or why it cannot run.
    fn use_of(&self, name: &str, arguments_written: &str) -> AppResult<ToolUse> {
        let tool = self.tool_named(name)?;
        let arguments = arguments_in(arguments_written)?;
        check_arguments(&arguments, &tool.parameters())?;
        Ok(ToolUse {
            name: name.to_string(),
            summary: tool.summary(&arguments),
            preview: tool.preview(&arguments),
            asks_permission: tool.asks_permission(&arguments)?,
            arguments,
            problem: None,
        })
    }

    /// Return the tool of that name; when there is none, the error tells the model the names there are.
    fn tool_named(&self, name: &str) -> AppResult<&dyn Tool> {
        let mut names = Vec::new();
        for tool in &self.tools {
            if tool.name() == name {
                return Ok(tool.as_ref());
            }
            names.push(tool.name());
        }
        Err(format!("there is no tool {name}: the tools are {}", names.join(", ")).into())
    }
}

/// Return the arguments the model wrote as a JSON object, where no text means none.
fn arguments_in(arguments_written: &str) -> AppResult<Value> {
    if arguments_written.trim().is_empty() {
        return Ok(json!({}));
    }
    let arguments: Value = serde_json::from_str(arguments_written)
        .map_err(|error| format!("the arguments are not valid JSON: {error}"))?;
    if !arguments.is_object() {
        return Err("the arguments must be a JSON object".into());
    }
    Ok(arguments)
}

/// Return an error when an argument the tool needs is missing, or one has the wrong type.
fn check_arguments(arguments: &Value, parameters: &Value) -> AppResult<()> {
    for name in parameters["required"].as_array().into_iter().flatten() {
        let name = name.as_str().unwrap_or_default();
        if arguments.get(name).is_none() {
            return Err(format!("the argument {name} is missing").into());
        }
    }
    for (name, value) in arguments.as_object().into_iter().flatten() {
        let Some(json_type) = parameters["properties"][name]["type"].as_str() else {
            continue;
        };
        if !is_of_type(value, json_type) {
            return Err(format!("the argument {name} must be of the type {json_type}").into());
        }
    }
    Ok(())
}

/// Tell whether a value has the JSON type a tool's parameter names: string or integer.
fn is_of_type(value: &Value, json_type: &str) -> bool {
    match json_type {
        "integer" => value.is_i64() || value.is_u64(),
        _ => value.is_string(),
    }
}

/// Return the result of a call that failed, with the reason for the model and for the screen.
fn failure(reason: &str) -> ToolResult {
    ToolResult { text: format!("error: {reason}"), summary: reason.to_string(), ending: Ending::Failed }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    /// The model is offered reading, writing and editing files, scheduling a task, and running a command.
    #[test]
    fn toolbox_offers_the_file_tools_and_the_command() {
        let toolbox = Toolbox::new(Path::new("/")).unwrap();
        let mut names = Vec::new();
        for schema in toolbox.schemas() {
            names.push(schema["function"]["name"].as_str().unwrap().to_string());
        }
        assert_eq!(names, ["read_file", "write_file", "schedule_task", "edit_file", "run_command"]);
    }

    /// A task is offered every tool but the one that schedules, and a call to that one does not run.
    #[test]
    fn task_cannot_schedule_another() {
        let toolbox = Toolbox::new(Path::new("/")).unwrap().without_scheduling();
        assert_eq!(toolbox.schemas().len(), 4);
        assert!(toolbox.read("schedule_task", "{}").problem.unwrap().contains("there is no tool schedule_task"));
    }

    /// A call read well has the summary, the preview and the question of its tool, and runs to its result.
    #[test]
    fn call_that_can_run_shows_what_it_does_and_runs() {
        let folder = tempfile::tempdir().unwrap();
        fs::write(folder.path().join("notes.txt"), "a\n").unwrap();
        let toolbox = Toolbox::new(folder.path()).unwrap();
        let edit = toolbox.read("edit_file", r#"{"path": "notes.txt", "old_text": "a", "new_text": "b"}"#);
        assert_eq!((edit.summary.as_str(), edit.preview.join("|").as_str()), ("notes.txt", "- a|+ b"));
        assert!(edit.asks_permission && edit.problem.is_none());
        assert_eq!(toolbox.run(&edit, &StopFlag::default()).ending, Ending::Done);
        let read = toolbox.read("read_file", r#"{"path": "notes.txt"}"#);
        assert_eq!(toolbox.run(&read, &StopFlag::default()).text, "b\n");
    }

    /// A call with no such tool or with wrong arguments asks nothing, and runs to an error the model reads.
    #[test]
    fn call_that_cannot_run_says_why_and_shows_what_the_model_wrote() {
        let toolbox = Toolbox::new(Path::new("/")).unwrap();
        for (name, arguments, problem) in [
            (
                "delete_all",
                "{}",
                "there is no tool delete_all: the tools are read_file, write_file, schedule_task, edit_file, run_command",
            ),
            ("read_file", r#"{"path": "notes.txt""#, "the arguments are not valid JSON"),
            ("read_file", r#"["notes.txt"]"#, "the arguments must be a JSON object"),
            ("read_file", "", "the argument path is missing"),
            ("read_file", r#"{"path": 7}"#, "the argument path must be of the type string"),
            ("read_file", r#"{"path": "a", "start_line": "2"}"#, "start_line must be of the type integer"),
            ("read_file", r#"{"path": "a", "start_line": true}"#, "start_line must be of the type integer"),
            ("read_file", r#"{"path": "~someone/a"}"#, "is not a path that can be used"),
        ] {
            let tool_use = toolbox.read(name, arguments);
            let said = tool_use.problem.clone().unwrap();
            assert!(said.contains(problem), "{said}");
            assert_eq!((tool_use.summary.as_str(), tool_use.asks_permission), (arguments, false));
            let result = toolbox.run(&tool_use, &StopFlag::default());
            assert_eq!((result.text, result.ending), (format!("error: {said}"), Ending::Failed));
        }
    }

    /// An error of the tool or of the system, such as a file the user cannot write, is a result and not a crash.
    #[test]
    fn tool_that_fails_gives_the_model_the_reason() {
        let folder = tempfile::tempdir().unwrap();
        let locked = folder.path().join("locked.txt");
        fs::write(&locked, "a").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o400)).unwrap();
        let toolbox = Toolbox::new(folder.path()).unwrap();
        let write = toolbox.read("write_file", r#"{"path": "locked.txt", "content": "b"}"#);
        let result = toolbox.run(&write, &StopFlag::default());
        assert!(result.text.starts_with("error: ") && result.text.contains("Permission denied"), "{}", result.text);
        assert_eq!((result.text, result.ending), (format!("error: {}", result.summary), Ending::Failed));
    }
}
