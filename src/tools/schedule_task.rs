use serde_json::{Value, json};

use crate::AppResult;
use crate::stop::StopFlag;
use crate::tools::tool::{Tool, ToolResult, text_argument};

pub struct ScheduleTask;//create the tipo (class)
impl Tool for ScheduleTask { //give the tipo it functions
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "schedule_task"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        "Schedule a task to run at a given hour and with a frequency, do what it says to do.\n\
         hour is the time it runs, written as HH:MM in 24 hours.\n\
         frequency is how often it runs: once with a date, daily, or weekly with a weekday.\n\
         schedule is what it does when it runs."
            .to_string()
    }


    /// The schema decides which argument is required and which type each has; `run` trusts it.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "hour": {
                    "type": "string",
                    "description": "The time it runs, written as HH:MM in 24 hours. When the frequency is once, an empty string means now; otherwise the hour is required.",
                },
                "frequency": {
                    "type": "string",
                    "description": "How often it runs, written in exactly one of these formats: once YYYY-MM-DD, daily, \
                                    or weekly WEEKDAY, with the weekday in English. \
                                    Examples: once 2027-01-08, daily, weekly friday.",
                },
                "schedule": {
                    "type": "string",
                    "description": "What it does when it runs, written as a complete instruction, because it may be read \
                                    without this conversation. Example: Read notes.txt and write a summary of it in summary.txt.",
                },
                "name": {
                    "type": "string",
                    "description": "Optional. A short label for the task, in lower case with hyphens. \
                                    Example: weekly-report.",
                },
            },
            "required": ["hour", "frequency", "schedule"],
        })
    }

    /// Return what the call acts on, for the screen: the frequency, the hour and a short version of the schedule.
    fn summary(&self, arguments: &Value) -> String {
        format!("{} {} {}", text_argument(arguments, "frequency"), text_argument(arguments, "hour"), text_argument(arguments, "schedule"))
    }

    /// Return the lines the call would change, each marked + or -; none for a call that changes nothing.
    fn preview(&self, arguments: &Value) -> Vec<String> {
        vec![format!("+ {}", text_argument(arguments, "schedule"))]
    }

    /// A scheduled task runs on its own, so it never asks.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        Ok(false)
    }

    /// Do what the call asks and return its result, or why it could not.
    #[allow(dead_code)]
    fn run(&self, arguments: &Value, _stop_requested: &StopFlag) -> AppResult<ToolResult> {
        todo!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tool goes to the model as a function named schedule_task, with its description and schema.
    #[test]
    fn schedule_task_is_offered_as_a_function() {
        let tool = ScheduleTask;
        let schema = crate::tools::tool::schema_of(&tool);
        assert_eq!(schema["type"], "function");
        assert_eq!(schema["function"]["name"], "schedule_task");
        assert_eq!(schema["function"]["parameters"]["required"], json!(["hour", "frequency", "schedule"]));
    }

    /// The summary shows the frequency, the hour and the schedule, and a scheduled task asks nothing.
    #[test]
    fn schedule_task_summary_and_permission() {
        let tool = ScheduleTask;
        let arguments = json!({"hour": "14:30", "frequency": "daily", "schedule": "write the report"});
        assert_eq!(tool.summary(&arguments), "daily 14:30 write the report");
        assert!(!tool.asks_permission(&arguments).unwrap());
    }
}
