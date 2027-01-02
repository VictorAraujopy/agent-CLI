use std::env;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use jiff::ZonedDateTime;
use jiff::civil::{Date, DateTime, Time};
use serde_json::{Value, json};

use crate::AppResult;
use crate::inference::loader::llama_server_in;
use crate::stop::StopFlag;
use crate::tools::tool::{Ending, Tool, ToolResult, text_argument};

pub struct ScheduleTask;//create the tipo (class)
impl Tool for ScheduleTask { //give the tipo it functions
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "schedule_task"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        // The model does not know the date, and "tomorrow" needs it. With the hour, every request would be read anew.
        let today = ZonedDateTime::now().strftime("%A, %Y-%m-%d");
        format!(
            "Schedule a task to run at a given hour and with a frequency, do what it says to do.\n\
         hour is the time it runs, written as HH:MM in 24 hours.\n\
         frequency is how often it runs: once with a date, daily, or weekly with a weekday.\n\
         schedule is what it does when it runs. It runs from the home folder, and no one is there to answer it.\n\
         Today is {today}."
        )
    }


    /// The schema decides which argument is required and which type each has; `run` trusts it.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "hour": {
                    "type": "string",
                    "description": "The time it runs, written as HH:MM in 24 hours.",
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
                                    without this conversation: in one line, with full paths. \
                                    Example: Read ~/notes.txt and write a summary of it in ~/summary.txt.",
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

    /// Always ask: the task runs later with every tool allowed, so this is when the user sees what it will do.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        line_of_this_program(arguments)?;
        Ok(true)
    }

    /// Add the task to the crontab of the user.
    fn run(&self, arguments: &Value, _stop_requested: &StopFlag) -> AppResult<ToolResult> {
        add_to_crontab(&line_of_this_program(arguments)?)?;
        let when = format!("{} {}", text_argument(arguments, "frequency"), text_argument(arguments, "hour"));
        Ok(ToolResult { text: format!("Scheduled: {when}."), summary: "scheduled".to_string(), ending: Ending::Done })
    }
}

/// Return the line of the crontab that calls this program, with the folder of llama-server on the PATH.
fn line_of_this_program(arguments: &Value) -> AppResult<String> {
    let llama_server = llama_server_in(&env::var_os("PATH").unwrap_or_default())?;
    cron_line(arguments, ZonedDateTime::now().datetime(), &env::current_exe()?, &llama_server)
}

/// Return the line of the crontab that runs the task, or why the arguments give none.
fn cron_line(arguments: &Value, now: DateTime, agentcli: &Path, llama_server: &Path) -> AppResult<String> {
    let prompt = text_argument(arguments, "schedule").trim();
    if prompt.is_empty() || prompt.starts_with('/') {
        return Err("schedule must be an instruction, and cannot start with /".into());
    }
    if prompt.contains(|character: char| character.is_control() || character == '\\') {
        return Err("schedule must be one line, with no backslash".into());
    }
    let hour_written = text_argument(arguments, "hour");
    let time =
        Time::strptime("%H:%M", hour_written).map_err(|_| format!("{hour_written:?} is not an hour as HH:MM"))?;
    let (days, condition) = days_and_condition(text_argument(arguments, "frequency"), time, now)?;

    let folder_of_llama_server = llama_server.parent().unwrap_or(Path::new("/")).display();
    let path = in_quotes(&format!("{folder_of_llama_server}:/usr/bin:/bin"));
    let agentcli = in_quotes(&agentcli.display().to_string());
    let command = format!("{condition}PATH={path} {agentcli} --run-task {}", in_quotes(prompt));
    // To cron a % is a line break, unless a backslash comes before it.
    let command = command.replace('%', "\\%");
    if command.len() >= 1000 {
        return Err("schedule is too long: cron takes commands of up to 999 bytes".into());
    }
    Ok(format!("{} {} {days} {command}", time.minute(), time.hour()))
}

/// Return the days of the frequency as cron writes them, and what the shell checks first: cron has no year, so a task
/// that runs once compares the date.
fn days_and_condition(frequency: &str, time: Time, now: DateTime) -> AppResult<(String, String)> {
    if frequency == "daily" {
        return Ok(("* * *".to_string(), String::new()));
    }
    let weekdays = ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"];
    if let Some(weekday) = frequency.strip_prefix("weekly ")
        && let Some(number) = weekdays.iter().position(|name| *name == weekday.to_lowercase())
    {
        return Ok((format!("* * {number}"), String::new()));
    }
    if let Some(date_written) = frequency.strip_prefix("once ")
        && let Ok(date) = Date::strptime("%Y-%m-%d", date_written)
    {
        if date.to_datetime(time) <= now {
            return Err(format!("{date} {time} has passed: now it is {}", now.strftime("%Y-%m-%d %H:%M")).into());
        }
        let condition = format!("[ \"$(date +%F)\" = {date} ] && ");
        return Ok((format!("{} {} *", date.day(), date.month()), condition));
    }
    Err(format!("{frequency:?} is not a frequency: write once YYYY-MM-DD, daily, or weekly WEEKDAY").into())
}

/// Return the text as one word of the shell, which runs nothing of what is in it.
fn in_quotes(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// Add the line to the end of the crontab of the user, keeping what is there.
fn add_to_crontab(line: &str) -> AppResult<()> {
    let listed = Command::new("crontab").arg("-l").output()?;
    let problem = String::from_utf8_lossy(&listed.stderr);
    // With any other failure the lines there are unknown, and writing would lose them.
    if !listed.status.success() && !problem.contains("no crontab for") {
        return Err(format!("the crontab could not be read: {}", problem.trim()).into());
    }
    let mut crontab = listed.stdout;
    if !crontab.is_empty() && !crontab.ends_with(b"\n") {
        crontab.push(b'\n');
    }
    crontab.extend(format!("{line}\n").bytes());

    let mut writing =
        Command::new("crontab").arg("-").stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped()).spawn()?;
    if let Some(mut input) = writing.stdin.take() {
        input.write_all(&crontab)?;
    }
    let written = writing.wait_with_output()?;
    if !written.status.success() {
        let problem = String::from_utf8_lossy(&written.stderr);
        return Err(format!("the crontab could not be written: {}", problem.trim()).into());
    }
    Ok(())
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

    /// The summary shows the frequency, the hour and the schedule.
    #[test]
    fn schedule_task_summary() {
        let tool = ScheduleTask;
        let arguments = json!({"hour": "14:30", "frequency": "daily", "schedule": "write the report"});
        assert_eq!(tool.summary(&arguments), "daily 14:30 write the report");
    }

    /// Return the line for those arguments, written at noon of 2027-01-02.
    fn line_of(frequency: &str, hour: &str, schedule: &str) -> Result<String, String> {
        let arguments = json!({"hour": hour, "frequency": frequency, "schedule": schedule});
        let now = jiff::civil::date(2027, 1, 2).at(12, 0, 0, 0);
        cron_line(&arguments, now, Path::new("/a b/agentcli"), Path::new("/opt/bin/llama-server"))
            .map_err(|error| error.to_string())
    }

    /// Each frequency gives the days of cron, and a task that runs once also checks the year.
    #[test]
    fn frequency_becomes_the_days_of_cron() {
        let command = "PATH='/opt/bin:/usr/bin:/bin' '/a b/agentcli' --run-task 'go'";
        assert_eq!(line_of("daily", "09:05", "go").unwrap(), format!("5 9 * * * {command}"));
        assert_eq!(line_of("weekly Friday", "18:00", "go").unwrap(), format!("0 18 * * 5 {command}"));
        let once = format!("30 14 8 1 * [ \"$(date +\\%F)\" = 2027-01-08 ] && {command}");
        assert_eq!(line_of("once 2027-01-08", "14:30", "go").unwrap(), once);
    }

    /// The shell gives the program the prompt as it was written, and runs nothing of it.
    #[test]
    fn prompt_reaches_the_program_whole() {
        let prompt = "it's 100% $(touch x) `id`; rm -rf \"~\" '; echo no";
        let line = line_of("daily", "09:00", prompt).unwrap();
        let (_, prompt_in_quotes) = line.split_once("--run-task ").unwrap();
        // Cron takes the backslash off each % before the shell reads the command.
        let command = format!("printf %s {}", prompt_in_quotes.replace("\\%", "%"));
        let finished = Command::new("/bin/sh").arg("-c").arg(command).output().unwrap();
        assert_eq!(String::from_utf8(finished.stdout).unwrap(), prompt);
    }

    /// What cron could not run as asked is an error that the model reads.
    #[test]
    fn task_that_cannot_be_scheduled_says_why() {
        let long = "a".repeat(1000);
        for (frequency, hour, schedule, problem) in [
            ("daily", "", "go", "is not an hour"),
            ("daily", "25:00", "go", "is not an hour"),
            ("monthly", "09:00", "go", "is not a frequency"),
            ("weekly someday", "09:00", "go", "is not a frequency"),
            ("once 2027-02-30", "09:00", "go", "is not a frequency"),
            ("once 2027-01-02", "11:59", "go", "has passed: now it is 2027-01-02 12:00"),
            ("daily", "09:00", " ", "must be an instruction"),
            ("daily", "09:00", "/reload", "must be an instruction"),
            ("daily", "09:00", "go\n* * * * * id", "must be one line"),
            ("daily", "09:00", "go \\% id", "no backslash"),
            ("daily", "09:00", &long, "too long"),
        ] {
            let error = line_of(frequency, hour, schedule).unwrap_err();
            assert!(error.contains(problem), "{error}");
        }
    }
}
