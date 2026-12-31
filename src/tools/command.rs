//! The tool that runs a shell command in the working folder: run_command.

use std::io::{self, PipeReader, Read};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, Signal, kill_process_group, setsid};
use serde_json::{Value, json};

use crate::AppResult;
use crate::stop::StopFlag;
use crate::tools::reading_commands::only_reads;
use crate::tools::tool::{Ending, Tool, ToolResult, lines_of, text_argument};

/// Runs a shell command in the working folder, asking first unless it only reads, and returns its output.
pub struct RunCommand {
    working_folder: PathBuf,
    time_limit: Duration,
}

/// A command that is running, and what it writes, which a thread hands over as it comes.
struct RunningCommand {
    process: Child,
    written: Receiver<Vec<u8>>,
}

/// What a command wrote, of which only the end is kept: a command can write without ever stopping.
#[derive(Default)]
struct Output {
    end: Vec<u8>,
    characters_left_out: usize,
}

impl RunCommand {
    /// Keep the folder the commands run in and how long each one may take.
    pub fn new(working_folder: &Path, time_limit: Duration) -> RunCommand {
        RunCommand { working_folder: working_folder.to_path_buf(), time_limit }
    }

    /// Gather what the command writes until it ends, and return why it was ended early, or None when it was not.
    fn wait_for_the_end(
        &self,
        running: &mut RunningCommand,
        output: &mut Output,
        stop_requested: &StopFlag,
    ) -> AppResult<Option<String>> {
        let started_at = Instant::now();
        while !running.has_ended(output)? {
            if stop_requested.was_asked() {
                running.end(output);
                return Ok(Some("stopped by the user".to_string()));
            }
            if started_at.elapsed() > self.time_limit {
                running.end(output);
                return Ok(Some(format!("stopped after {} seconds", self.time_limit.as_secs_f64())));
            }
        }
        Ok(None)
    }
}

impl Tool for RunCommand {
    /// Return the name the model calls the tool by.
    fn name(&self) -> &'static str {
        "run_command"
    }

    /// Return what the model reads about the tool.
    fn description(&self) -> String {
        format!(
            "Run a shell command in the working folder and return its exit code and its output. \
             The command gets no input, and it is stopped after {} seconds.",
            self.time_limit.as_secs_f64()
        )
    }

    /// Return the schema of the only argument: the command.
    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command, as it is typed in a shell."},
            },
            "required": ["command"],
        })
    }

    /// Return the command.
    fn summary(&self, arguments: &Value) -> String {
        text_argument(arguments, "command").to_string()
    }

    /// Ask unless the command only reads, and nothing secret: any other can do anything the user can.
    fn asks_permission(&self, arguments: &Value) -> AppResult<bool> {
        Ok(!only_reads(text_argument(arguments, "command"), &self.working_folder))
    }

    /// Run the command and return its exit code and output, or why it was ended before it finished.
    fn run(&self, arguments: &Value, stop_requested: &StopFlag) -> AppResult<ToolResult> {
        let mut running = start(text_argument(arguments, "command"), &self.working_folder)?;
        let mut output = Output::default();
        let stop_reason = self.wait_for_the_end(&mut running, &mut output, stop_requested)?;
        let exit_status = running.process.wait()?;

        let ran_well = exit_status.success() && stop_reason.is_none();
        let how_it_ended = match stop_reason {
            Some(reason) => reason,
            None => format!("exit code {}", exit_code(exit_status)),
        };
        let mut summary = vec![how_it_ended.clone()];
        summary.extend(output.last_lines());
        Ok(ToolResult {
            text: format!("{how_it_ended}\n{}", output.text()),
            summary: summary.join("\n"),
            ending: if ran_well { Ending::Done } else { Ending::Failed },
        })
    }
}

impl RunningCommand {
    /// Wait a moment for what the command writes, and tell whether it ended and wrote everything.
    fn has_ended(&mut self, output: &mut Output) -> AppResult<bool> {
        let a_moment = Duration::from_millis(100);
        match self.written.recv_timeout(a_moment) {
            Ok(written) => output.add(&written),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                if self.process.try_wait()?.is_some() {
                    return Ok(true);
                }
                // It closed its output and still runs, so there is nothing to receive while it does.
                thread::sleep(a_moment);
            }
        }
        Ok(false)
    }

    /// End the command and every process it started, and gather what they wrote until then.
    fn end(&self, output: &mut Output) {
        if let Some(group) = Pid::from_raw(self.process.id().cast_signed()) {
            // It only fails when the whole group is already gone, which is the goal here.
            let _ = kill_process_group(group, Signal::KILL);
        }
        // A process that left the group keeps the output open: what it writes is not waited for.
        let give_up_at = Instant::now() + Duration::from_secs(1);
        while Instant::now() < give_up_at
            && let Ok(written) = self.written.recv_timeout(Duration::from_secs(1))
        {
            output.add(&written);
        }
    }
}

impl Output {
    /// Add what the command just wrote, leaving out the start when there is far more than the model gets.
    fn add(&mut self, written: &[u8]) {
        self.end.extend_from_slice(written);
        if self.end.len() > 1_000_000 {
            // Twenty thousand characters, which is what the model gets, take at most four bytes each.
            let start: Vec<u8> = self.end.drain(..self.end.len() - 80_000).collect();
            self.characters_left_out += String::from_utf8_lossy(&start).chars().count();
        }
    }

    /// Return the last 20,000 characters of the output, saying how many came before them, if any.
    fn text(&self) -> String {
        let most_characters = 20_000;
        let end = String::from_utf8_lossy(&self.end);
        let surplus = end.chars().count().saturating_sub(most_characters);
        let left_out = self.characters_left_out + surplus;
        if left_out == 0 {
            return end.to_string();
        }
        let last_characters: String = end.chars().skip(surplus).collect();
        format!("[the first {left_out} characters of the output were left out]\n{last_characters}")
    }

    /// Return the last three lines of the output that have text.
    fn last_lines(&self) -> Vec<String> {
        let end = String::from_utf8_lossy(&self.end);
        let mut lines_with_text = Vec::new();
        for line in lines_of(&end) {
            if !line.trim().is_empty() {
                lines_with_text.push(line.to_string());
            }
        }
        let first_shown = lines_with_text.len().saturating_sub(3);
        lines_with_text.split_off(first_shown)
    }
}

/// Start the command in a shell, in a session of its own, with no input and its output and errors in one pipe.
#[expect(unsafe_code, reason = "the standard library has no stable way to start a process in a new session")]
fn start(command_written: &str, working_folder: &Path) -> AppResult<RunningCommand> {
    let (output_reader, output_writer) = io::pipe()?;
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(command_written)
        .current_dir(working_folder)
        // The screen owns the terminal: a command that waits for input gets none and ends instead of hanging.
        .stdin(Stdio::null())
        .stdout(output_writer.try_clone()?)
        .stderr(output_writer);
    // With no terminal it never draws over the screen, and ending its group ends what it started too.
    // SAFETY: between the fork and the exec the closure only makes one system call and allocates nothing.
    unsafe {
        command.pre_exec(|| {
            setsid()?;
            Ok(())
        });
    }
    let process = command.spawn()?;
    // The command holds a copy of the writing end of the pipe, which never closes while a copy is open.
    drop(command);

    let (sender, written) = sync_channel(16);
    thread::spawn(move || hand_over(output_reader, &sender));
    Ok(RunningCommand { process, written })
}

/// Read what the command writes and hand it over as it comes, until the command closes its output.
fn hand_over(mut output_reader: PipeReader, sender: &SyncSender<Vec<u8>>) {
    let mut buffer = vec![0; 64 * 1024];
    while let Ok(length) = output_reader.read(&mut buffer) {
        // Nobody receives any more once the tool gave its result.
        if length == 0 || sender.send(buffer[..length].to_vec()).is_err() {
            return;
        }
    }
}

/// Return the exit code of a command, which for one ended by a signal is the number of the signal, negative.
fn exit_code(exit_status: ExitStatus) -> i32 {
    match exit_status.code() {
        Some(code) => code,
        None => -exit_status.signal().unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use rustix::process::test_kill_process;

    use super::*;

    /// Run the command in the folder, with ten seconds to end.
    fn run_in(folder: &Path, command: &str) -> ToolResult {
        run_until(folder, command, Duration::from_secs(10), &StopFlag::default())
    }

    /// Run the command in the folder, up to the time limit or a stop.
    fn run_until(folder: &Path, command: &str, time_limit: Duration, stop_requested: &StopFlag) -> ToolResult {
        let tool = RunCommand::new(folder, time_limit);
        tool.run(&json!({"command": command}), stop_requested).unwrap()
    }

    /// The command starts in the working folder, and its output and its errors come together after its exit code.
    #[test]
    fn command_runs_in_the_working_folder_and_returns_what_it_wrote() {
        let folder = tempfile::tempdir().unwrap();
        let path = fs::canonicalize(folder.path()).unwrap();
        assert_eq!(run_in(&path, "pwd").text, format!("exit code 0\n{}\n", path.display()));
        let failed = run_in(&path, "echo written; echo failed >&2; exit 3");
        assert_eq!((failed.text.as_str(), failed.ending), ("exit code 3\nwritten\nfailed\n", Ending::Failed));
        assert_eq!(run_in(&path, "kill -9 $$").text, "exit code -9\n");
        let lines = run_in(&path, "printf 'one\\ntwo\\n\\nthree\\nfour\\n'");
        assert_eq!((lines.summary.as_str(), lines.ending), ("exit code 0\ntwo\nthree\nfour", Ending::Done));
    }

    /// A command that reads its input gets none and ends, and it has no terminal to draw on.
    #[test]
    fn command_gets_no_input_and_no_terminal() {
        assert_eq!(run_in(Path::new("/"), "cat").text, "exit code 0\n");
        assert_eq!(run_in(Path::new("/"), "(echo drawn > /dev/tty) 2>/dev/null").ending, Ending::Failed);
    }

    /// Only the last 20,000 characters reach the model, which is told how many came before them.
    #[test]
    fn long_output_keeps_its_end() {
        let result = run_in(Path::new("/"), "head -c 30000 /dev/zero | tr '\\0' 'x'; echo; echo the-end");
        assert!(result.text.contains("[the first 10009 characters of the output were left out]"));
        assert!(result.text.ends_with("x\nthe-end\n"));
        let result = run_in(Path::new("/"), "head -c 3000000 /dev/zero | tr '\\0' 'x'; echo; echo the-end");
        assert!(result.text.contains("[the first 2980009 characters of the output were left out]"));
        assert_eq!(result.text.lines().last(), Some("the-end"));
    }

    /// A stop ends the command at once, with what it started, and keeps what it wrote.
    #[test]
    fn stop_ends_the_command_and_what_it_started() {
        let folder = tempfile::tempdir().unwrap();
        let stop_requested = StopFlag::default();
        let asked_later = stop_requested.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            asked_later.ask();
        });
        let started_at = Instant::now();
        let command = "echo before; sleep 30 & echo $! > child; wait";
        let result = run_until(folder.path(), command, Duration::from_secs(20), &stop_requested);
        assert!(started_at.elapsed() < Duration::from_secs(5));
        assert_eq!((result.text.as_str(), result.ending), ("stopped by the user\nbefore\n", Ending::Failed));
        let child = fs::read_to_string(folder.path().join("child")).unwrap().trim().parse().unwrap();
        while test_kill_process(Pid::from_raw(child).unwrap()).is_ok() {
            assert!(started_at.elapsed() < Duration::from_secs(5));
            thread::sleep(Duration::from_millis(20));
        }
    }

    /// A command that passes the time allowed is ended, also when it closed its output or never stops writing.
    #[test]
    fn command_that_takes_too_long_is_ended() {
        for command in ["sleep 30", "exec >&- 2>&-; sleep 30", "yes"] {
            let started_at = Instant::now();
            let half_a_second = Duration::from_millis(500);
            let result = run_until(Path::new("/"), command, half_a_second, &StopFlag::default());
            assert!(started_at.elapsed() < Duration::from_secs(5), "{command}");
            assert!(result.text.starts_with("stopped after 0.5 seconds\n"), "{command}");
        }
    }

    /// The model is told the time a command may take, and the screen shows the command as the model wrote it.
    #[test]
    fn description_tells_the_time_limit_and_summary_is_the_command() {
        let tool = RunCommand::new(Path::new("/"), Duration::from_secs(120));
        assert!(tool.description().ends_with("it is stopped after 120 seconds."));
        assert_eq!(tool.summary(&json!({"command": "ls -la"})), "ls -la");
    }
}
