//! The arguments of the command line: what agentcli was called with.

use std::env;
use std::process::exit;

const USAGE: &str = "usage: agentcli [-h] [-r] [--run-task PROMPT]";
const HELP: &str = "
Terminal agent for local GGUF models.

options:
  -h, --help    show this help message and exit
  -r, --resume  choose an earlier conversation of this folder to continue
  --run-task PROMPT
                run the prompt with no screen and no questions, save the conversation and exit";

/// What the user asked for when calling agentcli.
#[derive(Default)]
pub struct Arguments {
    /// Continue an earlier conversation of the folder.
    pub resumes: bool,
    /// The prompt of a scheduled task, to run with no one at the terminal.
    pub task: Option<String>,
}

/// Return the arguments agentcli was called with. Asking for help, or for something unknown, ends the program here.
pub fn read_arguments() -> Arguments {
    let mut arguments = Arguments::default();
    let mut unknown_arguments = Vec::new();
    let mut words = env::args().skip(1);
    while let Some(argument) = words.next() {
        match argument.as_str() {
            "-r" | "--resume" => arguments.resumes = true,
            "--run-task" => match words.next() {
                Some(prompt) => arguments.task = Some(prompt),
                None => unknown_arguments.push(argument),
            },
            "-h" | "--help" => {
                println!("{USAGE}\n{HELP}");
                exit(0);
            }
            _ => unknown_arguments.push(argument),
        }
    }
    if !unknown_arguments.is_empty() {
        eprintln!("{USAGE}\nagentcli: error: unrecognized arguments: {}", unknown_arguments.join(" "));
        exit(2);
    }
    arguments
}
