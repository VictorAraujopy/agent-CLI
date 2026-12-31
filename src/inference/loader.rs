//! Loading: starts llama-server with a .gguf file, for one of its two tasks, and stops it.

use std::env;
use std::ffi::OsStr;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::net::TcpListener;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio, id};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, Signal, getuid, kill_process, test_kill_process};

use crate::AppResult;
use crate::inference::http::{HttpClient, json_in};

#[cfg(test)]
mod tests;

const TIME_TO_END_A_SERVER: Duration = Duration::from_secs(10);

/// What a llama-server is started for. It does only one of the two, so each has a server of its own.
#[derive(Clone, Copy)]
pub enum Task {
    /// Writing the replies of the conversation.
    Generation,
    /// Turning texts into vectors.
    Embedding,
}

/// A llama-server this session started. Dropping it ends the server, so none is left behind by an early return.
pub struct LocalServer {
    process: Child,
    pub client: HttpClient,
    log_file: PathBuf,
    /// Where the lines of this server start in the log, which the servers it replaced also wrote to.
    log_start: u64,
    /// The file that tells which session started the server.
    record: PathBuf,
}

/// Start llama-server with the .gguf file, for that task, and return it once the model is ready.
pub fn load_model(model_path: &Path, task: Task) -> AppResult<LocalServer> {
    let program = llama_server_in(&env::var_os("PATH").unwrap_or_default())?;
    let folder = folder_of_the_servers_in(&env::temp_dir())?;
    load_model_with(&program, &folder, model_path, task)
}

/// Load the model with that llama-server, whose log and record go to the folder.
pub(crate) fn load_model_with(program: &Path, folder: &Path, model_path: &Path, task: Task) -> AppResult<LocalServer> {
    if !model_path.is_file() {
        return Err(format!("the model file {} does not exist", model_path.display()).into());
    }
    end_servers_left_behind(folder)?;
    let mut server = start_server(program, folder, model_path, task)?;
    server.wait_until_ready()?;
    Ok(server)
}

/// Return the llama-server in the folders of the PATH given, or an error that says what to install.
pub(crate) fn llama_server_in(folders_of_the_path: &OsStr) -> AppResult<PathBuf> {
    for folder in env::split_paths(folders_of_the_path) {
        let program = folder.join("llama-server");
        if fs::metadata(&program).is_ok_and(|found| found.is_file() && found.permissions().mode() & 0o111 != 0) {
            return Ok(program);
        }
    }
    Err("llama-server was not found on the PATH: install llama.cpp, as the README shows".into())
}

/// Return this user's folder for the logs and the records of the servers, creating it if it is missing.
fn folder_of_the_servers_in(temporary_folder: &Path) -> AppResult<PathBuf> {
    // On Linux every user shares the temporary folder: one another user made or can write to is not used.
    let folder = temporary_folder.join(format!("agent-cli-{}", getuid().as_raw()));
    match DirBuilder::new().mode(0o700).create(&folder) {
        Err(error) if error.kind() != ErrorKind::AlreadyExists => return Err(error.into()),
        _ => {}
    }
    if !belongs_only_to_this_user(&folder)? {
        return Err(format!("{} must be a folder that only this user can open", folder.display()).into());
    }
    Ok(folder)
}

/// Tell whether the path is a folder of this user that no other user can open, and not a link to one.
fn belongs_only_to_this_user(folder: &Path) -> io::Result<bool> {
    let found = fs::symlink_metadata(folder)?;
    let owned_by_this_user = found.uid() == getuid().as_raw();
    let closed_to_others = found.mode() & 0o077 == 0;
    Ok(found.is_dir() && owned_by_this_user && closed_to_others)
}

/// A file of the folder that tells which session started a server.
struct Record {
    file: PathBuf,
    server_id: i32,
    session_id: i32,
}

/// End the servers of sessions that closed without ending them, which keep the memory of their models taken.
fn end_servers_left_behind(folder: &Path) -> AppResult<()> {
    for record in records_in(folder)? {
        if is_running(record.session_id) {
            continue;
        }
        if is_a_llama_server(record.server_id)? {
            end_process(record.server_id);
        }
        fs::remove_file(&record.file)?;
    }
    Ok(())
}

/// Ask every server of this session to end, and do not wait for them. Their records stay in the folder, so a server
/// that goes on running is ended by the next session.
pub fn ask_the_servers_to_end() -> AppResult<()> {
    ask_servers_of(id().cast_signed(), &folder_of_the_servers_in(&env::temp_dir())?)
}

/// Ask every server that the session started, as the records of the folder tell, to end.
fn ask_servers_of(session_id: i32, folder: &Path) -> AppResult<()> {
    for record in records_in(folder)? {
        if record.session_id == session_id && is_a_llama_server(record.server_id)? {
            signal(record.server_id, Signal::TERM);
        }
    }
    Ok(())
}

/// Return the records in the folder.
fn records_in(folder: &Path) -> AppResult<Vec<Record>> {
    let mut records = Vec::new();
    for entry in fs::read_dir(folder)? {
        let file = entry?.path();
        let Some(server_id) = server_of_the_record(&file) else {
            continue;
        };
        // A record with no number in it is being written now, or was just removed: its session is running.
        if let Ok(session_id) = fs::read_to_string(&file).unwrap_or_default().parse() {
            records.push(Record { file, server_id, session_id });
        }
    }
    Ok(records)
}

/// Return the process number in the name of a record, or None for any other file of the folder.
fn server_of_the_record(record: &Path) -> Option<i32> {
    let name = record.file_name()?.to_str()?;
    let number = name.strip_prefix("llama-server-")?.strip_suffix(".session")?;
    number.parse().ok()
}

/// Tell whether a process with that number exists now.
fn is_running(process_id: i32) -> bool {
    let Some(process) = Pid::from_raw(process_id) else {
        return false;
    };
    match test_kill_process(process) {
        Ok(()) => true,
        // A process of another user exists too, and is not ours to signal.
        Err(error) => error == rustix::io::Errno::PERM,
    }
}

/// Tell whether the process is a llama-server: the number in a record may belong to another program by now.
fn is_a_llama_server(process_id: i32) -> AppResult<bool> {
    let finished = Command::new("ps").args(["-p", &process_id.to_string(), "-o", "comm="]).output()?;
    let program = String::from_utf8_lossy(&finished.stdout).trim().to_string();
    Ok(Path::new(&program).file_name() == Some(OsStr::new("llama-server")))
}

/// Ask a process that is not a child of this one to end, wait for it, and kill it if it is still there.
fn end_process(process_id: i32) {
    signal(process_id, Signal::TERM);
    let give_up_at = Instant::now() + TIME_TO_END_A_SERVER;
    while is_running(process_id) && Instant::now() < give_up_at {
        thread::sleep(Duration::from_millis(100));
    }
    if is_running(process_id) {
        signal(process_id, Signal::KILL);
    }
}

/// Send the signal to the process, if it is still there.
fn signal(process_id: i32, signal: Signal) {
    if let Some(process) = Pid::from_raw(process_id) {
        // It only fails when the process ended meanwhile, which is what the signal asks for.
        let _ = kill_process(process, signal);
    }
}

/// Wait for the child process to end, and return None when it is still running after the longest wait.
fn wait_at_most(process: &mut Child, longest_wait: Duration) -> io::Result<Option<ExitStatus>> {
    let give_up_at = Instant::now() + longest_wait;
    while Instant::now() < give_up_at {
        if let Some(exit_status) = process.try_wait()? {
            return Ok(Some(exit_status));
        }
        thread::sleep(Duration::from_millis(50));
    }
    process.try_wait()
}

/// Return a port of this machine that nothing listens on now, chosen by the system.
fn free_port() -> io::Result<u16> {
    let probe = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(probe.local_addr()?.port())
}

/// Return a key nobody can guess: 32 random bytes of the system, in hexadecimal.
fn random_key() -> io::Result<String> {
    let mut bytes = [0; 32];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    let mut key = String::new();
    for byte in bytes {
        key.push_str(&format!("{byte:02x}"));
    }
    Ok(key)
}

/// Return the arguments of the server: those of any task, and then those of this one.
fn server_arguments(model_path: &Path, task: Task, port: u16) -> Vec<String> {
    let of_any_task = [
        "--host 127.0.0.1",
        // One conversation, or one text at a time: more slots would split the context among others that never come.
        "--parallel 1",
        // The context already keeps what was read of the conversation; a copy in memory would only take room.
        "--cache-ram 0",
        // Every line of the log starts with its time and its level, E for an error: a failed load is told by them.
        "--log-timestamps",
        "--log-prefix",
        "--no-webui",
    ];
    let model_path = model_path.to_string_lossy().to_string();
    let mut arguments = vec!["--model".to_string(), model_path, "--port".to_string(), port.to_string()];
    for argument in of_any_task.iter().chain(arguments_of(task)) {
        for word in argument.split(' ') {
            arguments.push(word.to_string());
        }
    }
    arguments
}

/// Return the arguments that only a server of that task gets.
fn arguments_of(task: Task) -> &'static [&'static str] {
    match task {
        Task::Generation => &[
            "--n-gpu-layers all",
            "--flash-attn on",
            // The context grows up to what the GPU has free, leaving 512 MiB, and never below 4096 tokens.
            "--fit on",
            "--fit-target 512",
            "--fit-ctx 4096",
            // The server tells how far it read after each batch, and a stop is seen only then: 512 tokens instead of
            // 2048 make the stop take under a second while a long conversation is read, at the same speed.
            "--batch-size 512",
            // The chat template of the .gguf writes the tools and reads the calls back, the same way for every model.
            "--jinja",
        ],
        Task::Embedding => &[
            "--embeddings",
            // On the processor: the model of the conversation has a context fitted to all that the GPU had free.
            "--device none",
            // One copy of the weights in memory: a second one, laid out for the processor, gains little on short texts.
            "--no-repack",
            // As much as many embedding models take, and enough for most of the texts searched.
            "--ctx-size 512",
        ],
    }
}

/// Start the server as a child process that writes to the log of its task, and record who started it.
fn start_server(program: &Path, folder: &Path, model_path: &Path, task: Task) -> AppResult<LocalServer> {
    let session_id = id();
    // One log for each task: the two servers run at the same time, and what broke one is looked for in its lines.
    let log_file = match task {
        Task::Generation => folder.join(format!("session-{session_id}-generation.log")),
        Task::Embedding => folder.join(format!("session-{session_id}-embedding.log")),
    };
    let log = OpenOptions::new().append(true).create(true).open(&log_file)?;
    let log_start = log.metadata()?.len();
    let port = free_port()?;
    let key = random_key()?;
    let process = Command::new(program)
        .args(server_arguments(model_path, task, port))
        // The key goes in the environment, which other users of the machine cannot read, unlike the arguments.
        // Nothing else of this session's environment goes.
        .env_clear()
        .env("LLAMA_API_KEY", &key)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    let record = folder.join(format!("llama-server-{}.session", process.id()));
    // While it reads a conversation the server sends its progress at every batch, so two minutes with nothing
    // arriving means it hung; a server that ended closes the connection instead.
    let client = HttpClient::new(port, &key, Duration::from_secs(120));
    let server = LocalServer { process, client, log_file, log_start, record };
    fs::write(&server.record, session_id.to_string())?;
    Ok(server)
}

/// Return the message of a log line written at the error level, or None for any other line.
fn error_in(line: &str) -> Option<&str> {
    let (_time, rest) = line.split_once(' ')?;
    let (level, message) = rest.split_once(' ')?;
    (level == "E").then_some(message.trim())
}

/// Return the first error in the log, which caused the ones after it, or else its last line.
fn reason_in(log: &str) -> &str {
    let lines = log.trim().lines();
    match lines.clone().find_map(error_in) {
        Some(first_error) => first_error,
        None => lines.last().unwrap_or_default(),
    }
}

/// Tell whether the log says that the memory of the GPU ran out, as Metal, CUDA and Vulkan say it.
fn tells_of_full_memory(log: &str) -> bool {
    let log = log.to_lowercase();
    ["insufficient memory", "out of memory", "outofdevicememory"].iter().any(|words| log.contains(words))
}

impl LocalServer {
    /// Return a server whose requests go to that port, with a process of its own that only waits.
    #[cfg(test)]
    pub fn for_a_test(port: u16) -> LocalServer {
        LocalServer {
            process: Command::new("/bin/sleep").arg("60").spawn().unwrap(),
            client: HttpClient::new(port, "the-key", Duration::from_secs(5)),
            log_file: PathBuf::from("the-log"),
            log_start: 0,
            record: PathBuf::new(),
        }
    }

    /// End the process without telling the session, as a crash does.
    #[cfg(test)]
    pub fn end_for_a_test(&mut self) {
        self.process.kill().unwrap();
        self.process.wait().unwrap();
    }

    /// Ask the server every fifth of a second whether the model is loaded; an error when the server ends first.
    fn wait_until_ready(&mut self) -> AppResult<()> {
        while self.process.try_wait()?.is_none() {
            // While the model loads the server refuses the request and, before that, does not answer.
            if self.client.get("/health").is_ok() {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(200));
        }
        let log = self.log()?;
        let what_happened = format!("llama-server ended before the model was loaded: {}", reason_in(&log));
        Err(format!("{what_happened} (the whole log is in {})", self.log_file.display()).into())
    }

    /// Ask the server how many tokens its context holds, which are never more than the model was trained with.
    pub fn context_tokens(&self) -> AppResult<u64> {
        let mut answer = self.client.get("/props")?;
        match json_in(&mut answer)["default_generation_settings"]["n_ctx"].as_u64() {
            Some(tokens) => Ok(tokens),
            None => Err("llama-server did not tell the size of the context".into()),
        }
    }

    /// Return why the server cannot answer any more, or None while it still can.
    pub fn what_broke(&mut self) -> Option<String> {
        // On a Mac the server goes on running after this, and fails every request that follows.
        if self.log().is_ok_and(|log| tells_of_full_memory(&log)) {
            return Some("the GPU ran out of memory (close what else is using it)".to_string());
        }
        let is_running = matches!(self.process.try_wait(), Ok(None));
        if is_running {
            return None;
        }
        Some(format!("llama-server ended by itself (its log is in {})", self.log_file.display()))
    }

    /// Return what this server wrote to the log.
    fn log(&self) -> io::Result<String> {
        let mut file = File::open(&self.log_file)?;
        file.seek(SeekFrom::Start(self.log_start))?;
        let mut written = Vec::new();
        file.read_to_end(&mut written)?;
        Ok(String::from_utf8_lossy(&written).to_string())
    }
}

impl Drop for LocalServer {
    /// End the server and wait for it, which frees the memory the model takes.
    fn drop(&mut self) {
        // The number of a server that already ended may belong to another program by now.
        if matches!(self.process.try_wait(), Ok(None)) {
            signal(self.process.id().cast_signed(), Signal::TERM);
        }
        let has_ended = matches!(wait_at_most(&mut self.process, TIME_TO_END_A_SERVER), Ok(Some(_)));
        if !has_ended {
            // Nothing is left to try when these fail, and a drop has nobody to tell.
            let _ = self.process.kill();
            let _ = self.process.wait();
        }
        // A record left behind only makes the next session look for a server that is gone.
        let _ = fs::remove_file(&self.record);
    }
}
