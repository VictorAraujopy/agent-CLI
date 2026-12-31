//! Loading: starts llama-server with the .gguf file, alone or split with RPC servers, and stops it.

use std::env;
use std::ffi::OsStr;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio, id};
use std::thread;
use std::time::{Duration, Instant};

use rustix::process::{Pid, Signal, getuid, kill_process, test_kill_process};

use crate::AppResult;
use crate::inference::http::HttpClient;

#[cfg(test)]
mod tests;

const TIME_TO_END_A_SERVER: Duration = Duration::from_secs(10);

/// A llama-server this session started. Dropping it ends the server, so none is left behind by an early return.
pub struct LocalServer {
    process: Child,
    log_file: PathBuf,
    /// Where the lines of this server start in the log, which the earlier servers of the session also wrote to.
    log_start: u64,
    /// The file that tells which session started the server.
    record: PathBuf,
}

/// Start llama-server with the .gguf file, and return it with the way to it once the model is ready to answer.
pub fn load_model(model_path: &Path, rpc_servers: &[String]) -> AppResult<(LocalServer, HttpClient)> {
    let program = llama_server_in(&env::var_os("PATH").unwrap_or_default())?;
    let folder = folder_of_the_servers_in(&env::temp_dir())?;
    load_model_with(&program, &folder, model_path, rpc_servers)
}

/// Load the model with that llama-server, whose log and record go to the folder.
fn load_model_with(
    program: &Path,
    folder: &Path,
    model_path: &Path,
    rpc_servers: &[String],
) -> AppResult<(LocalServer, HttpClient)> {
    if !model_path.is_file() {
        return Err(format!("the model file {} does not exist", model_path.display()).into());
    }
    for rpc_server in rpc_servers {
        check_it_answers(rpc_server)?;
        check_it_speaks_rpc(program, rpc_server, Duration::from_secs(15))?;
    }
    end_servers_left_behind(folder)?;

    let port = free_port()?;
    let key = random_key()?;
    let arguments = server_arguments(model_path, rpc_servers, port);
    let mut server = start_server(program, &arguments, &key, folder)?;
    // While it reads a conversation the server sends its progress at every batch, so two minutes with nothing
    // arriving means it hung; a server that ended closes the connection instead.
    let longest_silence = Duration::from_secs(120);
    let address = format!("http://127.0.0.1:{port}");
    let client = HttpClient::to_this_machine("llama-server", &address, &key, longest_silence);
    server.wait_until_ready(&client)?;
    Ok((server, client))
}

/// Return the llama-server in the folders of the PATH given, or an error that says what to install.
fn llama_server_in(folders_of_the_path: &OsStr) -> AppResult<PathBuf> {
    for folder in env::split_paths(folders_of_the_path) {
        let program = folder.join("llama-server");
        if fs::metadata(&program).is_ok_and(|found| found.is_file() && found.permissions().mode() & 0o111 != 0) {
            return Ok(program);
        }
    }
    Err("llama-server was not found on the PATH: install llama.cpp, as the README shows".into())
}

/// Return this user's folder for the logs of the servers and for which session started each one, creating it if missing.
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

/// End the servers of sessions that closed without ending them, which keep the memory of their models taken.
fn end_servers_left_behind(folder: &Path) -> AppResult<()> {
    for entry in fs::read_dir(folder)? {
        let record = entry?.path();
        let Some(server_id) = server_of_the_record(&record) else {
            continue;
        };
        // A session writes its record right after its server starts: one still empty is being written now.
        let Ok(session_id) = fs::read_to_string(&record)?.parse::<i32>() else {
            continue;
        };
        if is_running(session_id) {
            continue;
        }
        // The number may belong to another program by now: only a llama-server is ended.
        if program_of(server_id)? == "llama-server" {
            end_process(server_id);
        }
        fs::remove_file(&record)?;
    }
    Ok(())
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

/// Return the name of the program a process runs, or no name when there is no such process.
fn program_of(process_id: i32) -> AppResult<String> {
    let finished = Command::new("ps").args(["-p", &process_id.to_string(), "-o", "comm="]).output()?;
    let path = String::from_utf8_lossy(&finished.stdout).trim().to_string();
    match Path::new(&path).file_name() {
        Some(name) => Ok(name.to_string_lossy().to_string()),
        None => Ok(String::new()),
    }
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

/// Return an error when nothing takes a connection at the address of the RPC server within a few seconds.
fn check_it_answers(rpc_server: &str) -> AppResult<()> {
    let is_ip_and_port = match rpc_server.rsplit_once(':') {
        Some((ip, port)) => !ip.is_empty() && port.parse::<u16>().is_ok(),
        None => false,
    };
    if !is_ip_and_port {
        return Err(format!("an RPC server must be written as ip:port, but it is '{rpc_server}'").into());
    }
    let did_not_answer = |error: io::Error| format!("the RPC server {rpc_server} did not answer: {error}");
    let mut last_error = io::Error::other("the address was not found");
    for address in rpc_server.to_socket_addrs().map_err(did_not_answer)? {
        match TcpStream::connect_timeout(&address, Duration::from_secs(5)) {
            Ok(_) => return Ok(()),
            Err(error) => last_error = error,
        }
    }
    Err(did_not_answer(last_error).into())
}

/// Return an error when the address is not an RPC server that answers now.
fn check_it_speaks_rpc(program: &Path, rpc_server: &str, longest_wait: Duration) -> AppResult<()> {
    // llama-server lists the devices, the RPC server's among them, and ends. An RPC server answers one program at a
    // time: one that is busy, or anything that takes the connection and says nothing, would hold the load forever.
    let mut listing = Command::new(program)
        .args(["--rpc", rpc_server, "--list-devices"])
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    let Some(exit_status) = wait_at_most(&mut listing, longest_wait)? else {
        listing.kill()?;
        listing.wait()?;
        let problem = format!("the RPC server {rpc_server} accepted the connection but did not answer");
        return Err(format!("{problem}; it may be busy with another program").into());
    };
    if !exit_status.success() {
        return Err(format!("{rpc_server} did not answer as an RPC server").into());
    }
    Ok(())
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

/// Return the arguments that serve the model with every layer on the devices and the context fitted to them.
fn server_arguments(model_path: &Path, rpc_servers: &[String], port: u16) -> Vec<String> {
    let model_path = model_path.to_string_lossy().to_string();
    let mut arguments = vec!["--model".to_string(), model_path, "--port".to_string(), port.to_string()];
    for argument in [
        "--host 127.0.0.1",
        // A single conversation: more slots would split the context among conversations that never come.
        "--parallel 1",
        "--n-gpu-layers all",
        "--flash-attn on",
        // The context grows up to what the devices have free, leaving 512 MiB on each, and never below 4096 tokens.
        "--fit on",
        "--fit-target 512",
        "--fit-ctx 4096",
        // The server tells how far it read after each batch, and a stop is seen only then: 512 tokens instead of
        // 2048 make the stop take under a second while a long conversation is read, at the same speed.
        "--batch-size 512",
        // The context already keeps what was read of the conversation; a copy in memory would only take room.
        "--cache-ram 0",
        // The chat template of the .gguf writes the tools and reads the calls back, the same way for every model.
        "--jinja",
        // Every line of the log starts with its time and its level, E for an error: a failed load is told by them.
        "--log-timestamps",
        "--log-prefix",
        "--no-webui",
    ] {
        for word in argument.split(' ') {
            arguments.push(word.to_string());
        }
    }
    if !rpc_servers.is_empty() {
        arguments.extend(["--rpc".to_string(), rpc_servers.join(",")]);
        // Mapping the file makes this machine reserve all of it, including the layers that run on the RPC servers.
        arguments.extend(["--load-mode".to_string(), "none".to_string()]);
    }
    arguments
}

/// Start the server as a child process that writes to the log of the session, and record who started it.
pub(super) fn start_server(program: &Path, arguments: &[String], key: &str, folder: &Path) -> AppResult<LocalServer> {
    let session_id = id();
    let log_file = folder.join(format!("session-{session_id}.log"));
    let log = OpenOptions::new().append(true).create(true).open(&log_file)?;
    let log_start = log.metadata()?.len();
    let process = Command::new(program)
        .args(arguments)
        // The key goes in the environment, which other users of the machine cannot read, unlike the arguments.
        // Nothing else of this session's environment goes, the key of OpenRouter included.
        .env_clear()
        .env("LLAMA_API_KEY", key)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log)
        .spawn()?;
    let record = folder.join(format!("llama-server-{}.session", process.id()));
    let server = LocalServer { process, log_file, log_start, record };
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
    /// Ask the server every fifth of a second whether the model is loaded; an error when the server ends first.
    fn wait_until_ready(&mut self, client: &HttpClient) -> AppResult<()> {
        while self.process.try_wait()?.is_none() {
            // While the model loads the server answers 503 and, before that, nothing.
            if client.get("/health").is_ok_and(|answer| answer.status() == 200) {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(200));
        }
        let log = self.log()?;
        let what_happened = format!("llama-server ended before the model was loaded: {}", reason_in(&log));
        Err(format!("{what_happened} (the whole log is in {})", self.log_file.display()).into())
    }

    /// Return why the server cannot reply any more, or None while it still can.
    pub fn what_broke(&mut self) -> Option<String> {
        // On a Mac the server goes on running after this, and fails every reply that follows.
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
    /// End the server and wait for it, which frees what the model takes, here and on the RPC servers.
    fn drop(&mut self) {
        signal(self.process.id().cast_signed(), Signal::TERM);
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
