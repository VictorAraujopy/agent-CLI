//! Tests for the loading: the arguments of llama-server, its start and stop, and the servers left behind.

use std::io::Write;
use std::os::unix::fs::symlink;

use tempfile::TempDir;

use super::*;
use crate::testing::small_model_file;

/// What the real llama-server writes when the file is not a model: the cause first, then the errors it caused.
const LOG_OF_A_LOAD_THAT_FAILED: &str = "echo '0.00.000.064 I srv  llama_server: initializing ...'
echo '0.00.054.590 E gguf_init_from_reader: invalid magic characters, expected GGUF'
echo '0.00.054.704 E llama_model_load: error loading model'
exit 1";

/// A folder with a llama-server that runs a script, the folder of its logs, and an empty model it never reads.
struct FakeLlama {
    folder: TempDir,
    program: PathBuf,
    logs: PathBuf,
    model: PathBuf,
}

impl FakeLlama {
    /// Write the script as the llama-server of a new folder.
    fn running(script: &str) -> FakeLlama {
        let folder = tempfile::tempdir().unwrap();
        let program = folder.path().join("llama-server");
        fs::write(&program, format!("#!/bin/sh\ncd '{}'\n{script}\n", folder.path().display())).unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        let model = folder.path().join("model.gguf");
        fs::write(&model, "").unwrap();
        FakeLlama { logs: folder_of_the_servers_in(folder.path()).unwrap(), folder, program, model }
    }

    /// Return why the load fails.
    fn problem(&self, model: &Path, rpc_servers: &[String]) -> String {
        load_model_with(&self.program, &self.logs, model, rpc_servers).err().unwrap().to_string()
    }
}

/// Return the real llama-server, which these tests need installed.
fn real_llama_server() -> PathBuf {
    llama_server_in(&env::var_os("PATH").unwrap()).unwrap()
}

/// Return the number of a process that already ended, as the session that started a server left behind.
fn ended_session() -> String {
    let mut session = Command::new("true").spawn().unwrap();
    session.wait().unwrap();
    session.id().to_string()
}

/// Start a process with that name that only waits, and a thread that collects it as soon as it ends.
fn waiting_program_named(folder: &Path, name: &str) -> i32 {
    let program = folder.join(name);
    symlink("/bin/sleep", &program).unwrap();
    let mut process = Command::new(program).arg("60").spawn().unwrap();
    let process_id = process.id().cast_signed();
    thread::spawn(move || process.wait());
    process_id
}

/// Record that the session started the server, and return the record.
fn record(logs: &Path, server_id: i32, session_id: &str) -> PathBuf {
    let record = logs.join(format!("llama-server-{server_id}.session"));
    fs::write(&record, session_id).unwrap();
    record
}

/// Only a program on the PATH that can run is the llama-server, and the error says what to install.
#[test]
fn llama_server_is_looked_for_on_the_path() {
    let fake = FakeLlama::running("exit 1");
    let elsewhere = tempfile::tempdir().unwrap();
    fs::write(elsewhere.path().join("llama-server"), "not a program").unwrap();
    let path = env::join_paths([elsewhere.path(), fake.folder.path()]).unwrap();
    assert_eq!(llama_server_in(&path).unwrap(), fake.program);
    let error = llama_server_in(elsewhere.path().as_os_str()).unwrap_err().to_string();
    assert!(error.contains("install llama.cpp"), "{error}");
}

/// One slot, every layer on the GPU, the context fitted to the free memory, tools, no web page, only this machine.
#[test]
fn arguments_serve_the_model_alone_or_split() {
    let alone = "--model model.gguf --port 8080 --host 127.0.0.1 --parallel 1 --n-gpu-layers all --flash-attn on \
         --fit on --fit-target 512 --fit-ctx 4096 --batch-size 512 --cache-ram 0 --jinja --log-timestamps \
         --log-prefix --no-webui";
    assert_eq!(server_arguments(Path::new("model.gguf"), &[], 8080).join(" "), alone);
    let rpc_servers = ["10.0.0.2:50052".to_string(), "10.0.0.3:50052".to_string()];
    let split = server_arguments(Path::new("a model.gguf"), &rpc_servers, 8080);
    assert_eq!(split[1], "a model.gguf");
    assert_eq!(split[split.len() - 4..], ["--rpc", "10.0.0.2:50052,10.0.0.3:50052", "--load-mode", "none"]);
}

/// A missing model or an RPC server that does not answer fails the load before llama-server runs.
#[test]
fn load_is_checked_before_the_server_starts() {
    let fake = FakeLlama::running("touch it-ran; exit 1");
    let missing = fake.folder.path().join("missing.gguf");
    assert!(fake.problem(&missing, &[]).ends_with("missing.gguf does not exist"));
    let closed = format!("127.0.0.1:{}", free_port().unwrap());
    let did_not_answer = format!("the RPC server {closed} did not answer: ");
    assert!(fake.problem(&fake.model, &[closed]).starts_with(&did_not_answer));
    let problem = fake.problem(&fake.model, &["10.0.0.2".to_string()]);
    assert_eq!(problem, "an RPC server must be written as ip:port, but it is '10.0.0.2'");
    assert!(!fake.folder.path().join("it-ran").exists());
}

/// The real llama-server waits forever on an address that says nothing: the check gives up, and names it.
#[test]
fn address_that_is_no_rpc_server_is_named() {
    let silent = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = silent.local_addr().unwrap().to_string();
    let a_second = Duration::from_secs(1);
    let error = check_it_speaks_rpc(&real_llama_server(), &address, a_second).unwrap_err().to_string();
    assert!(error.starts_with(&format!("the RPC server {address} accepted the connection but did not answer")));

    let talkative = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = talkative.local_addr().unwrap().to_string();
    thread::spawn(move || {
        for connection in talkative.incoming() {
            // The other side hangs up as soon as it sees that this is not RPC.
            let _ = connection.unwrap().write_all(&b"HTTP/1.1 400 Bad Request\r\n\r\n".repeat(4));
        }
    });
    let error = check_it_speaks_rpc(&real_llama_server(), &address, Duration::from_secs(15)).unwrap_err();
    assert_eq!(error.to_string(), format!("{address} did not answer as an RPC server"));
}

/// The reason is the first error of this load, not of an earlier one of the session, or else the last line.
#[test]
fn load_that_fails_says_the_first_error_of_the_log() {
    let fake = FakeLlama::running(LOG_OF_A_LOAD_THAT_FAILED);
    let log = fake.logs.join(format!("session-{}.log", id()));
    fs::write(&log, "0.00.010.000 E llama_model_load: an error of the model loaded before\n").unwrap();
    let problem = fake.problem(&fake.model, &[]);
    let cause = "llama-server ended before the model was loaded: gguf_init_from_reader: invalid magic characters";
    assert!(problem.starts_with(cause) && problem.ends_with(&format!("{})", log.display())), "{problem}");
    assert_eq!(fs::read_dir(&fake.logs).unwrap().count(), 1, "the record goes with the server");
    let fake = FakeLlama::running("echo loading; echo out of memory; exit 1");
    assert!(fake.problem(&fake.model, &[]).contains("loaded: out of memory (the whole log"));
}

/// Return why the server broke, waiting at most that long for it to break.
fn why_it_breaks(server: &mut LocalServer, longest_wait: Duration) -> Option<String> {
    let give_up_at = Instant::now() + longest_wait;
    while server.what_broke().is_none() && Instant::now() < give_up_at {
        thread::sleep(Duration::from_millis(20));
    }
    server.what_broke()
}

/// A server that ended cannot reply any more, and neither can one whose GPU ran out of memory, which goes on running.
#[test]
fn server_that_broke_says_why() {
    let start = |script: &str| {
        let fake = FakeLlama::running(script);
        (start_server(&fake.program, &[], "the-key", &fake.logs).unwrap(), fake)
    };
    let (mut waiting, _fake) = start("echo ready; exec /bin/sleep 60");
    assert_eq!(why_it_breaks(&mut waiting, Duration::from_millis(300)), None);
    let full_memory =
        "7.40.871.082 E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)";
    let (mut with_no_memory, _fake) = start(&format!("echo '{full_memory}'; exec /bin/sleep 60"));
    let reason = why_it_breaks(&mut with_no_memory, Duration::from_secs(5)).unwrap();
    assert_eq!(reason, "the GPU ran out of memory (close what else is using it)");
    let (mut ended, _fake) = start("exit 1");
    let reason = why_it_breaks(&mut ended, Duration::from_secs(5)).unwrap();
    assert_eq!(reason, format!("llama-server ended by itself (its log is in {})", ended.log_file.display()));
}

/// The key goes only in the environment, which holds nothing else of the session's.
#[test]
fn server_gets_its_key_only_through_its_environment() {
    let fake = FakeLlama::running("echo \"$@\" > arguments; /usr/bin/env > environment; exit 1");
    fake.problem(&fake.model, &[]);
    let environment = fs::read_to_string(fake.folder.path().join("environment")).unwrap();
    let mut key = "";
    for variable in environment.lines() {
        let (name, value) = variable.split_once('=').unwrap();
        // The shell that runs the fake server adds the others by itself.
        assert!(["LLAMA_API_KEY", "PWD", "OLDPWD", "SHLVL", "_"].contains(&name), "{name} reached the server");
        if name == "LLAMA_API_KEY" {
            key = value;
        }
    }
    assert_eq!(key.len(), 64);
    assert_ne!(random_key().unwrap(), random_key().unwrap());
    assert!(!fs::read_to_string(fake.folder.path().join("arguments")).unwrap().contains(key));
}

/// Only a llama-server whose session ended is ended; one in use, or whose record is being written, goes on.
#[test]
fn only_servers_of_ended_sessions_are_ended() {
    let folder = tempfile::tempdir().unwrap();
    let logs = folder_of_the_servers_in(folder.path()).unwrap();
    let programs = |name: &str| {
        let programs = folder.path().join(name);
        fs::create_dir(&programs).unwrap();
        programs
    };
    let left_behind = waiting_program_named(&programs("a"), "llama-server");
    let in_use = waiting_program_named(&programs("b"), "llama-server");
    let being_recorded = waiting_program_named(&programs("c"), "llama-server");
    let another_program = waiting_program_named(&programs("d"), "another");
    let record_left_behind = record(&logs, left_behind, &ended_session());
    let record_in_use = record(&logs, in_use, &id().to_string());
    let record_being_written = record(&logs, being_recorded, "");
    let record_of_another = record(&logs, another_program, &ended_session());
    end_servers_left_behind(&logs).unwrap();
    assert!(!is_running(left_behind) && !record_left_behind.exists());
    assert!(is_running(in_use) && record_in_use.exists());
    assert!(is_running(being_recorded) && record_being_written.exists());
    // The number belongs to another program by now: only the record goes.
    assert!(is_running(another_program) && !record_of_another.exists());
    for process_id in [in_use, being_recorded, another_program] {
        signal(process_id, Signal::KILL);
    }
}

/// The folder of the logs is only of this user: one open to others, or a link to another place, is refused.
#[test]
fn folder_of_the_servers_is_only_of_this_user() {
    let name = format!("agent-cli-{}", getuid().as_raw());
    let temporary = tempfile::tempdir().unwrap();
    let folder = folder_of_the_servers_in(temporary.path()).unwrap();
    assert_eq!(folder, temporary.path().join(&name));
    assert_eq!(fs::metadata(&folder).unwrap().mode() & 0o777, 0o700);
    assert!(folder_of_the_servers_in(temporary.path()).is_ok());
    fs::set_permissions(&folder, fs::Permissions::from_mode(0o777)).unwrap();
    let open_to_others = folder_of_the_servers_in(temporary.path()).unwrap_err().to_string();
    let other = tempfile::tempdir().unwrap();
    symlink(tempfile::tempdir().unwrap().keep(), other.path().join(&name)).unwrap();
    let link = folder_of_the_servers_in(other.path()).unwrap_err().to_string();
    for error in [open_to_others, link] {
        assert!(error.ends_with("must be a folder that only this user can open"), "{error}");
    }
}

/// The real llama-server says why a file is not a model.
#[test]
fn real_server_says_why_a_file_is_not_a_model() {
    let folder = tempfile::tempdir().unwrap();
    let logs = folder_of_the_servers_in(folder.path()).unwrap();
    let not_a_model = folder.path().join("not-a-model.gguf");
    fs::write(&not_a_model, "this is not a model".repeat(200)).unwrap();
    let error = load_model_with(&real_llama_server(), &logs, &not_a_model, &[]).err().unwrap().to_string();
    assert!(error.contains("invalid magic characters"), "{error}");
}

/// The real server answers only whoever has its key, and ends with its record when it is dropped.
#[test]
fn real_server_answers_only_with_its_key_and_ends_when_dropped() {
    let folder = tempfile::tempdir().unwrap();
    let logs = folder_of_the_servers_in(folder.path()).unwrap();
    let (server, client) = load_model_with(&real_llama_server(), &logs, &small_model_file(), &[]).unwrap();
    assert_eq!(client.get("/v1/models").unwrap().status(), 200);
    let address = format!("http://127.0.0.1:{}", port_of(&server));
    let without_the_key = HttpClient::to_this_machine("llama-server", &address, "wrong", Duration::from_secs(5));
    assert_eq!(without_the_key.get("/v1/models").unwrap().status(), 401);
    let (server_id, record) = (server.process.id().cast_signed(), server.record.clone());
    assert_eq!(fs::read_to_string(&record).unwrap(), id().to_string());
    drop(server);
    assert!(!is_running(server_id) && !record.exists());
}

/// Return the port in the arguments of the running server.
fn port_of(server: &LocalServer) -> String {
    let listed = Command::new("ps").args(["-p", &server.process.id().to_string(), "-o", "args="]).output().unwrap();
    let arguments = String::from_utf8(listed.stdout).unwrap();
    let (_, after) = arguments.split_once("--port ").unwrap();
    after.split_whitespace().next().unwrap().to_string()
}
