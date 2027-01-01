//! Tests for the loading: the arguments of llama-server, its start and stop, and the servers left behind.

use std::os::unix::fs::symlink;

use serde_json::{Value, json};
use tempfile::TempDir;

use super::*;
use crate::testing::{Answer, FakeServer, small_model_file};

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
    fn problem(&self, model: &Path) -> String {
        load_model_with(&self.program, &self.logs, model, Task::Generation).err().unwrap().to_string()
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

/// Both servers answer one request at a time, only on this machine. The one of the conversation gets every layer on the
/// GPU and the context that fits in it, and the one of the embeddings stays off the GPU.
#[test]
fn arguments_are_those_of_the_task() {
    let arguments = |task: Task| server_arguments(Path::new("a model.gguf"), task, 8080).join(" ");
    let of_any_task = "--model a model.gguf --port 8080 --host 127.0.0.1 --parallel 1 --cache-ram 0 --log-timestamps \
         --log-prefix --no-webui";
    let of_the_generation = "--n-gpu-layers all --flash-attn on --fit on --fit-target 3072 --fit-ctx 4096 \
         --batch-size 512 --jinja";
    assert_eq!(arguments(Task::Generation), format!("{of_any_task} {of_the_generation}"));
    let of_the_embedding = "--embeddings --device none --no-repack --ctx-size 512";
    assert_eq!(arguments(Task::Embedding), format!("{of_any_task} {of_the_embedding}"));
    assert_eq!(server_arguments(Path::new("a model.gguf"), Task::Embedding, 8080)[1], "a model.gguf");
}

/// A missing model fails the load before llama-server runs.
#[test]
fn model_is_looked_for_before_the_server_starts() {
    let fake = FakeLlama::running("touch it-ran; exit 1");
    let missing = fake.folder.path().join("missing.gguf");
    assert!(fake.problem(&missing).ends_with("missing.gguf does not exist"));
    assert!(!fake.folder.path().join("it-ran").exists());
}

/// The reason is the first error of this load, not of an earlier one of the session, or else the last line.
#[test]
fn load_that_fails_says_the_first_error_of_the_log() {
    let fake = FakeLlama::running(LOG_OF_A_LOAD_THAT_FAILED);
    let log = fake.logs.join(format!("session-{}-generation.log", id()));
    fs::write(&log, "0.00.010.000 E llama_model_load: an error of the model loaded before\n").unwrap();
    let problem = fake.problem(&fake.model);
    let cause = "llama-server ended before the model was loaded: gguf_init_from_reader: invalid magic characters";
    assert!(problem.starts_with(cause) && problem.ends_with(&format!("{})", log.display())), "{problem}");
    assert_eq!(fs::read_dir(&fake.logs).unwrap().count(), 1, "the record goes with the server");
    let fake = FakeLlama::running("echo loading; echo out of memory; exit 1");
    assert!(fake.problem(&fake.model).contains("loaded: out of memory (the whole log"));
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
        (start_server(&fake.program, &fake.logs, &fake.model, Task::Generation).unwrap(), fake)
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

/// The context is the one the server created, and not the one the model was trained with. An answer with none is an
/// error.
#[test]
fn context_is_the_one_the_server_created() {
    let context_told_by = |answer: &Value| {
        let server = FakeServer::giving(vec![Answer::json(answer)]);
        LocalServer::for_a_test(server.port).context_tokens().map_err(|error| error.to_string())
    };
    let answer = json!({"default_generation_settings": {"n_ctx": 4096}, "n_ctx_train": 8192});
    assert_eq!(context_told_by(&answer), Ok(4096));
    assert_eq!(context_told_by(&json!({})), Err("llama-server did not tell the size of the context".to_string()));
}

/// The key goes only in the environment, which holds nothing else of the session's.
#[test]
fn server_gets_its_key_only_through_its_environment() {
    let fake = FakeLlama::running("echo \"$@\" > arguments; /usr/bin/env > environment; exit 1");
    fake.problem(&fake.model);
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

/// A load ends the servers left behind before it starts its own, as they keep the memory it needs.
#[test]
fn servers_left_behind_are_ended_by_the_next_load() {
    let fake = FakeLlama::running("exit 1");
    let programs = fake.folder.path().join("of-another-session");
    fs::create_dir(&programs).unwrap();
    let left_behind = waiting_program_named(&programs, "llama-server");
    record(&fake.logs, left_behind, &ended_session());
    fake.problem(&fake.model);
    assert!(!is_running(left_behind));
}

/// Leaving without waiting asks to end both servers of the session, and nothing else. Their records stay, for the next
/// session to end a server that went on running.
#[test]
fn only_the_servers_of_the_session_are_asked_to_end() {
    let folder = tempfile::tempdir().unwrap();
    let logs = folder_of_the_servers_in(folder.path()).unwrap();
    let recorded = |place: &str, program: &str, session: &str| {
        let programs = folder.path().join(place);
        fs::create_dir(&programs).unwrap();
        let process_id = waiting_program_named(&programs, program);
        record(&logs, process_id, session);
        process_id
    };
    let this_session = id().to_string();
    let of_this_session = [recorded("a", "llama-server", &this_session), recorded("b", "llama-server", &this_session)];
    let others = [recorded("c", "llama-server", "1"), recorded("d", "another", &this_session)];
    ask_servers_of(id().cast_signed(), &logs).unwrap();
    let give_up_at = Instant::now() + Duration::from_secs(5);
    while of_this_session.iter().any(|server| is_running(*server)) {
        assert!(Instant::now() < give_up_at, "a server of the session goes on running");
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(records_in(&logs).unwrap().len(), 4);
    // Time enough for a signal sent to the others by mistake to end them.
    thread::sleep(Duration::from_millis(300));
    for process_id in others {
        assert!(is_running(process_id));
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
    let error = load_model_with(&real_llama_server(), &logs, &not_a_model, Task::Generation).err().unwrap().to_string();
    assert!(error.contains("invalid magic characters"), "{error}");
}

/// The real server answers only whoever has its key, and ends with its record when it is dropped.
#[test]
fn real_server_answers_only_with_its_key_and_ends_when_dropped() {
    let folder = tempfile::tempdir().unwrap();
    let logs = folder_of_the_servers_in(folder.path()).unwrap();
    let server = load_model_with(&real_llama_server(), &logs, &small_model_file(), Task::Generation).unwrap();
    assert!(server.client.get("/v1/models").is_ok());
    let without_the_key = HttpClient::new(port_of(&server), "wrong", Duration::from_secs(5));
    let refusal = without_the_key.get("/v1/models").err().unwrap().to_string();
    assert_eq!(refusal, "llama-server reported an error: Invalid API Key");
    let (server_id, record) = (server.process.id().cast_signed(), server.record.clone());
    assert_eq!(fs::read_to_string(&record).unwrap(), id().to_string());
    let dropped_at = Instant::now();
    drop(server);
    assert!(!is_running(server_id) && !record.exists());
    assert!(dropped_at.elapsed() < TIME_TO_END_A_SERVER / 2, "it was killed, and not asked to end");
}

/// Return the port in the arguments of the running server.
fn port_of(server: &LocalServer) -> u16 {
    let listed = Command::new("ps").args(["-p", &server.process.id().to_string(), "-o", "args="]).output().unwrap();
    let arguments = String::from_utf8(listed.stdout).unwrap();
    let (_, after) = arguments.split_once("--port ").unwrap();
    after.split_whitespace().next().unwrap().parse().unwrap()
}
