//! What the tests share: a model whose replies are written beforehand, and an HTTP server that never leaves this
//! machine. No test reaches the internet, except to download the small model the first time.

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::Mutex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::config::project_folder;
use crate::inference::model::{Message, Model, ModelError, Reply, ToolCall};
use crate::screen::background::Happening;
use crate::stop::StopFlag;

/// A reply written beforehand: its pieces, then the tools it asks for, or a failure in place of its end.
#[derive(Clone, Default)]
pub struct ScriptedReply {
    pub pieces: Vec<&'static str>,
    /// The user stops the reply right after this many pieces.
    pub user_stops_after: Option<usize>,
    pub tool_calls: Vec<ToolCall>,
    pub was_cut: bool,
    pub failure: Option<ModelError>,
}

/// A model for the tests: its tokens are characters, and it gives the replies of its script, the last one forever.
pub struct ScriptedModel {
    script: Mutex<VecDeque<ScriptedReply>>,
    limit: u64,
    pub conversations_received: Mutex<Vec<Vec<Message>>>,
    pub tools_received: Mutex<Vec<Vec<Value>>>,
    pub thinking: Mutex<String>,
    pub times_closed: Mutex<u32>,
}

impl ScriptedModel {
    /// Return a model that gives those replies, one after the other, with room for a million characters.
    pub fn with_script(script: Vec<ScriptedReply>) -> ScriptedModel {
        ScriptedModel {
            script: Mutex::new(script.into()),
            limit: 1_000_000,
            conversations_received: Mutex::new(Vec::new()),
            tools_received: Mutex::new(Vec::new()),
            thinking: Mutex::new("on".to_string()),
            times_closed: Mutex::new(0),
        }
    }

    /// Return a model that always replies with those pieces.
    pub fn saying(pieces: &[&'static str]) -> ScriptedModel {
        let pieces = pieces.to_vec();
        ScriptedModel::with_script(vec![ScriptedReply { pieces, ..ScriptedReply::default() }])
    }

    /// Return the model with a context of that many characters.
    pub fn with_limit(mut self, limit: u64) -> ScriptedModel {
        self.limit = limit;
        self
    }

    /// Return the reply that comes now; the last one of the script stays for the ones after it.
    fn next_of_the_script(&self) -> ScriptedReply {
        let mut script = self.script.lock();
        if script.len() > 1 { script.pop_front().unwrap() } else { script[0].clone() }
    }
}

impl Model for ScriptedModel {
    /// Refuse a conversation that passes the limit, or hand over the pieces of the next reply.
    fn reply(
        &self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError> {
        self.conversations_received.lock().push(messages.to_vec());
        self.tools_received.lock().push(tools.to_vec());
        let mut characters = 0;
        for message in messages {
            characters += message.characters() as u64;
        }
        if characters > self.limit {
            return Err(ModelError::ContextFull(format!("{characters} do not fit in {}", self.limit)));
        }
        let scripted = self.next_of_the_script();
        let mut text = String::new();
        for (index, piece) in scripted.pieces.iter().enumerate() {
            text.push_str(piece);
            on_piece(piece);
            if scripted.user_stops_after == Some(index + 1) {
                stop_requested.ask();
                let tokens_counted = Some(characters + text.chars().count() as u64);
                return Ok(Reply { text, tokens_counted, ..Reply::default() });
            }
        }
        if let Some(failure) = scripted.failure {
            return Err(failure);
        }
        Ok(Reply {
            tokens_counted: Some(characters + text.chars().count() as u64),
            text,
            tool_calls: scripted.tool_calls,
            was_cut: scripted.was_cut,
        })
    }

    /// Return the limit given when the model was made.
    fn context_limit(&self) -> u64 {
        self.limit
    }

    /// Return the choices of a model whose thinking is only turned on or off.
    fn thinking_options(&self) -> &'static [&'static str] {
        &["on", "off"]
    }

    /// Return the choice in use.
    fn thinking(&self) -> String {
        self.thinking.lock().clone()
    }

    /// Keep the choice, for the test to look at.
    fn set_thinking(&self, option: &str) {
        *self.thinking.lock() = option.to_string();
    }

    /// Remember that the model was closed.
    fn close(&self) {
        *self.times_closed.lock() += 1;
    }
}

/// Return in words all that main told a screen in no terminal until now.
pub fn told_to(happenings: &Receiver<Happening>) -> Vec<String> {
    happenings.try_iter().map(in_words).collect()
}

/// Start a user who gives that answer about every tool until the screen closes, and then returns in words what main
/// told it.
pub fn user_who_answers(happenings: Receiver<Happening>, allows: bool) -> JoinHandle<Vec<String>> {
    thread::spawn(move || {
        let mut told = Vec::new();
        for happening in happenings {
            match happening {
                Happening::PermissionNeeded(answer) => {
                    told.push("asked whether it may run".to_string());
                    answer.send(allows).unwrap();
                }
                Happening::SessionEnded => break,
                _ => told.push(in_words(happening)),
            }
        }
        told
    })
}

/// Return what main told the screen as a line of text.
fn in_words(happening: Happening) -> String {
    match happening {
        Happening::LoadingModel => "loading a model".to_string(),
        Happening::ModelLoaded { name, context_tokens } => format!("loaded {name} with {context_tokens} tokens"),
        Happening::SavedMessage(text) => format!("message {text}"),
        Happening::Piece(piece) => format!("piece {piece}"),
        Happening::ToolStarted(tool_use) => format!("started {} {}", tool_use.name, tool_use.summary),
        Happening::ToolEnded(result) => format!("ended {}: {}", result.ending.in_words(), result.summary),
        Happening::Resumed(conversation) => format!("resumed {}", conversation.title),
        Happening::Notice(text, tone) => format!("{tone:?}: {text}"),
        _ => panic!("no step of main tells this to a screen that only listens"),
    }
}

/// Return the messages of a turn that ran no tool: the user's question and the assistant's answer.
pub fn exchange(question: &str, answer: &str) -> Vec<Message> {
    let content = answer.to_string();
    vec![Message::User(question.to_string()), Message::Assistant { content, tool_calls: Vec::new() }]
}

/// Return a call of the tool with those arguments.
pub fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall { id: id.to_string(), name: name.to_string(), arguments: arguments.to_string() }
}

/// An answer the fake server gives: a status, and lines sent one at a time.
#[derive(Clone)]
pub struct Answer {
    pub status: u16,
    pub lines: Vec<String>,
    /// How long the server waits after each line.
    pub pause: Duration,
    /// Whether the connection drops after the lines, before the end of the answer.
    pub drops: bool,
}

/// A request the fake server received.
#[derive(Clone, Debug)]
pub struct Received {
    /// The first line, as in POST /chat/completions HTTP/1.1.
    pub what: String,
    pub headers: Vec<String>,
    pub body: Value,
}

/// A server on this machine that gives each request the next answer, and the last one to every request after it.
pub struct FakeServer {
    pub address: String,
    requests: Arc<Mutex<Vec<Received>>>,
    /// How many lines of each answer were sent before whoever asked closed the connection.
    lines_sent: Arc<Mutex<Vec<usize>>>,
}

impl Answer {
    /// Return an answer that goes well, with that JSON as its body.
    pub fn json(body: &Value) -> Answer {
        Answer::refusal(200, body)
    }

    /// Return an answer with that status and that JSON as its body.
    pub fn refusal(status: u16, body: &Value) -> Answer {
        Answer { status, lines: vec![body.to_string()], pause: Duration::ZERO, drops: false }
    }

    /// Return an answer with a vector for the message and one for each text after it, at those similarities to it.
    pub fn vectors(similarities: &[f64]) -> Answer {
        let mut items = vec![json!({"index": 0, "embedding": [1, 0]})];
        for (index, cosine) in similarities.iter().enumerate() {
            items.push(json!({"index": index + 1, "embedding": [cosine, (1.0 - cosine * cosine).sqrt()]}));
        }
        Answer::json(&json!({"data": items}))
    }

    /// Return a stream that carries the chunks, and the mark that ends it.
    pub fn stream(chunks: &[Value]) -> Answer {
        let mut lines = Vec::new();
        for chunk in chunks {
            lines.push(format!("data: {chunk}\n\n"));
        }
        lines.push("data: [DONE]\n\n".to_string());
        Answer { status: 200, lines, pause: Duration::ZERO, drops: false }
    }
}

impl FakeServer {
    /// Start a server that gives the answers in order.
    pub fn giving(answers: Vec<Answer>) -> FakeServer {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let server = FakeServer {
            address: format!("http://{}", listener.local_addr().unwrap()),
            requests: Arc::default(),
            lines_sent: Arc::default(),
        };
        let requests = server.requests.clone();
        let lines_sent = server.lines_sent.clone();
        thread::spawn(move || {
            for (index, connection) in listener.incoming().enumerate() {
                let mut connection = connection.unwrap();
                requests.lock().push(request_in(&connection));
                let sent = send(&answers[index.min(answers.len() - 1)], &mut connection);
                lines_sent.lock().push(sent);
            }
        });
        server
    }

    /// Return every request received so far.
    pub fn requests(&self) -> Vec<Received> {
        self.requests.lock().clone()
    }

    /// Return the body of the last request.
    pub fn last_body(&self) -> Value {
        self.requests().last().unwrap().body.clone()
    }

    /// Wait for the first answer to end, and return how many of its lines were sent.
    pub fn lines_sent_of_the_first_answer(&self) -> usize {
        while self.lines_sent.lock().is_empty() {
            thread::sleep(Duration::from_millis(5));
        }
        self.lines_sent.lock()[0]
    }
}

/// Read a request, whose body is as long as its headers say.
fn request_in(connection: &TcpStream) -> Received {
    let mut reader = BufReader::new(connection);
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        if line.trim().is_empty() {
            break;
        }
        lines.push(line.trim().to_string());
    }
    let length = lines.iter().find_map(|line| line.to_lowercase().strip_prefix("content-length: ")?.parse().ok());
    let mut body = vec![0; length.unwrap_or(0)];
    reader.read_exact(&mut body).unwrap();
    Received {
        what: if lines.is_empty() { String::new() } else { lines.remove(0) },
        headers: lines,
        body: serde_json::from_slice(&body).unwrap_or(Value::Null),
    }
}

/// Send the answer in chunks, one for each line, and return how many lines went before the connection was closed.
fn send(answer: &Answer, connection: &mut TcpStream) -> usize {
    let head = format!("HTTP/1.1 {} -\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n", answer.status);
    connection.write_all(head.as_bytes()).unwrap();
    for (sent, line) in answer.lines.iter().enumerate() {
        let chunk = format!("{:x}\r\n{line}\r\n", line.len());
        if connection.write_all(chunk.as_bytes()).is_err() {
            return sent;
        }
        thread::sleep(answer.pause);
    }
    if !answer.drops {
        // Whoever asked may have closed the connection already, which is what some tests look for.
        let _ = connection.write_all(b"0\r\n\r\n");
    }
    answer.lines.len()
}

/// Return the small model that the tests of llama-server load, downloading it when it is missing.
pub fn small_model_file() -> PathBuf {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _only_one_test_downloads = ONE_AT_A_TIME.lock();
    let file = project_folder().join("storage/models/stories260K-f32.gguf");
    if !file.exists() {
        let address = "https://huggingface.co/ggml-org/test-model-stories260K/resolve/\
             479896ec924af6d40fd419ab8f4d1eb2101de00d/stories260K-f32.gguf";
        let model = ureq::get(address).call().unwrap().body_mut().read_to_vec().unwrap();
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, model).unwrap();
    }
    let sum = Sha256::digest(fs::read(&file).unwrap());
    let expected = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d";
    assert_eq!(format!("{sum:x}"), expected, "{} is not the small model", file.display());
    file
}
