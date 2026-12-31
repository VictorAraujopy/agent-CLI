//! What the tests share: a model whose replies are written beforehand, and an HTTP server that answers as llama-server
//! does. No test reaches the internet, except to download the small model the first time.

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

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
    script: VecDeque<ScriptedReply>,
    limit: u64,
    pub conversations_received: Vec<Vec<Message>>,
    pub tools_received: Vec<Vec<Value>>,
}

impl ScriptedModel {
    /// Return a model that gives those replies, one after the other, with room for a million characters.
    pub fn with_script(script: Vec<ScriptedReply>) -> ScriptedModel {
        ScriptedModel {
            script: script.into(),
            limit: 1_000_000,
            conversations_received: Vec::new(),
            tools_received: Vec::new(),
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
    fn next_of_the_script(&mut self) -> ScriptedReply {
        if self.script.len() > 1 { self.script.pop_front().unwrap() } else { self.script[0].clone() }
    }
}

impl Model for ScriptedModel {
    /// Refuse a conversation that passes the limit, or hand over the pieces of the next reply.
    fn reply(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError> {
        self.conversations_received.push(messages.to_vec());
        self.tools_received.push(tools.to_vec());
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
    /// The address the answer sends whoever asked to, in a redirect.
    pub location: Option<String>,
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

/// A server on this machine that answers each request as a test wants.
pub struct FakeServer {
    pub port: u16,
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
        Answer { status, location: None, lines: vec![body.to_string()], pause: Duration::ZERO, drops: false }
    }

    /// Return an answer that sends whoever asked to that address.
    pub fn redirect(address: &str) -> Answer {
        Answer { location: Some(address.to_string()), ..Answer::refusal(302, &Value::Null) }
    }

    /// Return a stream that carries the chunks, and the mark that ends it.
    pub fn stream(chunks: &[Value]) -> Answer {
        let mut lines = Vec::new();
        for chunk in chunks {
            lines.push(format!("data: {chunk}\n\n"));
        }
        lines.push("data: [DONE]\n\n".to_string());
        Answer { lines, ..Answer::json(&Value::Null) }
    }
}

impl FakeServer {
    /// Start a server that gives the answers in order, and the last one to every request after it.
    pub fn giving(answers: Vec<Answer>) -> FakeServer {
        FakeServer::answering(move |index, _| answers[index.min(answers.len() - 1)].clone())
    }

    /// Start an embedding server whose tokens are characters. A turn that holds the words has that similarity to every
    /// message, and any other turn has none. A text that holds the words of the failure is refused.
    pub fn embedding(similarities: &[(&'static str, f64)], failure: Option<&'static str>) -> FakeServer {
        let similarities = similarities.to_vec();
        FakeServer::answering(move |_, request| {
            if request.what.contains("/tokenize") {
                let characters = request.body["content"].as_str().unwrap().chars();
                return Answer::json(&json!({"tokens": characters.map(u32::from).collect::<Vec<u32>>()}));
            }
            if request.what.contains("/props") {
                return Answer::json(&json!({"default_generation_settings": {"n_ctx": 4096}}));
            }
            let text = text_of_tokens(&request.body["input"]);
            if failure.is_some_and(|words| text.contains(words)) {
                return Answer::refusal(500, &json!({"error": {"message": "overloaded"}}));
            }
            let known = similarities.iter().find(|(words, _)| text.contains(words));
            let cosine = if text.starts_with("User: ") { known.map_or(0.0, |(_, cosine)| *cosine) } else { 1.0 };
            Answer::json(&json!([{"index": 0, "embedding": [[cosine, (1.0 - cosine * cosine).sqrt()]]}]))
        })
    }

    /// Start a server that gives each request, which comes with its place in the order, what the function returns.
    fn answering(answer_to: impl Fn(usize, &Received) -> Answer + Send + 'static) -> FakeServer {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = FakeServer { port, requests: Arc::default(), lines_sent: Arc::default() };
        let requests = server.requests.clone();
        let lines_sent = server.lines_sent.clone();
        thread::spawn(move || {
            for (index, connection) in listener.incoming().enumerate() {
                let mut connection = connection.unwrap();
                let request = request_in(&connection);
                requests.lock().unwrap().push(request.clone());
                let sent = send(&answer_to(index, &request), &mut connection);
                lines_sent.lock().unwrap().push(sent);
            }
        });
        server
    }

    /// Return every request received so far.
    pub fn requests(&self) -> Vec<Received> {
        self.requests.lock().unwrap().clone()
    }

    /// Return the body of the last request.
    pub fn last_body(&self) -> Value {
        self.requests().last().unwrap().body.clone()
    }

    /// Return the texts an embedding server was asked for the vectors of, in order.
    pub fn texts_embedded(&self) -> Vec<String> {
        let requests = self.requests().into_iter().filter(|request| request.what.contains("/embeddings"));
        requests.map(|request| text_of_tokens(&request.body["input"])).collect()
    }

    /// Wait for the first answer to end, and return how many of its lines were sent.
    pub fn lines_sent_of_the_first_answer(&self) -> usize {
        while self.lines_sent.lock().unwrap().is_empty() {
            thread::sleep(Duration::from_millis(5));
        }
        self.lines_sent.lock().unwrap()[0]
    }
}

/// Return the text whose characters are those tokens.
fn text_of_tokens(tokens: &Value) -> String {
    let tokens = tokens.as_array().unwrap().iter();
    tokens.map(|token| char::from_u32(token.as_u64().unwrap() as u32).unwrap()).collect()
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
    let mut head = format!("HTTP/1.1 {} -\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n", answer.status);
    if let Some(address) = &answer.location {
        head.push_str(&format!("Location: {address}\r\n"));
    }
    connection.write_all(format!("{head}\r\n").as_bytes()).unwrap();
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
    let _only_one_test_downloads = ONE_AT_A_TIME.lock().unwrap();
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
