//! Replies in the chat completions format, which OpenRouter and llama-server share: one request, answered as a stream.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};

use serde_json::{Map, Value, json};

use crate::inference::http::{HttpClient, error_in_the_body};
use crate::inference::model::{Message, ModelError, Reply, THINKING_CLOSES, THINKING_OPENS, ToolCall};
use crate::stop::StopFlag;

/// What each server does its own way in the chat completions format.
pub trait ChatServer {
    /// Return the way to the server.
    fn client(&self) -> &HttpClient;

    /// Return what this server needs in a request besides the conversation, such as the model or the thinking.
    fn fields_of_this_server(&self) -> Map<String, Value>;

    /// Return the field of a chunk that carries the thinking.
    fn thinking_field(&self) -> &'static str;

    /// Return the error for what the server reported: ContextFull when the conversation does not fit.
    fn failure_from(&self, error: &Value) -> ModelError;

    /// Return the tokens in the context the server counted in this chunk, or None when it carries no count.
    fn tokens_counted_in(&self, chunk: &Value) -> Option<u64>;
}

/// A reply while its chunks arrive.
#[derive(Default)]
struct ReplyBeingRead {
    text: String,
    thinking_is_open: bool,
    /// The tool calls by their index in the reply, as their parts arrive.
    tool_calls: BTreeMap<u64, ToolCall>,
    finish_reason: Option<String>,
    tokens_counted: Option<u64>,
}

/// Send the conversation to the server, hand over each piece of text of the reply as it comes, and return it whole.
pub fn reply_from(
    server: &dyn ChatServer,
    messages: &[Message],
    tools: &[Value],
    stop_requested: &StopFlag,
    on_piece: &mut dyn FnMut(&str),
) -> Result<Reply, ModelError> {
    let request = request_for(server, messages, tools);
    let mut answer = server.client().post("/chat/completions", &request)?;
    if answer.status() != 200 {
        return Err(server.failure_from(&error_in_the_body(&mut answer)));
    }
    let mut reply = ReplyBeingRead::default();
    let stream = BufReader::new(answer.into_body().into_reader());
    let result = reply.read(server, stream, stop_requested, on_piece);
    reply.close_the_thinking(on_piece);
    match result {
        // The context filled after the reply started: the reply ends here, cut, with no error.
        Err(ModelError::ContextFull(_)) if !reply.text.is_empty() => reply.finish_reason = Some("length".to_string()),
        Err(error) => return Err(error),
        Ok(()) => {}
    }
    Ok(reply.ended())
}

/// Return the body of the request that asks the server for the reply to the conversation.
fn request_for(server: &dyn ChatServer, messages: &[Message], tools: &[Value]) -> Value {
    let mut messages_to_send = Vec::new();
    for message in messages {
        messages_to_send.push(message.as_a_model_reads_it());
    }
    let mut request = json!({"messages": messages_to_send, "stream": true});
    for (name, value) in server.fields_of_this_server() {
        request[name] = value;
    }
    // A server may refuse an empty list of tools, so a reply offered none sends no list.
    if !tools.is_empty() {
        request["tools"] = json!(tools);
    }
    request
}

/// Return what a line of a Server-Sent Events stream carries, or None for a line that is not data, such as a comment.
fn data_in(line: &str) -> Option<&str> {
    let data = line.strip_prefix("data:")?;
    Some(data.trim())
}

impl ReplyBeingRead {
    /// Read the stream up to the line that ends it, or to the first one that arrives after a stop.
    fn read(
        &mut self,
        server: &dyn ChatServer,
        stream: impl BufRead,
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), ModelError> {
        for line in stream.split(b'\n') {
            if stop_requested.was_asked() {
                return Ok(());
            }
            let line = line.map_err(|error| server.client().connection_failure(ureq::Error::Io(error)))?;
            let line = String::from_utf8_lossy(&line);
            let Some(data) = data_in(&line) else {
                continue;
            };
            if data == "[DONE]" {
                return Ok(());
            }
            let chunk: Value = serde_json::from_str(data)
                .map_err(|error| ModelError::Failed(format!("the server sent a chunk that is not JSON: {error}")))?;
            if !chunk["error"].is_null() {
                return Err(server.failure_from(&chunk["error"]));
            }
            self.add(server, &chunk, on_piece);
        }
        Ok(())
    }

    /// Add what a chunk brings: text, parts of tool calls, why the reply ended, the count of tokens.
    fn add(&mut self, server: &dyn ChatServer, chunk: &Value, on_piece: &mut dyn FnMut(&str)) {
        if let Some(tokens) = server.tokens_counted_in(chunk) {
            self.tokens_counted = Some(tokens);
        }
        // A chunk with no choice carries only the count of tokens, or how far the server has read.
        let choice = &chunk["choices"][0];
        if let Some(reason) = choice["finish_reason"].as_str() {
            self.finish_reason = Some(reason.to_string());
        }
        let delta = &choice["delta"];
        for part in delta["tool_calls"].as_array().into_iter().flatten() {
            self.add_to_a_tool_call(part);
        }
        let thinking = delta[server.thinking_field()].as_str().unwrap_or_default();
        if !thinking.is_empty() {
            self.open_the_thinking(on_piece);
            self.write(thinking, on_piece);
        }
        let answer = delta["content"].as_str().unwrap_or_default();
        if !answer.is_empty() {
            self.close_the_thinking(on_piece);
            self.write(answer, on_piece);
        }
    }

    /// Join the part to its tool call: the id and the name come once, and the arguments in pieces.
    fn add_to_a_tool_call(&mut self, part: &Value) {
        let index = part["index"].as_u64().unwrap_or_default();
        let call = self.tool_calls.entry(index).or_default();
        let function = &part["function"];
        if let Some(id) = part["id"].as_str().filter(|id| !id.is_empty()) {
            call.id = id.to_string();
        }
        if let Some(name) = function["name"].as_str().filter(|name| !name.is_empty()) {
            call.name = name.to_string();
        }
        call.arguments.push_str(function["arguments"].as_str().unwrap_or_default());
    }

    /// Write the tag that starts the thinking, unless it is already open.
    fn open_the_thinking(&mut self, on_piece: &mut dyn FnMut(&str)) {
        if !self.thinking_is_open {
            self.thinking_is_open = true;
            self.write(&format!("{THINKING_OPENS}\n"), on_piece);
        }
    }

    /// Write the tag that ends the thinking, when it is open.
    fn close_the_thinking(&mut self, on_piece: &mut dyn FnMut(&str)) {
        if self.thinking_is_open {
            self.thinking_is_open = false;
            self.write(&format!("\n{THINKING_CLOSES}\n\n"), on_piece);
        }
    }

    /// Add a piece to the text of the reply and hand it over.
    fn write(&mut self, piece: &str, on_piece: &mut dyn FnMut(&str)) {
        self.text.push_str(piece);
        on_piece(piece);
    }

    /// Return the reply as it ended.
    fn ended(self) -> Reply {
        let was_cut = self.finish_reason.as_deref() == Some("length");
        // A reply stopped or cut may end in the middle of the arguments of a call, which would run half written.
        let calls_are_whole = self.finish_reason.is_some() && !was_cut;
        let tool_calls = if calls_are_whole { self.tool_calls.into_values().collect() } else { Vec::new() };
        Reply { text: self.text, tool_calls, was_cut, tokens_counted: self.tokens_counted }
    }
}
