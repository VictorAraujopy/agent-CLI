//! Replies in the chat completions format: one request to llama-server, answered as a stream.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};

use serde_json::Value;

use crate::inference::http::{HttpClient, connection_failure, failure_reported};
use crate::inference::model::{ModelError, Reply, THINKING_CLOSES, THINKING_OPENS, ToolCall};
use crate::stop::StopFlag;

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

/// Send the request to the server, hand over each piece of text of the reply as it comes, and return it whole.
pub fn reply_to(
    client: &HttpClient,
    request: &Value,
    stop_requested: &StopFlag,
    on_piece: &mut dyn FnMut(&str),
) -> Result<Reply, ModelError> {
    let answer = client.post("/chat/completions", request)?;
    let mut reply = ReplyBeingRead::default();
    let stream = BufReader::new(answer.into_body().into_reader());
    let result = reply.read(stream, stop_requested, on_piece);
    reply.close_the_thinking(on_piece);
    match result {
        // The context filled after the reply started: the reply ends here, cut, with no error.
        Err(ModelError::ContextFull(_)) if !reply.text.is_empty() => reply.finish_reason = Some("length".to_string()),
        Err(error) => return Err(error),
        Ok(()) => {}
    }
    Ok(reply.ended())
}

/// Return what a line of a Server-Sent Events stream carries, or None for a line that is not data, such as a comment.
fn data_in(line: &str) -> Option<&str> {
    let data = line.strip_prefix("data:")?;
    Some(data.trim())
}

/// Return the tokens in the context: the whole conversation while the server reads it, then the reply as well.
fn tokens_counted_in(chunk: &Value) -> Option<u64> {
    if let Some(tokens) = chunk["prompt_progress"]["total"].as_u64() {
        return Some(tokens);
    }
    let timings = &chunk["timings"];
    let read = timings["cache_n"].as_u64()? + timings["prompt_n"].as_u64()?;
    Some(read + timings["predicted_n"].as_u64()?)
}

impl ReplyBeingRead {
    /// Read the stream up to the line that ends it, or to the first one that arrives after a stop.
    fn read(
        &mut self,
        stream: impl BufRead,
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<(), ModelError> {
        for line in stream.split(b'\n') {
            if stop_requested.was_asked() {
                return Ok(());
            }
            let line = line.map_err(|error| connection_failure(ureq::Error::Io(error)))?;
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
                return Err(failure_reported(&chunk["error"]));
            }
            self.add(&chunk, on_piece);
        }
        Ok(())
    }

    /// Add what a chunk brings: text, parts of tool calls, why the reply ended, the count of tokens.
    fn add(&mut self, chunk: &Value, on_piece: &mut dyn FnMut(&str)) {
        if let Some(tokens) = tokens_counted_in(chunk) {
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
        let thinking = delta["reasoning_content"].as_str().unwrap_or_default();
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::*;
    use crate::testing::{Answer, FakeServer, call};

    /// Return a chunk with that delta, sent when the server had read 13 tokens and written that many.
    fn chunk(delta: Value, tokens_written: u64) -> Value {
        let timings = json!({"cache_n": 5, "prompt_n": 8, "predicted_n": tokens_written});
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}], "timings": timings})
    }

    /// Return the chunk that ends a reply of twelve tokens, with the reason.
    fn last_chunk(finish_reason: &str) -> Value {
        let mut last = chunk(json!({}), 12);
        last["choices"][0]["finish_reason"] = json!(finish_reason);
        last
    }

    /// Return the reply the server gives and the pieces it came in, with a stop at the first piece if asked.
    fn reply_from(server: &FakeServer, stops: bool) -> (Result<Reply, ModelError>, Vec<String>) {
        let client = HttpClient::new(server.port, "the-key", Duration::from_millis(500));
        let stop_requested = StopFlag::default();
        let mut pieces = Vec::new();
        let mut keep_piece = |piece: &str| {
            pieces.push(piece.to_string());
            if stops {
                stop_requested.ask();
            }
        };
        let reply = reply_to(&client, &json!({}), &stop_requested, &mut keep_piece);
        (reply, pieces)
    }

    /// Return the reply when the server gives that one answer.
    fn reply_when_given(answer: Answer) -> (Result<Reply, ModelError>, Vec<String>) {
        reply_from(&FakeServer::giving(vec![answer]), false)
    }

    /// The thinking comes first, between its tags, and the answer after; comments and empty texts give no piece.
    #[test]
    fn reply_is_handed_over_as_it_is_written() {
        let mut answer = Answer::stream(&[
            chunk(json!({"role": "assistant", "content": null}), 0),
            chunk(json!({"content": "", "reasoning_content": "A "}), 1),
            chunk(json!({"content": null, "reasoning_content": "greeting."}), 2),
            chunk(json!({"content": "Hel", "reasoning_content": null}), 3),
            chunk(json!({"content": "lo"}), 4),
            last_chunk("stop"),
        ]);
        answer.lines.insert(0, ": a comment\n\nevent: message\n".to_string());
        let (reply, pieces) = reply_when_given(answer);
        assert_eq!(pieces, ["<think>\n", "A ", "greeting.", "\n</think>\n\n", "Hel", "lo"]);
        let reply = reply.unwrap();
        assert_eq!((reply.text, reply.was_cut, reply.tokens_counted), (pieces.concat(), false, Some(25)));
    }

    /// While the server reads the conversation it sends no piece, and the count is all of it, not only the part read.
    #[test]
    fn progress_counts_the_whole_conversation() {
        let mut progress = chunk(json!({"role": "assistant", "content": null}), 0);
        progress["prompt_progress"] = json!({"total": 700, "cache": 5, "processed": 517});
        let (reply, pieces) = reply_when_given(Answer::stream(&[progress]));
        assert_eq!((reply.unwrap().tokens_counted, pieces.len()), (Some(700), 0));
    }

    /// A reply that ends while the model thinks still closes the tag, and one that ended by length was cut.
    #[test]
    fn reply_cut_while_thinking_closes_its_tag() {
        let thinking = chunk(json!({"reasoning_content": "hm"}), 1);
        let (reply, pieces) = reply_when_given(Answer::stream(&[thinking, last_chunk("length")]));
        assert_eq!(pieces, ["<think>\n", "hm", "\n</think>\n\n"]);
        assert!(reply.unwrap().was_cut);
    }

    /// Each call gets its id and name from its first part, and its arguments from all of them.
    #[test]
    fn tool_calls_are_joined_from_their_parts() {
        let part = |part: Value| chunk(json!({"tool_calls": [part]}), 9);
        let chunks = [
            part(json!({"index": 1, "id": "b", "function": {"name": "run_command", "arguments": "{}"}})),
            part(json!({"index": 0, "id": "a", "function": {"name": "read_file", "arguments": "{\"path\""}})),
            part(json!({"index": 0, "function": {"arguments": ":\"x\"}"}})),
        ];
        let calls_ended_by = |reason: &str| {
            let mut chunks = chunks.to_vec();
            chunks.push(last_chunk(reason));
            reply_when_given(Answer::stream(&chunks)).0.unwrap().tool_calls
        };
        let expected = [call("a", "read_file", json!({"path": "x"})), call("b", "run_command", json!({}))];
        assert_eq!(calls_ended_by("tool_calls"), expected);
        // The last call may be half written.
        assert_eq!(calls_ended_by("length"), []);
        assert_eq!(reply_when_given(Answer::stream(&chunks)).0.unwrap().tool_calls, []);
    }

    /// A stop ends the reply with no error, and closes the connection with most of it unread.
    #[test]
    fn stop_ends_the_reply_and_closes_the_connection() {
        let mut answer = Answer::stream(&vec![chunk(json!({"content": "word "}), 1); 200]);
        answer.pause = Duration::from_millis(5);
        let server = FakeServer::giving(vec![answer]);
        let (reply, pieces) = reply_from(&server, true);
        let expected = Reply { text: "word ".to_string(), tokens_counted: Some(14), ..Reply::default() };
        assert_eq!((reply.unwrap(), pieces.len()), (expected, 1));
        assert!(server.lines_sent_of_the_first_answer() < 100);
    }

    /// A refusal carries what llama-server said, or its status when its body says nothing.
    #[test]
    fn refusals_say_why() {
        let page = Answer { lines: vec!["<html>".to_string()], ..Answer::refusal(502, &Value::Null) };
        for (answer, reason) in [
            (Answer::refusal(401, &json!({"error": {"message": "No key"}})), "llama-server reported an error: No key"),
            (Answer::refusal(500, &json!({"error": {}})), "llama-server reported an error: no reason given"),
            (
                Answer::refusal(500, &json!({"error": "text"})),
                "llama-server answered with HTTP 500 Internal Server Error",
            ),
            (Answer::refusal(500, &json!(["text"])), "llama-server answered with HTTP 500 Internal Server Error"),
            (page, "llama-server answered with HTTP 502 Bad Gateway"),
        ] {
            assert_eq!(reply_when_given(answer).0, Err(ModelError::Failed(reason.to_string())));
        }
    }

    /// A conversation too long is told by the type of the error, refused or inside the stream.
    #[test]
    fn conversation_that_does_not_fit_is_told_apart() {
        let too_long = json!({"error": {"message": "Too long.", "type": "exceed_context_size_error"}});
        for answer in [Answer::refusal(400, &too_long), Answer::stream(std::slice::from_ref(&too_long))] {
            assert_eq!(reply_when_given(answer).0, Err(ModelError::ContextFull("Too long.".to_string())));
        }
        // Once a piece was written the conversation did fit: the reply ends there, cut.
        let (cut, _) = reply_when_given(Answer::stream(&[chunk(json!({"content": "Hel"}), 1), too_long]));
        let expected = Reply { text: "Hel".to_string(), was_cut: true, tokens_counted: Some(14), ..Reply::default() };
        assert_eq!(cut.unwrap(), expected);
    }

    /// A failure in the middle comes after the pieces: an error in place of a chunk, a connection lost, a silence.
    #[test]
    fn failure_halfway_comes_after_the_pieces_written() {
        let hello = chunk(json!({"content": "Hel"}), 1);
        let failed = Answer::stream(&[hello.clone(), json!({"error": {"message": "overloaded"}})]);
        let mut dropped = Answer::stream(std::slice::from_ref(&hello));
        dropped.lines.pop();
        dropped.drops = true;
        let mut silent = Answer::stream(&[hello]);
        silent.pause = Duration::from_millis(700);
        for (answer, reason) in [
            (failed, "llama-server reported an error: overloaded"),
            (dropped, "the connection to llama-server failed: "),
            (silent, "the connection to llama-server failed: timeout"),
        ] {
            let (reply, pieces) = reply_when_given(answer);
            assert_eq!(pieces, ["Hel"]);
            assert!(reply.unwrap_err().to_string().starts_with(reason));
        }
    }

    /// A request that never gets an answer says so, with the reason.
    #[test]
    fn connection_that_fails_says_why() {
        let nobody_listens = HttpClient::new(1, "the-key", Duration::from_millis(500));
        let error = nobody_listens.get("/props").err().unwrap().to_string();
        assert!(error.starts_with("the connection to llama-server failed: ") && error.contains("refused"), "{error}");
    }
}
