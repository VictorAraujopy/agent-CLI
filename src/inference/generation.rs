//! Generation with a local model: LocalModel, the Model served by the llama-server this session started.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::Mutex;
use serde_json::{Map, Value, json};

use crate::AppResult;
use crate::inference::chat_completions::{ChatServer, reply_from};
use crate::inference::http::{HttpClient, error_in_the_body, json_in};
use crate::inference::loader::{LocalServer, load_model};
use crate::inference::model::{Message, Model, ModelError, Reply};
use crate::stop::StopFlag;

/// A model running on this machine, and on the RPC servers when split, inside the session's llama-server.
pub struct LocalModel {
    client: HttpClient,
    /// The process that holds the model, until the model is closed.
    server: Mutex<Option<LocalServer>>,
    context_tokens: u64,
    thinking_is_on: AtomicBool,
}

/// Start llama-server with the .gguf file, alone or split with the RPC servers, and return the model it serves.
pub fn open_local_model(model_path: &Path, rpc_servers: &[String]) -> AppResult<LocalModel> {
    let (server, client) = load_model(model_path, rpc_servers)?;
    let context_tokens = context_tokens_of(&client)?;
    Ok(LocalModel { client, server: Mutex::new(Some(server)), context_tokens, thinking_is_on: AtomicBool::new(true) })
}

/// Ask the server the size of the context it created: fitted to the free memory, never above the trained one.
fn context_tokens_of(client: &HttpClient) -> AppResult<u64> {
    let mut answer = client.get("/props")?;
    if answer.status() != 200 {
        return Err(failure_reported(&error_in_the_body(&mut answer)).into());
    }
    match json_in(&mut answer)["default_generation_settings"]["n_ctx"].as_u64() {
        Some(tokens) => Ok(tokens),
        None => Err("llama-server did not tell the size of the context".into()),
    }
}

/// Return the error for what llama-server reported: ContextFull when the conversation does not fit.
fn failure_reported(error: &Value) -> ModelError {
    let message = error["message"].as_str().unwrap_or("no reason given");
    if error["type"] == "exceed_context_size_error" {
        return ModelError::ContextFull(message.to_string());
    }
    ModelError::Failed(format!("llama-server reported an error: {message}"))
}

impl LocalModel {
    /// Return the failure of a reply. When no other reply can come from this server, say why and what to do about it.
    fn explained(&self, failure: ModelError) -> ModelError {
        if matches!(failure, ModelError::ContextFull(_)) {
            return failure;
        }
        let what_broke = match self.server.lock().as_mut() {
            Some(server) => server.what_broke(),
            None => Some("the model is closed".to_string()),
        };
        match what_broke {
            Some(what_broke) => ModelError::Failed(format!("{what_broke}; open the model again with /model")),
            None => failure,
        }
    }
}

impl ChatServer for LocalModel {
    /// Return the way to the server.
    fn client(&self) -> &HttpClient {
        &self.client
    }

    /// Return what llama-server needs besides the conversation: the thinking switch, the count and the progress.
    fn fields_of_this_server(&self) -> Map<String, Value> {
        let mut fields = Map::new();
        // The chat template of the .gguf reads this switch; a template that has none ignores it.
        let enable_thinking = self.thinking_is_on.load(Ordering::SeqCst);
        fields.insert("chat_template_kwargs".to_string(), json!({"enable_thinking": enable_thinking}));
        // The count of tokens in every chunk, so that a reply stopped halfway is counted too.
        fields.insert("timings_per_token".to_string(), json!(true));
        // A chunk at every batch of a long conversation the server reads, so that a stop is seen meanwhile.
        fields.insert("return_progress".to_string(), json!(true));
        fields
    }

    /// Return the field of a chunk that carries the thinking.
    fn thinking_field(&self) -> &'static str {
        "reasoning_content"
    }

    /// Return the error for what llama-server reported: ContextFull when the conversation does not fit.
    fn failure_from(&self, error: &Value) -> ModelError {
        failure_reported(error)
    }

    /// Return the tokens in the context: the whole conversation while the server reads it, then the reply as well.
    fn tokens_counted_in(&self, chunk: &Value) -> Option<u64> {
        if let Some(tokens) = chunk["prompt_progress"]["total"].as_u64() {
            return Some(tokens);
        }
        let timings = &chunk["timings"];
        let read = timings["cache_n"].as_u64()? + timings["prompt_n"].as_u64()?;
        Some(read + timings["predicted_n"].as_u64()?)
    }
}

impl Model for LocalModel {
    /// Reply to the conversation, handing over each piece of text as llama-server streams it.
    fn reply(
        &self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError> {
        reply_from(self, messages, tools, stop_requested, on_piece).map_err(|failure| self.explained(failure))
    }

    /// Return how many tokens the conversation may take: the size of the model's context.
    fn context_limit(&self) -> u64 {
        self.context_tokens
    }

    /// Return the choices for the thinking of a local model: on or off, the switch a chat template has.
    fn thinking_options(&self) -> &'static [&'static str] {
        &["on", "off"]
    }

    /// Return whether the model may think before the replies that follow: on or off.
    fn thinking(&self) -> String {
        let is_on = self.thinking_is_on.load(Ordering::SeqCst);
        if is_on { "on".to_string() } else { "off".to_string() }
    }

    /// Choose whether the model thinks before the replies that follow: on or off.
    fn set_thinking(&self, option: &str) {
        self.thinking_is_on.store(option == "on", Ordering::SeqCst);
    }

    /// End the server, which frees the memory the model takes, on this machine and on the RPC servers.
    fn close(&self) {
        let server = self.server.lock().take();
        drop(server);
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::inference::loader::start_server;
    use crate::testing::{Answer, FakeServer, call, small_model_file};

    /// Return a local model whose requests go to the fake server, with a process of its own that only waits.
    fn model_at(server: &FakeServer) -> LocalModel {
        let folder = tempfile::tempdir().unwrap();
        let process = start_server(Path::new("/bin/sleep"), &["60".to_string()], "the-key", folder.path()).unwrap();
        LocalModel {
            client: HttpClient::to_this_machine("llama-server", &server.address, "the-key", Duration::from_secs(5)),
            server: Mutex::new(Some(process)),
            context_tokens: 4096,
            thinking_is_on: AtomicBool::new(true),
        }
    }

    /// Return the user's message as a conversation.
    fn conversation(text: &str) -> [Message; 1] {
        [Message::User(text.to_string())]
    }

    /// Return the reply to the text and its pieces, stopped once there are that many pieces.
    fn reply_stopped_at(model: &LocalModel, text: &str, most_pieces: usize) -> (Result<Reply, ModelError>, usize) {
        let stop_requested = StopFlag::default();
        let mut pieces = 0;
        let mut count = |_: &str| {
            pieces += 1;
            if pieces == most_pieces {
                stop_requested.ask();
            }
        };
        let reply = model.reply(&conversation(text), &[], &stop_requested, &mut count);
        (reply, pieces)
    }

    /// Return a chunk of llama-server with that delta and the count of tokens read and written.
    fn chunk(delta: Value, read: u64, written: u64) -> Value {
        let timings = json!({"cache_n": 5, "prompt_n": read - 5, "predicted_n": written});
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}], "timings": timings})
    }

    /// The request asks for the thinking, for the count in every chunk and for the progress of the reading.
    #[test]
    fn request_asks_for_the_thinking_the_count_and_the_progress() {
        let server = FakeServer::giving(vec![Answer::stream(&[])]);
        let model = model_at(&server);
        for (option, switch) in [("on", true), ("off", false)] {
            model.set_thinking(option);
            assert_eq!(model.thinking(), option);
            reply_stopped_at(&model, "Hi", 0).0.unwrap();
            let expected = json!({
                "messages": [{"role": "user", "content": "Hi"}], "stream": true,
                "chat_template_kwargs": {"enable_thinking": switch}, "timings_per_token": true, "return_progress": true,
            });
            assert_eq!(server.last_body(), expected);
        }
    }

    /// The thinking has its own field, the progress gives no piece, and the count holds question and answer.
    #[test]
    fn reply_is_read_as_llama_server_streams_it() {
        let mut progress = chunk(json!({"role": "assistant", "content": null}), 5, 0);
        progress["prompt_progress"] = json!({"total": 13, "cache": 5, "processed": 5});
        let part = |part: Value| chunk(json!({"tool_calls": [part]}), 13, 9);
        let mut last = chunk(json!({}), 13, 12);
        last["choices"][0]["finish_reason"] = json!("tool_calls");
        let answer = Answer::stream(&[
            progress.clone(),
            chunk(json!({"reasoning_content": "hm"}), 13, 1),
            chunk(json!({"content": "Hello"}), 13, 2),
            part(json!({"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": "{"}})),
            part(json!({"index": 0, "function": {"arguments": "\"path\":\"a\"}"}})),
            last,
        ]);
        let server = FakeServer::giving(vec![answer, Answer::stream(&[progress])]);
        let model = model_at(&server);
        let expected = Reply {
            text: "<think>\nhm\n</think>\n\nHello".to_string(),
            tool_calls: vec![call("c1", "read_file", json!({"path": "a"}))],
            was_cut: false,
            tokens_counted: Some(25),
        };
        assert_eq!(reply_stopped_at(&model, "Hi", 0).0.unwrap(), expected);
        // While the server reads the conversation the count is all of it, not only the part read so far.
        assert_eq!(reply_stopped_at(&model, "Hi", 0).0.unwrap().tokens_counted, Some(13));
    }

    /// A conversation too long is told apart from any other refusal, which carries what llama-server said.
    #[test]
    fn refusals_say_why() {
        let refusal = |kind: &str| Answer::refusal(400, &json!({"error": {"message": "why", "type": kind}}));
        let refused = |answer: Answer| reply_stopped_at(&model_at(&FakeServer::giving(vec![answer])), "Hi", 0).0;
        assert_eq!(refused(refusal("exceed_context_size_error")), Err(ModelError::ContextFull("why".to_string())));
        let other = ModelError::Failed("llama-server reported an error: why".to_string());
        assert_eq!(refused(refusal("invalid_request_error")), Err(other));
    }

    /// When the server cannot reply any more, the failure says what to do instead of what was reported. A conversation
    /// too long is still told as one, as it can be made smaller.
    #[test]
    fn failure_of_a_closed_model_says_to_open_it_again() {
        let expected = ModelError::Failed("the model is closed; open the model again with /model".to_string());
        let too_long = ModelError::ContextFull("why".to_string());
        for (kind, failure) in [("server_error", expected), ("exceed_context_size_error", too_long)] {
            let refusal = Answer::refusal(500, &json!({"error": {"message": "why", "type": kind}}));
            let server = FakeServer::giving(vec![refusal]);
            let model = model_at(&server);
            model.close();
            assert_eq!(reply_stopped_at(&model, "Hi", 0).0, Err(failure));
        }
    }

    /// The context is the one the server created, and a server that does not tell it is not used.
    #[test]
    fn context_is_asked_of_the_server() {
        let context_from = |answer: Answer| context_tokens_of(&model_at(&FakeServer::giving(vec![answer])).client);
        let properties = json!({"default_generation_settings": {"n_ctx": 2048}});
        assert_eq!(context_from(Answer::json(&properties)).unwrap(), 2048);
        assert!(context_from(Answer::json(&json!({}))).is_err());
        assert!(context_from(Answer::refusal(500, &json!({}))).unwrap_err().to_string().contains("HTTP 500"));
    }

    /// The real llama-server with the small model: the context, a reply, a stop, and a conversation too long.
    #[test]
    fn real_model_replies_stops_and_refuses_what_does_not_fit() {
        let model = open_local_model(&small_model_file(), &[]).unwrap();
        assert_eq!(model.context_limit(), 2048, "the context it was trained with");
        let (reply, pieces) = reply_stopped_at(&model, "Once upon a time", 5);
        let counted_at_the_fifth = reply.unwrap().tokens_counted.unwrap();
        assert_eq!(pieces, 5);
        let stopped_at = Instant::now();
        let (reply, pieces) = reply_stopped_at(&model, "Once upon a time", 40);
        let reply = reply.unwrap();
        assert!(stopped_at.elapsed() < Duration::from_secs(5), "the server went on writing after the stop");
        assert!(!reply.text.is_empty() && !reply.was_cut && pieces == 40);
        assert!(reply.tokens_counted.unwrap() > counted_at_the_fifth);
        let (refused, pieces) = reply_stopped_at(&model, &"Once upon a time ".repeat(2000), 0);
        assert!(matches!(refused, Err(ModelError::ContextFull(_))), "{refused:?}");
        assert_eq!(pieces, 0);
        assert!(!reply_stopped_at(&model, "Hi", 3).0.unwrap().text.is_empty());
        model.close();
        assert!(reply_stopped_at(&model, "Hi", 3).0.is_err());
    }
}
