//! Generation: LocalModel, the model of a .gguf file, which replies through the llama-server that holds it.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::AppResult;
use crate::inference::chat_completions::reply_to;
use crate::inference::loader::{LocalServer, Task, load_model};
use crate::inference::model::{Message, Model, ModelError, Reply};
use crate::stop::StopFlag;

/// The model of the conversation. Dropping it ends its server, which frees the memory it takes.
pub struct LocalModel {
    model_path: PathBuf,
    /// The server that holds the model. None until it is loaded, and after a load that failed.
    server: Option<LocalServer>,
    context_tokens: u64,
    pub thinking_is_on: bool,
}

impl LocalModel {
    /// Return the model of that .gguf file, which can think and is not loaded yet.
    pub fn new(model_path: &Path) -> LocalModel {
        LocalModel { model_path: model_path.to_path_buf(), server: None, context_tokens: 0, thinking_is_on: true }
    }

    /// Return the name of the model, which is the one of its file.
    pub fn name(&self) -> String {
        self.model_path.file_stem().unwrap_or_default().display().to_string()
    }

    /// Start the server that holds the model. One already running ends first, as the memory may not hold two.
    pub fn load(&mut self) -> AppResult<()> {
        self.server = None;
        let server = load_model(&self.model_path, Task::Generation)?;
        self.context_tokens = server.context_tokens()?;
        self.server = Some(server);
        Ok(())
    }

    /// Return the request for the reply to the conversation, where the model may ask for the tools.
    fn request_for(&self, messages: &[Message], tools: &[Value]) -> Value {
        let mut messages_to_send = Vec::new();
        for message in messages {
            messages_to_send.push(message.as_a_model_reads_it());
        }
        json!({
            "messages": messages_to_send,
            "tools": tools,
            "stream": true,
            // The chat template of the .gguf reads this switch; a template that has none ignores it.
            "chat_template_kwargs": {"enable_thinking": self.thinking_is_on},
            // The count of tokens in every chunk, so that a reply stopped halfway is counted too.
            "timings_per_token": true,
            // A chunk at every batch of a long conversation the server reads, so that a stop is seen meanwhile.
            "return_progress": true,
        })
    }

    /// Return the failure of a reply. When no other reply can come from this server, say why and what to do about it.
    fn explained(&mut self, failure: ModelError) -> ModelError {
        if matches!(failure, ModelError::ContextFull(_)) {
            return failure;
        }
        match self.server.as_mut().and_then(LocalServer::what_broke) {
            Some(what_broke) => ModelError::Failed(format!("{what_broke}; load the model again with /reload")),
            None => failure,
        }
    }
}

impl Model for LocalModel {
    /// Reply to the conversation, handing over each piece of text as llama-server streams it.
    fn reply(
        &mut self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError> {
        let Some(server) = &self.server else {
            return Err(ModelError::Failed("the model is not loaded: load it with /reload".to_string()));
        };
        let request = self.request_for(messages, tools);
        reply_to(&server.client, &request, stop_requested, on_piece).map_err(|failure| self.explained(failure))
    }

    /// Return the size of the context the model got when it was loaded last.
    fn context_limit(&self) -> u64 {
        self.context_tokens
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::testing::{Answer, FakeServer, small_model_file};

    /// Return a model that is loaded, whose requests go to the fake server.
    fn model_at(server: &FakeServer) -> LocalModel {
        let mut model = LocalModel::new(Path::new("folder/a-model.gguf"));
        model.server = Some(LocalServer::for_a_test(server.port));
        model
    }

    /// Return the reply to the text and how many pieces it came in, stopped once there are that many.
    fn reply_stopped_at(model: &mut LocalModel, text: &str, most_pieces: usize) -> (Result<Reply, ModelError>, usize) {
        let stop_requested = StopFlag::default();
        let mut pieces = 0;
        let mut count = |_: &str| {
            pieces += 1;
            if pieces == most_pieces {
                stop_requested.ask();
            }
        };
        let reply = model.reply(&[Message::User(text.to_string())], &[], &stop_requested, &mut count);
        (reply, pieces)
    }

    /// The request carries the conversation, the tools and the thinking, and asks for the count and the progress.
    #[test]
    fn request_carries_the_conversation_the_tools_and_the_thinking() {
        let server = FakeServer::giving(vec![Answer::stream(&[])]);
        let mut model = model_at(&server);
        let messages = [Message::System("Be brief.".to_string()), Message::User("Hi".to_string())];
        for thinking_is_on in [true, false] {
            model.thinking_is_on = thinking_is_on;
            model.reply(&messages, &[json!({"type": "function"})], &StopFlag::default(), &mut |_| {}).unwrap();
            let expected = json!({
                "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
                "tools": [{"type": "function"}], "stream": true,
                "chat_template_kwargs": {"enable_thinking": thinking_is_on},
                "timings_per_token": true, "return_progress": true,
            });
            assert_eq!(server.last_body(), expected);
        }
        let request = server.requests().remove(0);
        assert_eq!(request.what, "POST /chat/completions HTTP/1.1");
        assert!(request.headers.contains(&"authorization: Bearer the-key".to_string()), "{:?}", request.headers);
    }

    /// When the server cannot reply any more, the failure says what to do instead of what was reported. A conversation
    /// too long is still told as one, as it can be made smaller.
    #[test]
    fn failure_of_a_server_that_ended_says_to_load_the_model_again() {
        for (kind, failure) in [
            ("server_error", "llama-server ended by itself (its log is in the-log); load the model again with /reload"),
            ("exceed_context_size_error", "why"),
        ] {
            let refusal = Answer::refusal(500, &json!({"error": {"message": "why", "type": kind}}));
            let mut model = model_at(&FakeServer::giving(vec![refusal]));
            model.server.as_mut().unwrap().end_for_a_test();
            assert_eq!(reply_stopped_at(&mut model, "Hi", 0).0.unwrap_err().to_string(), failure);
        }
    }

    /// A model whose load failed holds no server, says how to load it, and keeps the context for the cut of the turns.
    #[test]
    fn load_that_fails_ends_the_server_there_was() {
        let mut model = model_at(&FakeServer::giving(vec![Answer::stream(&[])]));
        model.context_tokens = 4096;
        assert_eq!(model.load().unwrap_err().to_string(), "the model file folder/a-model.gguf does not exist");
        assert!(model.server.is_none());
        let failure = reply_stopped_at(&mut model, "Hi", 0).0.unwrap_err().to_string();
        assert_eq!((failure.as_str(), model.context_limit()), ("the model is not loaded: load it with /reload", 4096));
    }

    /// The real llama-server with the small model: the context, a reply, a stop, a conversation too long, and the same
    /// model loaded again.
    #[test]
    fn real_model_replies_stops_and_refuses_what_does_not_fit() {
        let mut model = LocalModel::new(&small_model_file());
        model.load().unwrap();
        assert_eq!((model.name().as_str(), model.context_limit()), ("stories260K-f32", 2048));
        let (reply, pieces) = reply_stopped_at(&mut model, "Once upon a time", 5);
        let counted_at_the_fifth = reply.unwrap().tokens_counted.unwrap();
        assert_eq!(pieces, 5);
        let stopped_at = Instant::now();
        let (reply, pieces) = reply_stopped_at(&mut model, "Once upon a time", 40);
        let reply = reply.unwrap();
        assert!(stopped_at.elapsed() < Duration::from_secs(5), "the server went on writing after the stop");
        assert!(!reply.text.is_empty() && !reply.was_cut && pieces == 40);
        assert!(reply.tokens_counted.unwrap() > counted_at_the_fifth);
        let (refused, pieces) = reply_stopped_at(&mut model, &"Once upon a time ".repeat(2000), 0);
        assert!(matches!(refused, Err(ModelError::ContextFull(_))), "{refused:?}");
        assert_eq!(pieces, 0);
        model.server.as_mut().unwrap().end_for_a_test();
        assert!(reply_stopped_at(&mut model, "Hi", 3).0.is_err());
        model.load().unwrap();
        assert!(!reply_stopped_at(&mut model, "Hi", 3).0.unwrap().text.is_empty());
    }
}
