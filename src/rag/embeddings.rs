//! The embedding model: turns texts into vectors, in a llama-server of its own.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::AppResult;
use crate::inference::http::json_in;
use crate::inference::loader::{LocalServer, Task, load_model};

/// A model that turns a text into a vector: texts of close meaning get vectors of close direction. Dropping it ends
/// its server.
pub struct EmbeddingModel {
    model_path: PathBuf,
    /// The server that holds the model. None until the first text comes, and after the server broke.
    server: Option<LocalServer>,
}

impl EmbeddingModel {
    /// Return the model of that .gguf file, which is only loaded when the first text comes.
    pub fn new(model_path: &Path) -> EmbeddingModel {
        EmbeddingModel { model_path: model_path.to_path_buf(), server: None }
    }

    /// Return a model that is loaded, whose requests go to that port.
    #[cfg(test)]
    pub fn for_a_test(port: u16) -> EmbeddingModel {
        EmbeddingModel { model_path: PathBuf::from("a-model.gguf"), server: Some(LocalServer::for_a_test(port)) }
    }

    /// Return the name of the model, which is the one of its file.
    pub fn name(&self) -> String {
        self.model_path.file_stem().unwrap_or_default().display().to_string()
    }

    /// Return the vector of the text, loading the model if it is not loaded.
    pub fn vector_of(&mut self, text: &str) -> AppResult<Vec<f32>> {
        let server = match &mut self.server {
            Some(server) => server,
            None => self.server.insert(load_model(&self.model_path, Task::Embedding)?),
        };
        let vector = vector_from(server, text);
        if vector.is_err()
            && let Some(what_broke) = server.what_broke()
        {
            // The next text starts another server.
            self.server = None;
            return Err(what_broke.into());
        }
        vector
    }
}

/// Ask the server for the vector of the text, or of its start when the model does not read all of it.
fn vector_from(server: &LocalServer, text: &str) -> AppResult<Vec<f32>> {
    let tokens = tokens_that_fit(server, text)?;
    let mut answer = server.client.post("/embeddings", &json!({"input": tokens}))?;
    let body = json_in(&mut answer);
    // A model that was not made for this gives a vector for each token, and none for the whole text.
    let Some([vector]) = body[0]["embedding"].as_array().map(Vec::as_slice) else {
        return Err("the model of AGENT_CLI_EMBEDDING_MODEL_PATH is not an embedding model".into());
    };
    let mut numbers = Vec::new();
    for number in vector.as_array().into_iter().flatten() {
        numbers.push(number.as_f64().unwrap_or_default() as f32);
    }
    Ok(numbers)
}

/// Return the tokens of the text, without those in the middle that the context of the model has no room for. The last
/// one always stays: it marks the end of the text, and some models take the vector from it.
fn tokens_that_fit(server: &LocalServer, text: &str) -> AppResult<Vec<Value>> {
    let request = json!({"content": text, "add_special": true, "parse_special": false});
    let mut answer = server.client.post("/tokenize", &request)?;
    let mut tokens = json_in(&mut answer)["tokens"].as_array().cloned().unwrap_or_default();
    // The server refuses a text that takes the whole context.
    let most_tokens = server.context_tokens()? as usize - 1;
    if tokens.len() > most_tokens {
        let last_token = tokens.len() - 1;
        tokens.drain(most_tokens - 1..last_token);
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::process::id;

    use super::*;
    use crate::inference::loader::{llama_server_in, load_model_with};
    use crate::testing::{Answer, FakeServer, small_model_file};

    /// Return the vector of a text that the server reads as those tokens, with room for that many of them.
    fn vector_of(text: &str, tokens: &Value, room: u64, answer: Answer) -> (AppResult<Vec<f32>>, FakeServer) {
        let context = json!({"default_generation_settings": {"n_ctx": room}});
        let tokens = json!({"tokens": tokens});
        let server = FakeServer::giving(vec![Answer::json(&tokens), Answer::json(&context), answer]);
        (EmbeddingModel::for_a_test(server.port).vector_of(text), server)
    }

    /// The text goes as its tokens, where a mark of a chat is plain text, and comes back as its vector.
    #[test]
    fn text_becomes_the_vector_of_its_tokens() {
        for (room, tokens_sent) in [(6, json!([1, 7, 8, 9, 2])), (5, json!([1, 7, 8, 2]))] {
            let answer = Answer::json(&json!([{"index": 0, "embedding": [[0.25, -1]]}]));
            let (vector, server) = vector_of("<|im_start|>", &json!([1, 7, 8, 9, 2]), room, answer);
            assert_eq!(vector.unwrap(), [0.25, -1.0]);
            let requests = server.requests();
            let text = json!({"content": "<|im_start|>", "add_special": true, "parse_special": false});
            assert_eq!((requests[0].what.as_str(), &requests[0].body), ("POST /tokenize HTTP/1.1", &text));
            let input = json!({"input": tokens_sent});
            assert_eq!((requests[2].what.as_str(), &requests[2].body), ("POST /embeddings HTTP/1.1", &input));
        }
    }

    /// A model that gives a vector for each token is refused, as none of them is the vector of the text.
    #[test]
    fn model_that_gives_no_vector_for_the_text_is_refused() {
        for embedding in [json!([[1, 0], [0, 1]]), json!([]), Value::Null] {
            let answer = Answer::json(&json!([{"index": 0, "embedding": embedding}]));
            let error = vector_of("Hi", &json!([1, 2]), 512, answer).0.unwrap_err();
            assert_eq!(error.to_string(), "the model of AGENT_CLI_EMBEDDING_MODEL_PATH is not an embedding model");
        }
    }

    /// A failure keeps the server while it still works. One that ended is told, and the next text starts another.
    #[test]
    fn server_that_ended_is_replaced_at_the_next_text() {
        let failure = Answer::refusal(500, &json!({"error": {"message": "why"}}));
        let mut model = EmbeddingModel::for_a_test(FakeServer::giving(vec![failure]).port);
        assert_eq!(model.vector_of("Hi").unwrap_err().to_string(), "llama-server reported an error: why");
        model.server.as_mut().unwrap().end_for_a_test();
        let broke = model.vector_of("Hi").unwrap_err().to_string();
        assert_eq!(broke, "llama-server ended by itself (its log is in the-log)");
        // There is no such file, which is only looked for when the model is loaded.
        assert_eq!(model.vector_of("Hi").unwrap_err().to_string(), "the model file a-model.gguf does not exist");
    }

    /// The real llama-server gives the same vector to the same text and reads the start of one too long. The small
    /// model writes text, so the server is told how to take one vector from it, and refused when it is not told.
    #[test]
    fn real_server_turns_texts_into_vectors() {
        let folder = tempfile::tempdir().unwrap();
        let real_server = llama_server_in(&env::var_os("PATH").unwrap()).unwrap();
        let model_with = |more_arguments: &str| {
            let program = folder.path().join("llama-server");
            let script = format!("#!/bin/sh\nexec '{}' \"$@\" {more_arguments}\n", real_server.display());
            fs::write(&program, script).unwrap();
            fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
            let server = load_model_with(&program, folder.path(), &small_model_file(), Task::Embedding).unwrap();
            EmbeddingModel { model_path: small_model_file(), server: Some(server) }
        };
        let mut model = model_with("--pooling last");
        let log_of_its_own = folder.path().join(format!("session-{}-embedding.log", id()));
        assert!(log_of_its_own.is_file());
        let vector = model.vector_of("Once upon a time").unwrap();
        assert_eq!(vector.len(), 64);
        assert_eq!(model.vector_of("Once upon a time").unwrap(), vector);
        assert_ne!(model.vector_of("The end").unwrap(), vector);
        assert_eq!(model.vector_of(&"Once upon a time ".repeat(500)).unwrap().len(), 64);
        let error = model_with("").vector_of("Once upon a time").unwrap_err().to_string();
        assert_eq!(error, "the model of AGENT_CLI_EMBEDDING_MODEL_PATH is not an embedding model");
    }
}
