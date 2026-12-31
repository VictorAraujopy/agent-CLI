//! The embedding model on OpenRouter: turns texts into vectors, on providers that keep nothing of them.

use std::sync::Arc;

use serde_json::{Value, json};

use crate::AppResult;
use crate::inference::api::failure_reported;
use crate::inference::http::{HttpClient, error_in_the_body, json_in};

/// A model on OpenRouter that turns a text into a vector: texts of close meaning get vectors of close direction.
pub struct EmbeddingModel {
    client: Arc<HttpClient>,
    pub name: String,
}

impl EmbeddingModel {
    /// Keep the way to OpenRouter and the name of the embedding model there.
    pub fn new(client: Arc<HttpClient>, name: &str) -> EmbeddingModel {
        EmbeddingModel { client, name: name.to_string() }
    }

    /// Ask OpenRouter, in one request, for the vector of each text, made by a provider that keeps nothing.
    pub fn vectors_of(&self, texts: &[String]) -> AppResult<Vec<Vec<f32>>> {
        let provider = json!({"zdr": true, "data_collection": "deny"});
        let request = json!({"model": self.name, "input": texts, "provider": provider});
        let mut answer = self.client.post("/embeddings", &request)?;
        if answer.status() != 200 {
            return Err(failure_reported(&error_in_the_body(&mut answer)).into());
        }
        let body = json_in(&mut answer);
        // A provider that fails after OpenRouter answered 200 leaves only an error in the body.
        if !body["error"].is_null() {
            return Err(failure_reported(&body["error"]).into());
        }
        vectors_in(&body["data"], texts.len())
    }
}

/// Return the vector of each text from the items of the answer, by their index; one missing or empty is an error.
fn vectors_in(items: &Value, texts: usize) -> AppResult<Vec<Vec<f32>>> {
    let mut items = items.as_array().cloned().unwrap_or_default();
    items.sort_by_key(|item| item["index"].as_u64());
    if items.len() != texts {
        return Err(format!("OpenRouter returned {} vectors for {texts} texts", items.len()).into());
    }
    let mut vectors = Vec::new();
    for item in &items {
        let mut vector = Vec::new();
        for number in item["embedding"].as_array().into_iter().flatten() {
            vector.push(number.as_f64().unwrap_or_default() as f32);
        }
        if vector.is_empty() {
            return Err("OpenRouter returned an empty vector".into());
        }
        vectors.push(vector);
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::testing::{Answer, FakeServer};

    /// Ask the fake server, which stays on this machine, for the vectors of two texts.
    fn vectors_from(server: &FakeServer) -> AppResult<Vec<Vec<f32>>> {
        let client = HttpClient::to_this_machine("OpenRouter", &server.address, "the-key", Duration::from_secs(5));
        let model = EmbeddingModel::new(Arc::new(client), "author/embedding");
        model.vectors_of(&["one".to_string(), "two".to_string()])
    }

    /// The texts go only to providers that keep no data, and each vector goes with the text at its index.
    #[test]
    fn texts_become_vectors_in_their_order() {
        let items = json!([{"index": 1, "embedding": [0.5]}, {"index": 0, "embedding": [0.25, -1]}]);
        let server = FakeServer::giving(vec![Answer::json(&json!({"data": items}))]);
        assert_eq!(vectors_from(&server).unwrap(), [vec![0.25, -1.0], vec![0.5]]);
        assert_eq!(server.requests()[0].what, "POST /embeddings HTTP/1.1");
        let provider = json!({"zdr": true, "data_collection": "deny"});
        let expected = json!({"model": "author/embedding", "input": ["one", "two"], "provider": provider});
        assert_eq!(server.last_body(), expected);
    }

    /// An answer that would leave a turn with no vector, or with the one of another, is refused with the reason.
    #[test]
    fn answer_without_a_vector_for_each_text_is_an_error() {
        let one = json!({"index": 0, "embedding": [1]});
        let empty = json!({"index": 1, "embedding": []});
        let error = json!({"error": {"message": "No model"}});
        for (answer, reason) in [
            (Answer::json(&json!({"data": [one]})), "OpenRouter returned 1 vectors for 2 texts"),
            (Answer::json(&json!({"data": [one, empty]})), "OpenRouter returned an empty vector"),
            (Answer::json(&error), "OpenRouter reported an error: No model"),
            (Answer::refusal(400, &error), "OpenRouter reported an error: No model"),
            (Answer::refusal(502, &Value::Null), "OpenRouter reported an error: HTTP 502 Bad Gateway"),
        ] {
            assert_eq!(vectors_from(&FakeServer::giving(vec![answer])).unwrap_err().to_string(), reason);
        }
    }
}
