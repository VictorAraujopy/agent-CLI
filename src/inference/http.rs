//! HTTP to the llama-server of this machine: the key, how long to wait, and the failures.

use std::time::Duration;

use serde_json::Value;
use ureq::http::Response;
use ureq::{Agent, Body};

use crate::inference::model::ModelError;

/// The way to one llama-server. It has no Debug, so that the key is never printed by accident.
pub struct HttpClient {
    agent: Agent,
    address: String,
    key: String,
}

impl HttpClient {
    /// Reach the server at that port of this machine, as there is no way to give the address of another one.
    pub fn new(port: u16, key: &str, longest_silence: Duration) -> HttpClient {
        let config = Agent::config_builder()
            // A proxy set in the environment would get the key and the conversation, which never leave this machine.
            .proxy(None)
            .timeout_connect(Some(Duration::from_secs(10)))
            .timeout_per_read(Some(longest_silence))
            // The body of a refusal says why, so its status is not taken as a failure of the connection.
            .http_status_as_error(false)
            // Followed, a redirect could take the conversation to another address.
            .max_redirects(0)
            .build();
        HttpClient {
            agent: Agent::new_with_config(config),
            address: format!("http://127.0.0.1:{port}"),
            key: key.to_string(),
        }
    }

    /// Ask for what is at the path, and return the answer. A refusal is an error that says why.
    pub fn get(&self, path: &str) -> Result<Response<Body>, ModelError> {
        let request = self.agent.get(format!("{}{path}", self.address));
        accepted(request.header("Authorization", format!("Bearer {}", self.key)).call())
    }

    /// Send the JSON to the path, and return the answer. A refusal is an error that says why.
    pub fn post(&self, path: &str, body: &Value) -> Result<Response<Body>, ModelError> {
        let request = self.agent.post(format!("{}{path}", self.address));
        accepted(request.header("Authorization", format!("Bearer {}", self.key)).send_json(body))
    }
}

/// Return the answer of a request the server accepted, or else why there is none.
fn accepted(answer: Result<Response<Body>, ureq::Error>) -> Result<Response<Body>, ModelError> {
    let mut answer = answer.map_err(connection_failure)?;
    if answer.status() == 200 {
        return Ok(answer);
    }
    let body = json_in(&mut answer);
    if body["error"].is_object() {
        return Err(failure_reported(&body["error"]));
    }
    Err(ModelError::Failed(format!("llama-server answered with HTTP {}", answer.status())))
}

/// Return the error for a connection to the server that failed, with the reason.
pub fn connection_failure(error: ureq::Error) -> ModelError {
    let reason = match error {
        ureq::Error::Io(error) => error.to_string(),
        error => error.to_string(),
    };
    ModelError::Failed(format!("the connection to llama-server failed: {reason}"))
}

/// Return the error for what the server reported: ContextFull when the conversation does not fit.
pub fn failure_reported(error: &Value) -> ModelError {
    let message = error["message"].as_str().unwrap_or("no reason given");
    if error["type"] == "exceed_context_size_error" {
        return ModelError::ContextFull(message.to_string());
    }
    ModelError::Failed(format!("llama-server reported an error: {message}"))
}

/// Return the JSON in the body of an answer, or null when it holds none.
pub fn json_in(answer: &mut Response<Body>) -> Value {
    answer.body_mut().read_json().unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Answer, FakeServer};

    /// Nothing is sent to the address an answer points to: the only one reached is the server of this machine.
    #[test]
    fn redirect_is_not_followed() {
        let elsewhere = FakeServer::giving(vec![Answer::json(&Value::Null)]);
        let server = FakeServer::giving(vec![Answer::redirect(&format!("http://127.0.0.1:{}/", elsewhere.port))]);
        let client = HttpClient::new(server.port, "the-key", Duration::from_secs(5));
        let refusal = client.get("/props").err().unwrap().to_string();
        assert_eq!(refusal, "llama-server answered with HTTP 302 Found");
        assert!(elsewhere.requests().is_empty());
    }
}
