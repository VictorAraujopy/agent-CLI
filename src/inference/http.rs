//! HTTP to the servers that run the models, llama-server and OpenRouter: the key, how long to wait, and the failures.

use std::time::Duration;

use serde_json::{Value, json};
use ureq::http::Response;
use ureq::{Agent, Body};

use crate::inference::model::ModelError;

/// The way to one server. It has no Debug, so that the key is never printed by accident.
pub struct HttpClient {
    agent: Agent,
    /// The name the errors give the server.
    server_name: &'static str,
    address: String,
    key: String,
}

impl HttpClient {
    /// Reach a server on this machine. A proxy set in the environment would get the key and the conversation, which
    /// never leave this machine, so none is used.
    pub fn to_this_machine(
        server_name: &'static str,
        address: &str,
        key: &str,
        longest_silence: Duration,
    ) -> HttpClient {
        let config = Agent::config_builder().proxy(None);
        HttpClient {
            agent: agent_with(config, longest_silence),
            server_name,
            address: address.to_string(),
            key: key.to_string(),
        }
    }

    /// Reach a server on the internet, through the proxy of the environment when there is one.
    pub fn to_the_internet(
        server_name: &'static str,
        address: &str,
        key: &str,
        longest_silence: Duration,
    ) -> HttpClient {
        HttpClient {
            agent: agent_with(Agent::config_builder(), longest_silence),
            server_name,
            address: address.to_string(),
            key: key.to_string(),
        }
    }

    /// Ask for what is at the path, and return the answer whatever its status is.
    pub fn get(&self, path: &str) -> Result<Response<Body>, ModelError> {
        let request = self.agent.get(format!("{}{path}", self.address));
        let answer = request.header("Authorization", format!("Bearer {}", self.key)).call();
        answer.map_err(|error| self.connection_failure(error))
    }

    /// Send the JSON to the path, and return the answer whatever its status is.
    pub fn post(&self, path: &str, body: &Value) -> Result<Response<Body>, ModelError> {
        let request = self.agent.post(format!("{}{path}", self.address));
        let answer = request.header("Authorization", format!("Bearer {}", self.key)).send_json(body);
        answer.map_err(|error| self.connection_failure(error))
    }

    /// Return the error for a connection to the server that failed, with the reason.
    pub fn connection_failure(&self, error: ureq::Error) -> ModelError {
        let reason = match error {
            ureq::Error::Io(error) => error.to_string(),
            error => error.to_string(),
        };
        ModelError::Failed(format!("the connection to {} failed: {reason}", self.server_name))
    }
}

/// Return what sends the requests: it waits ten seconds for a connection and, in an answer, the silence given.
fn agent_with(config: ureq::config::ConfigBuilder<ureq::typestate::AgentScope>, longest_silence: Duration) -> Agent {
    let config = config
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_per_read(Some(longest_silence))
        // The body of a refusal says why, so its status is not taken as a failure of the connection.
        .http_status_as_error(false)
        // Followed, a redirect would take the conversation to an address nobody configured.
        .max_redirects(0)
        .build();
    Agent::new_with_config(config)
}

/// Return the JSON in the body of an answer of up to 100 MB, or null when it holds none.
pub fn json_in(answer: &mut Response<Body>) -> Value {
    let body = answer.body_mut().with_config().limit(100_000_000);
    body.read_json().unwrap_or(Value::Null)
}

/// Return the error in the body of a refusal, or its HTTP status when the body carries no error object.
pub fn error_in_the_body(answer: &mut Response<Body>) -> Value {
    let error = json_in(answer)["error"].take();
    if error.is_object() {
        return error;
    }
    json!({"message": format!("HTTP {}", answer.status())})
}
