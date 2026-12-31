//! Generation through an API: ApiModel, the Model that sends the conversation to a model on OpenRouter.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde_json::{Map, Value, json};

use crate::AppResult;
use crate::inference::chat_completions::{ChatServer, reply_from};
use crate::inference::http::{HttpClient, error_in_the_body, json_in};
use crate::inference::model::{Message, Model, ModelError, Reply};
use crate::stop::StopFlag;

/// A model that runs on the providers of OpenRouter: each reply is one request, answered as a stream.
pub struct ApiModel {
    client: Arc<HttpClient>,
    name: String,
    context_tokens: u64,
    thinking_effort: Mutex<String>,
}

/// Return the way to OpenRouter, sending the key of the account with every request.
pub fn openrouter(api_key: &str) -> HttpClient {
    let longest_silence = Duration::from_secs(30);
    HttpClient::to_the_internet("OpenRouter", "https://openrouter.ai/api/v1", api_key, longest_silence)
}

/// Return the model of that name on OpenRouter, with the context size OpenRouter reports for it now.
pub fn open_api_model(client: Arc<HttpClient>, name: &str) -> AppResult<ApiModel> {
    let endpoints = endpoints_that_keep_no_data(&client)?;
    Ok(ApiModel {
        client,
        name: name.to_string(),
        context_tokens: context_tokens_of(name, &endpoints)?,
        thinking_effort: Mutex::new("max".to_string()),
    })
}

/// Ask OpenRouter for the endpoints, of every model, whose providers keep nothing of what they receive.
fn endpoints_that_keep_no_data(client: &HttpClient) -> AppResult<Vec<Value>> {
    let mut answer = client.get("/endpoints/zdr")?;
    if answer.status() != 200 {
        return Err(failure_reported(&error_in_the_body(&mut answer)).into());
    }
    match json_in(&mut answer)["data"].take() {
        Value::Array(endpoints) => Ok(endpoints),
        _ => Err("OpenRouter answered without the list of its endpoints".into()),
    }
}

/// Return the size of a model's context: the smallest among its endpoints, as OpenRouter picks one per request.
fn context_tokens_of(name: &str, endpoints: &[Value]) -> AppResult<u64> {
    let mut sizes = Vec::new();
    for endpoint in endpoints {
        let size = endpoint["context_length"].as_u64().unwrap_or_default();
        if endpoint["model_id"] == name && size > 0 {
            sizes.push(size);
        }
    }
    match sizes.into_iter().min() {
        Some(smallest) => Ok(smallest),
        None => {
            let problem = format!("no provider on OpenRouter serves {name} without keeping data");
            Err(format!("{problem}: check the name of the model").into())
        }
    }
}

/// Return the error for what OpenRouter reported: ContextFull when the conversation does not fit.
pub fn failure_reported(error: &Value) -> ModelError {
    let explanation = explanation_in(error);
    let typed_as_full = error["metadata"]["error_type"] == "context_length_exceeded";
    let described_as_full = explanation.contains("maximum context length");
    if typed_as_full || described_as_full {
        return ModelError::ContextFull(explanation);
    }
    ModelError::Failed(format!("OpenRouter reported an error: {explanation}"))
}

/// Return what an error OpenRouter reported says: its message, and the words of the provider when it has them.
fn explanation_in(error: &Value) -> String {
    let message = error["message"].as_str().unwrap_or("no reason given");
    match &error["metadata"]["raw"] {
        Value::Null => message.to_string(),
        Value::String(said_by_the_provider) => format!("{message}: {said_by_the_provider}"),
        said_by_the_provider => format!("{message}: {said_by_the_provider}"),
    }
}

impl ChatServer for ApiModel {
    /// Return the way to OpenRouter.
    fn client(&self) -> &HttpClient {
        &self.client
    }

    /// Return what OpenRouter needs besides the conversation: the model, the providers and the thinking effort.
    fn fields_of_this_server(&self) -> Map<String, Value> {
        // A provider slower than 40 tokens a second in more than 1 of 10 requests of the last 5 minutes goes last.
        let fast_providers_first = json!({"p90": 40});
        let provider =
            json!({"zdr": true, "data_collection": "deny", "preferred_min_throughput": fast_providers_first});
        let mut fields = Map::new();
        fields.insert("model".to_string(), json!(self.name));
        fields.insert("provider".to_string(), provider);
        fields.insert("reasoning".to_string(), json!({"effort": self.thinking()}));
        fields
    }

    /// Return the field of a chunk that carries the thinking.
    fn thinking_field(&self) -> &'static str {
        "reasoning"
    }

    /// Return the error for what OpenRouter reported: ContextFull when the conversation does not fit.
    fn failure_from(&self, error: &Value) -> ModelError {
        failure_reported(error)
    }

    /// Return the tokens OpenRouter counted, which only the last chunk of a reply that reached its end carries.
    fn tokens_counted_in(&self, chunk: &Value) -> Option<u64> {
        chunk["usage"]["total_tokens"].as_u64()
    }
}

impl Model for ApiModel {
    /// Reply to the conversation, handing over each piece of text as OpenRouter streams it.
    fn reply(
        &self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError> {
        reply_from(self, messages, tools, stop_requested, on_piece)
    }

    /// Return how many tokens the conversation may take: the size of the model's context.
    fn context_limit(&self) -> u64 {
        self.context_tokens
    }

    /// Return the choices for the thinking of a model on OpenRouter: its efforts, from none to the most.
    fn thinking_options(&self) -> &'static [&'static str] {
        &["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    }

    /// Return the effort the model is asked to think with before the replies that follow.
    fn thinking(&self) -> String {
        self.thinking_effort.lock().clone()
    }

    /// Choose the effort the model thinks with before the replies that follow: one of OpenRouter's.
    fn set_thinking(&self, option: &str) {
        *self.thinking_effort.lock() = option.to_string();
    }

    /// Free nothing: the model runs on OpenRouter, and the client that reaches it serves other models too.
    fn close(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Answer, FakeServer, call};

    /// Return a model of OpenRouter whose requests go to the fake server, which stays on this machine.
    fn model_at(server: &FakeServer) -> ApiModel {
        ApiModel {
            client: Arc::new(client_of(&server.address)),
            name: "author/model".to_string(),
            context_tokens: 262_144,
            thinking_effort: Mutex::new("max".to_string()),
        }
    }

    /// Return the way to the address, that waits half a second for the next line.
    fn client_of(address: &str) -> HttpClient {
        HttpClient::to_this_machine("OpenRouter", address, "the-key", Duration::from_millis(500))
    }

    /// Return a chunk of a stream with that delta.
    fn chunk(delta: Value) -> Value {
        json!({"choices": [{"index": 0, "delta": delta, "finish_reason": null}]})
    }

    /// Return the chunk that ends a reply, with the reason and the count of tokens.
    fn last_chunk(finish_reason: &str) -> Value {
        let choice = json!({"index": 0, "delta": {"content": ""}, "finish_reason": finish_reason});
        json!({"choices": [choice], "usage": {"prompt_tokens": 12, "total_tokens": 14}})
    }

    /// Return the reply to a short question and the pieces it came in, with a stop at the first piece if asked.
    fn reply_of(model: &ApiModel, stops: bool) -> (Result<Reply, ModelError>, Vec<String>) {
        let messages = [Message::System("Be brief.".to_string()), Message::User("Say hello.".to_string())];
        let stop_requested = StopFlag::default();
        let mut pieces = Vec::new();
        let mut keep_piece = |piece: &str| {
            pieces.push(piece.to_string());
            if stops {
                stop_requested.ask();
            }
        };
        let reply = model.reply(&messages, &[json!({"type": "function"})], &stop_requested, &mut keep_piece);
        (reply, pieces)
    }

    /// Return the reply when the server gives that one answer.
    fn reply_to(answer: Answer) -> (Result<Reply, ModelError>, Vec<String>) {
        reply_of(&model_at(&FakeServer::giving(vec![answer])), false)
    }

    /// Every request goes to fast providers that keep no data, with the key, the thinking and the tools.
    #[test]
    fn request_carries_the_conversation_and_the_rules_of_every_request() {
        let server = FakeServer::giving(vec![Answer::stream(&[last_chunk("stop")])]);
        let model = model_at(&server);
        assert_eq!((model.thinking().as_str(), model.context_limit()), ("max", 262_144));
        reply_of(&model, false).0.unwrap();
        let request = server.requests().remove(0);
        assert_eq!(request.what, "POST /chat/completions HTTP/1.1");
        assert!(
            request.headers.iter().any(|header| header == "authorization: Bearer the-key"),
            "{:?}",
            request.headers
        );
        let fast = json!({"p90": 40});
        let provider = json!({"zdr": true, "data_collection": "deny", "preferred_min_throughput": fast});
        let messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hello."}]);
        let expected = json!({
            "messages": messages, "stream": true, "model": "author/model", "provider": provider,
            "reasoning": {"effort": "max"}, "tools": [{"type": "function"}],
        });
        assert_eq!(request.body, expected);
        model.set_thinking("low");
        reply_of(&model, false).0.unwrap();
        assert_eq!(server.last_body()["reasoning"], json!({"effort": "low"}));
    }

    /// The thinking comes first, between its tags, and the answer after; comments and empty texts give no piece.
    #[test]
    fn reply_is_handed_over_as_it_is_written() {
        let mut answer = Answer::stream(&[
            chunk(json!({"content": "", "reasoning": "A "})),
            chunk(json!({"content": null, "reasoning": "greeting."})),
            chunk(json!({"content": "Hel", "reasoning": null})),
            chunk(json!({"content": "lo"})),
            last_chunk("stop"),
        ]);
        answer.lines.insert(0, ": OPENROUTER PROCESSING\n\nevent: message\n".to_string());
        let (reply, pieces) = reply_to(answer);
        assert_eq!(pieces, ["<think>\n", "A ", "greeting.", "\n</think>\n\n", "Hel", "lo"]);
        let reply = reply.unwrap();
        assert_eq!((reply.text, reply.was_cut, reply.tokens_counted), (pieces.concat(), false, Some(14)));
    }

    /// A reply that ends while the model thinks still closes the tag, and one that ended by length was cut.
    #[test]
    fn reply_cut_while_thinking_closes_its_tag() {
        let (reply, pieces) = reply_to(Answer::stream(&[chunk(json!({"reasoning": "hm"})), last_chunk("length")]));
        assert_eq!(pieces, ["<think>\n", "hm", "\n</think>\n\n"]);
        assert!(reply.unwrap().was_cut);
    }

    /// Each call gets its id and name from its first part, and its arguments from all of them.
    #[test]
    fn tool_calls_are_joined_from_their_parts() {
        let part = |index: u64, id: Value, name: Value, arguments: &str| {
            let function = json!({"name": name, "arguments": arguments});
            chunk(json!({"tool_calls": [{"index": index, "id": id, "function": function}]}))
        };
        let chunks = [
            part(1, json!("b"), json!("run_command"), "{}"),
            part(0, json!("a"), json!("read_file"), "{\"path\""),
            part(0, Value::Null, json!(""), ":\"x\"}"),
        ];
        let reply_ended_by = |reason: &str| {
            let mut chunks = chunks.to_vec();
            chunks.push(last_chunk(reason));
            reply_to(Answer::stream(&chunks)).0.unwrap().tool_calls
        };
        let expected = [call("a", "read_file", json!({"path": "x"})), call("b", "run_command", json!({}))];
        assert_eq!(reply_ended_by("tool_calls"), expected);
        // The last call may be half written.
        assert_eq!(reply_ended_by("length"), []);
        assert_eq!(reply_to(Answer::stream(&chunks)).0.unwrap().tool_calls, []);
    }

    /// A stop ends the reply with no error, and closes the connection with most of it unread.
    #[test]
    fn stop_ends_the_reply_and_closes_the_connection() {
        let mut answer = Answer::stream(&vec![chunk(json!({"content": "word "})); 200]);
        answer.pause = Duration::from_millis(5);
        let server = FakeServer::giving(vec![answer]);
        let (reply, pieces) = reply_of(&model_at(&server), true);
        let expected = Reply { text: "word ".to_string(), ..Reply::default() };
        assert_eq!((reply.unwrap(), pieces.len()), (expected, 1));
        assert!(server.lines_sent_of_the_first_answer() < 100);
    }

    /// A refusal carries what OpenRouter and the provider said, or its status when its body says nothing.
    #[test]
    fn refusals_say_why() {
        let page = Answer { lines: vec!["<html>".to_string()], ..Answer::refusal(502, &Value::Null) };
        let raw = json!({"message": "Provider returned error", "metadata": {"raw": "out of capacity"}});
        for (answer, reason) in [
            (Answer::refusal(401, &json!({"error": {"message": "No auth"}})), "OpenRouter reported an error: No auth"),
            (
                Answer::refusal(502, &json!({"error": raw})),
                "OpenRouter reported an error: Provider returned error: out of capacity",
            ),
            (page, "OpenRouter reported an error: HTTP 502 Bad Gateway"),
            (
                Answer::refusal(500, &json!({"error": "text"})),
                "OpenRouter reported an error: HTTP 500 Internal Server Error",
            ),
        ] {
            assert_eq!(reply_to(answer).0, Err(ModelError::Failed(reason.to_string())));
        }
    }

    /// A conversation too long is told by the type of the error or by its words, refused or inside the stream.
    #[test]
    fn conversation_that_does_not_fit_is_told_apart() {
        let typed = json!({"message": "Too long.", "metadata": {"error_type": "context_length_exceeded"}});
        let described = json!({"message": "This endpoint's maximum context length is 10 tokens."});
        let by_the_provider = json!({"message": "Failed", "metadata": {"raw": "the maximum context length is 10"}});
        for error in [&typed, &described, &by_the_provider] {
            let refused = reply_to(Answer::refusal(400, &json!({"error": error}))).0;
            assert!(matches!(refused, Err(ModelError::ContextFull(_))), "{error}");
        }
        let (in_the_stream, _) = reply_to(Answer::stream(&[json!({"error": typed})]));
        assert!(matches!(in_the_stream, Err(ModelError::ContextFull(_))));
        // Once a piece was written the conversation did fit: the reply ends there, cut.
        let (cut, _) = reply_to(Answer::stream(&[chunk(json!({"content": "Hel"})), json!({"error": typed})]));
        assert_eq!((cut.clone().unwrap().text.as_str(), cut.unwrap().was_cut), ("Hel", true));
    }

    /// A failure in the middle comes after the pieces: an error in place of a chunk, a connection lost, a silence.
    #[test]
    fn failure_halfway_comes_after_the_pieces_written() {
        let hello = chunk(json!({"content": "Hel"}));
        let failed = Answer::stream(&[hello.clone(), json!({"error": {"message": "overloaded"}})]);
        let mut dropped = Answer::stream(std::slice::from_ref(&hello));
        dropped.lines.pop();
        dropped.drops = true;
        let mut silent = Answer::stream(&[hello]);
        silent.pause = Duration::from_millis(700);
        for (answer, reason) in [
            (failed, "OpenRouter reported an error: overloaded"),
            (dropped, "the connection to OpenRouter failed: "),
            (silent, "the connection to OpenRouter failed: timeout"),
        ] {
            let (reply, pieces) = reply_to(answer);
            assert_eq!(pieces, ["Hel"]);
            assert!(reply.unwrap_err().to_string().starts_with(reason));
        }
    }

    /// A request that never gets an answer says so, with the name of the server and the reason.
    #[test]
    fn connection_that_fails_names_openrouter() {
        let server = FakeServer::giving(vec![Answer::json(&Value::Null)]);
        let (this_machine, _port) = server.address.rsplit_once(':').unwrap();
        let nobody_listens = format!("{this_machine}:1");
        let error = client_of(&nobody_listens).get("/endpoints/zdr").err().unwrap().to_string();
        assert!(error.starts_with("the connection to OpenRouter failed: ") && error.contains("refused"), "{error}");
    }

    /// The size of the context is the smallest among the endpoints of the model that keep no data.
    #[test]
    fn model_is_opened_with_the_context_openrouter_reports() {
        let endpoint = |name: &str, size: Value| json!({"model_id": name, "context_length": size});
        let endpoints = json!({"data": [
            endpoint("author/model", json!(262_144)), endpoint("author/model", json!(131_072)),
            endpoint("author/model", Value::Null), endpoint("author/other", json!(1000)), endpoint("author/none", json!(0)),
        ]});
        let server = FakeServer::giving(vec![Answer::json(&endpoints)]);
        let open = |name: &str| open_api_model(Arc::new(client_of(&server.address)), name);
        assert_eq!(open("author/model").unwrap().context_limit(), 131_072);
        assert_eq!(server.requests()[0].what, "GET /endpoints/zdr HTTP/1.1");
        for name in ["author/none", "author/misspelled"] {
            let error = open(name).err().unwrap().to_string();
            let expected =
                format!("no provider on OpenRouter serves {name} without keeping data: check the name of the model");
            assert_eq!(error, expected);
        }
        let refusing = FakeServer::giving(vec![Answer::refusal(401, &json!({"error": {"message": "No auth"}}))]);
        let error = open_api_model(Arc::new(client_of(&refusing.address)), "author/model").err().unwrap().to_string();
        assert_eq!(error, "OpenRouter reported an error: No auth");
    }
}
