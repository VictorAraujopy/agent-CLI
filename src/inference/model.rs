//! What every model offers the conversation, local or through an API, and the messages that go between them.

use std::error::Error;
use std::fmt;

use serde_json::{Value, json};

use crate::stop::StopFlag;

pub const THINKING_OPENS: &str = "<think>";
pub const THINKING_CLOSES: &str = "</think>";

/// A tool a reply asked to run: the id that pairs it with its result, the tool's name and its arguments as JSON.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// One message of a conversation.
#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    System(String),
    User(String),
    Assistant { content: String, tool_calls: Vec<ToolCall> },
    Tool { call_id: String, content: String },
}

/// What a model wrote, once it ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reply {
    /// What it thought, between its tags, and then what it answered.
    pub text: String,
    /// The tools it asked to run, in order; none when it was stopped or cut, as the last call may be half written.
    pub tool_calls: Vec<ToolCall>,
    /// True when it ended because the context was full, and not because the model finished it.
    pub was_cut: bool,
    /// The tokens the whole conversation took in the context, when the server counted them.
    pub tokens_counted: Option<u64>,
}

/// Why a model wrote no reply.
#[derive(Clone, Debug, PartialEq)]
pub enum ModelError {
    /// The conversation takes more tokens than the model's context holds.
    ContextFull(String),
    Failed(String),
}

/// A model the conversation talks to, without knowing whether it runs here or through an API.
pub trait Model: Send + Sync {
    /// Reply to the conversation, handing over each piece of text as it is written, thinking first. A stop ends the
    /// reply with no error; a conversation that does not fit is an error before any piece.
    fn reply(
        &self,
        messages: &[Message],
        tools: &[Value],
        stop_requested: &StopFlag,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<Reply, ModelError>;

    /// Return how many tokens the conversation may take: the size of the model's context.
    fn context_limit(&self) -> u64;

    /// Return the choices this model has for how much it thinks before it answers.
    fn thinking_options(&self) -> &'static [&'static str];

    /// Return the choice in use, one of the thinking options.
    fn thinking(&self) -> String;

    /// Choose how much the model thinks before the replies that follow: one of its thinking options.
    fn set_thinking(&self, option: &str);

    /// Free what the model holds. After this every reply is an error, and closing again does nothing.
    fn close(&self);
}

impl Message {
    /// Return the message in the chat completions format; a reply goes without what the model thought.
    pub fn as_a_model_reads_it(&self) -> Value {
        match self {
            Message::System(content) => json!({"role": "system", "content": content}),
            Message::User(content) => json!({"role": "user", "content": content}),
            Message::Tool { call_id, content } => json!({"role": "tool", "tool_call_id": call_id, "content": content}),
            Message::Assistant { content, tool_calls } => {
                let (_, answer) = thinking_and_answer(content);
                let mut message = json!({"role": "assistant", "content": answer});
                if !tool_calls.is_empty() {
                    message["tool_calls"] = calls_as_json(tool_calls);
                }
                message
            }
        }
    }

    /// Return how many characters of text the message holds, the arguments of its tool calls included.
    pub fn characters(&self) -> usize {
        match self {
            Message::System(content) | Message::User(content) | Message::Tool { content, .. } => {
                content.chars().count()
            }
            Message::Assistant { content, tool_calls } => {
                let mut characters = content.chars().count();
                for call in tool_calls {
                    characters += call.arguments.chars().count();
                }
                characters
            }
        }
    }
}

impl Reply {
    /// Tell whether the model waits for the result of a tool to go on.
    pub fn asks_for_tools(&self) -> bool {
        !self.tool_calls.is_empty()
    }
}

impl fmt::Display for ModelError {
    /// Write the reason, which both kinds have.
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ModelError::ContextFull(reason) | ModelError::Failed(reason) => write!(formatter, "{reason}"),
        }
    }
}

impl Error for ModelError {}

/// Return the tool calls as the chat completions format writes them.
pub fn calls_as_json(calls: &[ToolCall]) -> Value {
    let mut list = Vec::new();
    for call in calls {
        let function = json!({"name": call.name, "arguments": call.arguments});
        list.push(json!({"id": call.id, "type": "function", "function": function}));
    }
    Value::Array(list)
}

/// Return the tool calls that calls_as_json wrote.
pub fn calls_in_json(list: &Value) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    for call in list.as_array().into_iter().flatten() {
        calls.push(ToolCall {
            id: text_of(&call["id"]),
            name: text_of(&call["function"]["name"]),
            arguments: text_of(&call["function"]["arguments"]),
        });
    }
    calls
}

/// Return the text of a JSON value, or no text when it holds none.
fn text_of(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

/// Split a reply into what the model thought, between the tags that start it, and what it answered.
pub fn thinking_and_answer(reply: &str) -> (&str, &str) {
    let Some(after_the_tag) = reply.trim_start().strip_prefix(THINKING_OPENS) else {
        return ("", reply);
    };
    match after_the_tag.split_once(THINKING_CLOSES) {
        Some((thinking, answer)) => (thinking.trim(), answer.trim_start()),
        None => (after_the_tag.trim(), ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Thinking is what comes between the tags at the start; a reply stopped inside it has no answer.
    #[test]
    fn reply_is_split_into_its_thinking_and_its_answer() {
        for (reply, thinking, answer) in [
            ("Hello.", "", "Hello."),
            ("<think>\nA greeting.\n</think>\n\nHello.", "A greeting.", "Hello."),
            ("\n<think>A greeting.</think>Hello.", "A greeting.", "Hello."),
            ("<think>\nstopped while thinking", "stopped while thinking", ""),
            ("The <think> tag opens it.", "", "The <think> tag opens it."),
            ("<", "", "<"),
        ] {
            assert_eq!(thinking_and_answer(reply), (thinking, answer), "{reply}");
        }
    }

    /// Only a reply loses its thinking; what the user wrote stays, also when it holds the tags.
    #[test]
    fn only_replies_are_read_without_their_thinking() {
        let text = "<think>\nplan\n</think>\n\nHello.".to_string();
        assert_eq!(Message::User(text.clone()).as_a_model_reads_it(), json!({"role": "user", "content": text}));
        assert_eq!(Message::System(text.clone()).as_a_model_reads_it()["content"], json!(text));
        let reply = Message::Assistant { content: text, tool_calls: Vec::new() };
        assert_eq!(reply.as_a_model_reads_it(), json!({"role": "assistant", "content": "Hello."}));
    }

    /// Tool calls are written as the format has them, are read back the same, and their arguments count as text.
    #[test]
    fn tool_calls_go_and_come_back() {
        let tool_calls = vec![crate::testing::call("c1", "read_file", json!({"path": "a"}))];
        let reply = Message::Assistant { content: "é".to_string(), tool_calls: tool_calls.clone() };
        let written = reply.as_a_model_reads_it()["tool_calls"].clone();
        let function = json!({"name": "read_file", "arguments": "{\"path\":\"a\"}"});
        assert_eq!(written, json!([{"id": "c1", "type": "function", "function": function}]));
        assert_eq!(calls_in_json(&written), tool_calls);
        assert_eq!(reply.characters(), 1 + "{\"path\":\"a\"}".len());
    }
}
