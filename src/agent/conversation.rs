//! The conversation: keeps the messages of every turn, leaves the oldest turns out when the context fills, and saves
//! each turn in the history.

use std::mem;

use crate::AppResult;
use crate::history::queries::{History, SavedConversation, SavedTurn, ToolResults};
use crate::inference::model::{Message, ModelError, Reply};
use crate::rag::embeddings::EmbeddingModel;
use crate::rag::recall::{closest_excerpts, with_recalled};
use crate::stop::StopFlag;
use crate::tools::tool::ToolResult;

#[cfg(test)]
mod tests;

/// How a turn ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum TurnEnd {
    #[default]
    Finished,
    /// The context filled, in the middle of a reply or between two. What was written and run until then is kept.
    Cut,
    /// The user's message does not fit in the model's context, even with every earlier turn left out: nothing is kept.
    MessageTooLong,
    /// The model did not reply, or the turn could not be saved, for this reason: nothing is kept.
    Failed(String),
}

/// What is sent to the model: the system prompt, the earlier turns that still fit in the context, and the turn that
/// runs now.
pub struct Conversation {
    system_message: Message,
    pub history: History,
    /// None when the user configured none, and then no earlier turn is searched.
    embedding_model: Option<EmbeddingModel>,
    /// The messages of each earlier turn: the user's, the model's replies and the results of the tools they asked for.
    turns: Vec<Vec<Message>>,
    /// The turn that runs now, which joins the earlier ones when it is saved.
    turn: Turn,
    /// The tokens the model counted in its context when the last turn ended. After a cut it is an estimate, until
    /// the next turn ends and the model counts again.
    pub tokens_in_context: u64,
}

/// A turn while it runs: what was written and run in it so far.
#[derive(Default)]
struct Turn {
    messages: Vec<Message>,
    /// What the search brought back, which the model reads with the user's message, and no later turn sends.
    recalled: Vec<String>,
    /// The earlier turns left out for the next reply to fit, which come back when it does not come even so.
    turns_left_out: Vec<Vec<Message>>,
    /// What each tool call gave, by the id of the call, for the history to keep.
    tool_results: ToolResults,
    tokens_counted: Option<u64>,
    end: TurnEnd,
}

/// The conversation from one turn to the next.
impl Conversation {
    /// Start a conversation with only the system prompt, which saves each turn and may recall earlier ones.
    pub fn new(system_prompt: String, history: History, embedding_model: Option<EmbeddingModel>) -> Conversation {
        Conversation {
            system_message: Message::System(system_prompt),
            history,
            embedding_model,
            turns: Vec::new(),
            turn: Turn::default(),
            tokens_in_context: 0,
        }
    }

    /// Continue an earlier conversation of the history, and return its turns, for the screen to show them.
    pub fn resume(&mut self, conversation: &SavedConversation) -> AppResult<Vec<SavedTurn>> {
        let saved_turns = self.history.resume(conversation.id)?;
        self.turns.clear();
        for turn in &saved_turns {
            self.turns.push(turn.messages.clone());
        }
        self.tokens_in_context = conversation.tokens_in_context;
        Ok(saved_turns)
    }

    /// Drop the oldest turns once the conversation takes over 80% of the context, until it takes at most half.
    pub fn cut_oldest_turns_if_full(&mut self, context_limit: u64) {
        let context_limit = context_limit as f64;
        if self.tokens_in_context as f64 <= context_limit * 0.8 {
            return;
        }
        // The model only counts the whole context, so each message is taken to hold the share of the tokens that
        // matches the share of the text it holds.
        let tokens_per_character = self.tokens_in_context as f64 / characters_in(&self.messages_kept());
        while !self.turns.is_empty() && self.tokens_in_context as f64 > context_limit * 0.5 {
            self.turns.remove(0);
            self.tokens_in_context = (characters_in(&self.messages_kept()) * tokens_per_character).round() as u64;
        }
    }

    /// Return what the model reads, in order: the system prompt, the earlier turns and the one that runs now.
    pub fn messages_to_send(&self) -> Vec<Message> {
        let mut messages = self.messages_kept();
        messages.extend(self.turn.messages_to_send());
        messages
    }

    /// Return the system prompt and the messages of every earlier turn, in order.
    fn messages_kept(&self) -> Vec<Message> {
        let mut messages = vec![self.system_message.clone()];
        for turn in &self.turns {
            messages.extend(turn.clone());
        }
        messages
    }
}

/// The turn that runs now.
impl Conversation {
    /// Start a turn with the user's message.
    pub fn add_message(&mut self, user_text: String) {
        self.turn = Turn { messages: vec![Message::User(user_text)], ..Turn::default() };
    }

    /// Return the earlier turns of the folder closest to the user's message, except those the model still reads here.
    pub fn closest_earlier_turns(&mut self, stop_requested: &StopFlag) -> AppResult<Vec<String>> {
        let (Some(model), Some(Message::User(user_text))) = (&mut self.embedding_model, self.turn.messages.first())
        else {
            return Ok(Vec::new());
        };
        closest_excerpts(model, &self.history, user_text, self.turns.len(), stop_requested)
    }

    /// Give the model those earlier turns to read with the user's message, in this turn only.
    pub fn add_recalled(&mut self, excerpts: Vec<String>) {
        self.turn.recalled = excerpts;
    }

    /// Add a reply to the turn, with the tools it asks for and the tokens counted with it.
    pub fn add_reply(&mut self, reply: &Reply) {
        self.turn.turns_left_out.clear();
        if reply.was_cut {
            self.turn.end = TurnEnd::Cut;
        }
        if reply.tokens_counted.is_some() {
            self.turn.tokens_counted = reply.tokens_counted;
        }
        let (content, tool_calls) = (reply.text.clone(), reply.tool_calls.clone());
        self.turn.messages.push(Message::Assistant { content, tool_calls });
    }

    /// Add to the turn what each tool call gave, by the id of the call, for the model to read next.
    pub fn add_results(&mut self, results: Vec<(String, ToolResult)>) {
        for (call_id, result) in results {
            self.turn.messages.push(Message::Tool { call_id: call_id.clone(), content: result.text.clone() });
            self.turn.tool_results.insert(call_id, result);
        }
    }

    /// Tell whether the model already replied in the turn.
    pub fn turn_has_replies(&self) -> bool {
        self.turn.messages.len() > 1
    }

    /// Make what is sent smaller, and tell whether that was possible: first what was recalled is left out, and then
    /// every earlier turn.
    pub fn leave_something_out(&mut self) -> bool {
        if !self.turn.recalled.is_empty() {
            self.turn.recalled.clear();
            return true;
        }
        if !self.turns.is_empty() {
            self.turn.turns_left_out = mem::take(&mut self.turns);
            return true;
        }
        false
    }

    /// Keep why the turn ends with no other reply. When the context fills after tools ran, the turn ends as cut.
    pub fn end_turn_without_a_reply(&mut self, error: ModelError) {
        if !self.turn.turns_left_out.is_empty() {
            self.turns = mem::take(&mut self.turn.turns_left_out);
        }
        self.turn.end = match error {
            ModelError::ContextFull(_) if self.turn_has_replies() => TurnEnd::Cut,
            ModelError::ContextFull(_) => TurnEnd::MessageTooLong,
            ModelError::Failed(reason) => TurnEnd::Failed(reason),
        };
    }

    /// Save the turn in the history, keep it for the next ones, and return how it ended. A turn whose message got no
    /// reply is forgotten.
    pub fn save_turn(&mut self) -> TurnEnd {
        let turn = mem::take(&mut self.turn);
        let end = turn.end.clone();
        if matches!(end, TurnEnd::MessageTooLong | TurnEnd::Failed(_)) {
            return end;
        }
        match self.keep(turn) {
            Ok(()) => end,
            Err(error) => TurnEnd::Failed(error.to_string()),
        }
    }

    /// Keep the turn in the history and then among the earlier ones.
    fn keep(&mut self, turn: Turn) -> AppResult<()> {
        let tokens_in_context = self.tokens_after(&turn);
        self.history.save_turn(&turn.messages, &turn.tool_results, tokens_in_context)?;
        self.turns.push(turn.messages);
        self.tokens_in_context = tokens_in_context;
        Ok(())
    }

    /// Return the tokens the model counted less the share of what was recalled, which no later turn sends. A turn
    /// stopped before any count leaves the last one.
    fn tokens_after(&self, turn: &Turn) -> u64 {
        let Some(tokens_counted) = turn.tokens_counted else {
            return self.tokens_in_context;
        };
        let characters_of_the_turns = characters_in(&self.messages_kept());
        let characters_sent = characters_of_the_turns + characters_in(&turn.messages_to_send());
        let characters_kept = characters_of_the_turns + characters_in(&turn.messages);
        (tokens_counted as f64 * characters_kept / characters_sent).round() as u64
    }
}

impl Turn {
    /// Return the messages of the turn as the model reads them: the user's one with what was recalled.
    fn messages_to_send(&self) -> Vec<Message> {
        let mut messages = self.messages.clone();
        if let Some(Message::User(text)) = messages.first_mut() {
            *text = with_recalled(text, &self.recalled);
        }
        messages
    }
}

/// Return how many characters of text the messages hold, as a number to divide by.
fn characters_in(messages: &[Message]) -> f64 {
    let mut characters = 0;
    for message in messages {
        characters += message.characters();
    }
    characters as f64
}
