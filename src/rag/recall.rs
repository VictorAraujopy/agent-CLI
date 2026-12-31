//! The search of earlier turns: finds those closest in meaning to the user's message, for the model to read with it.

use std::sync::Arc;

use crate::AppResult;
use crate::history::queries::{History, SavedExcerpt, TurnToIndex};
use crate::inference::model::{Message, thinking_and_answer};
use crate::rag::embeddings::EmbeddingModel;
use crate::stop::StopFlag;

/// Ten texts a request: a request that fails loses little, and a stop is seen between two of them.
const TEXTS_PER_REQUEST: usize = 10;

/// The search of the earlier turns of the folder by meaning, with their vectors kept in the history.
pub struct Recall {
    embedding_model: EmbeddingModel,
    history: Arc<History>,
}

impl Recall {
    /// Keep the model that makes the vectors and the history that keeps them.
    pub fn new(embedding_model: EmbeddingModel, history: Arc<History>) -> Recall {
        Recall { embedding_model, history }
    }

    /// Return up to three excerpts above 0.6 of similarity, closest first, leaving out the turns in the context.
    pub fn closest_excerpts(
        &self,
        user_text: &str,
        turns_in_context: usize,
        stop_requested: &StopFlag,
    ) -> AppResult<Vec<String>> {
        let message_vector = self.embed_message_and_index_new_turns(user_text, stop_requested)?;
        // The similarity is the cosine of the angle between the two vectors. At 0.6 or below a turn is taken as
        // unrelated; the scale of the cosine changes with the embedding model.
        let minimum_similarity = 0.6;
        let how_many = 3;
        self.history.excerpts_closest_to(
            &self.embedding_model.name,
            &message_vector,
            turns_in_context,
            minimum_similarity,
            how_many,
        )
    }

    /// Return the vector of the message, indexing on the way the turns that have none, until a stop is asked.
    fn embed_message_and_index_new_turns(&self, user_text: &str, stop_requested: &StopFlag) -> AppResult<Vec<f32>> {
        let turns_to_index = self.history.turns_with_no_excerpt(&self.embedding_model.name)?;
        let turns_with_the_message = turns_to_index.len().min(TEXTS_PER_REQUEST - 1);
        let (first_turns, later_turns) = turns_to_index.split_at(turns_with_the_message);
        let message_vector = self.embed_message_and_index(user_text, first_turns)?;
        for turns in later_turns.chunks(TEXTS_PER_REQUEST) {
            if stop_requested.was_asked() {
                break;
            }
            let texts = excerpts_of(turns);
            let vectors = self.embedding_model.vectors_of(&texts)?;
            self.keep(turns, texts, vectors)?;
        }
        Ok(message_vector)
    }

    /// Return the vector of the message, and keep those of the turns, all made in the same request.
    fn embed_message_and_index(&self, user_text: &str, turns: &[TurnToIndex]) -> AppResult<Vec<f32>> {
        let excerpts = excerpts_of(turns);
        let mut texts = vec![cut_to_an_excerpt(user_text)];
        texts.extend(excerpts.clone());
        let mut vectors = self.embedding_model.vectors_of(&texts)?;
        let message_vector = vectors.remove(0);
        self.keep(turns, excerpts, vectors)?;
        Ok(message_vector)
    }

    /// Save in the history the excerpt of each turn with its vector, so a later failure does not lose it.
    fn keep(&self, turns: &[TurnToIndex], texts: Vec<String>, vectors: Vec<Vec<f32>>) -> AppResult<()> {
        let mut excerpts = Vec::new();
        for ((turn, text), vector) in turns.iter().zip(texts).zip(vectors) {
            excerpts.push(SavedExcerpt { conversation_id: turn.conversation_id, turn: turn.turn, text, vector });
        }
        self.history.save_excerpts(&self.embedding_model.name, &excerpts)
    }
}

/// Return the first 1500 characters of a text, which is what an excerpt or a message is searched by.
fn cut_to_an_excerpt(text: &str) -> String {
    text.chars().take(1500).collect()
}

/// Return the excerpt of each turn.
fn excerpts_of(turns: &[TurnToIndex]) -> Vec<String> {
    let mut excerpts = Vec::new();
    for turn in turns {
        excerpts.push(excerpt_of(&turn.messages));
    }
    excerpts
}

/// Return the text a turn is found by and brought back as: the user's message and the model's last answer.
fn excerpt_of(messages: &[Message]) -> String {
    let mut user_text = "";
    let mut last_answer = "";
    for message in messages {
        match message {
            Message::User(content) => user_text = content,
            Message::Assistant { content, .. } => (_, last_answer) = thinking_and_answer(content),
            Message::System(_) | Message::Tool { .. } => {}
        }
    }
    cut_to_an_excerpt(&format!("User: {user_text}\nAssistant: {last_answer}"))
}

/// Return the user's text as the model reads it: what the search brought back, then what the user wrote.
pub fn with_recalled(user_text: &str, excerpts: &[String]) -> String {
    if excerpts.is_empty() {
        return user_text.to_string();
    }
    let mut turns = String::new();
    for excerpt in excerpts {
        turns.push_str(&format!("<turn>\n{excerpt}\n</turn>\n"));
    }
    let what_they_are = "Turns of earlier conversations in this folder, the closest in meaning to my message. \
         They may be outdated or unrelated.";
    format!("<recalled>\n{what_they_are}\n{turns}</recalled>\n\n{user_text}")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::history::queries::ToolResults;
    use crate::inference::http::HttpClient;
    use crate::testing::{Answer, FakeServer, exchange};

    /// Return the history of a folder with that many turns of an earlier session.
    fn history_with(folder: &TempDir, turns: usize) -> Arc<History> {
        let open = || History::new(&folder.path().join("history.db"), folder.path()).unwrap();
        let earlier = open();
        for turn in 1..=turns {
            earlier.save_turn(&exchange(&format!("turn {turn}"), "ok"), &ToolResults::new(), 10).unwrap();
        }
        Arc::new(open())
    }

    /// Return the search that asks the fake server for the vectors.
    fn recall_with(server: &FakeServer, history: &Arc<History>) -> Recall {
        let client = HttpClient::to_this_machine("OpenRouter", &server.address, "k", Duration::from_secs(5));
        Recall::new(EmbeddingModel::new(Arc::new(client), "author/embedding"), history.clone())
    }

    /// Return the texts of each request the server received.
    fn texts_sent(server: &FakeServer) -> Vec<Vec<Value>> {
        let mut texts = Vec::new();
        for request in server.requests() {
            texts.push(request.body["input"].as_array().unwrap().clone());
        }
        texts
    }

    /// The excerpt is the user's message and the last answer, without its thinking, cut at 1500 characters.
    #[test]
    fn excerpt_is_the_message_and_the_last_answer() {
        let mut messages = exchange("Fix it", "Looking.");
        messages.push(exchange("", "<think>\nplan\n</think>\n\nFixed.").remove(1));
        assert_eq!(excerpt_of(&messages), "User: Fix it\nAssistant: Fixed.");
        assert_eq!(excerpt_of(&messages[..1]), "User: Fix it\nAssistant: ");
        assert_eq!(excerpt_of(&exchange(&"é".repeat(2000), "")).chars().count(), 1500);
    }

    /// The model reads what was recalled first, each turn apart, and what the user wrote last.
    #[test]
    fn recalled_turns_come_before_the_message() {
        assert_eq!(with_recalled("Hi", &[]), "Hi");
        let expected = "<recalled>\nTurns of earlier conversations in this folder, the closest in meaning to my message. \
             They may be outdated or unrelated.\n<turn>\none\n</turn>\n<turn>\ntwo\n</turn>\n</recalled>\n\nHi";
        assert_eq!(with_recalled("Hi", &["one".to_string(), "two".to_string()]), expected);
    }

    /// The first search sends the message and every turn with no vector; the next one sends the message alone.
    #[test]
    fn closest_turns_come_back_and_are_indexed_once() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_with(&folder, 5);
        let server = FakeServer::giving(vec![Answer::vectors(&[0.7, 0.95, 0.6, 0.8, 0.65]), Answer::vectors(&[])]);
        let recall = recall_with(&server, &history);
        let expected = ["User: turn 2\nAssistant: ok", "User: turn 4\nAssistant: ok", "User: turn 1\nAssistant: ok"];
        let long_message = "é".repeat(2000);
        for _ in 0..2 {
            assert_eq!(recall.closest_excerpts(&long_message, 0, &StopFlag::default()).unwrap(), expected);
        }
        let texts = texts_sent(&server);
        assert_eq!((texts[0].len(), texts[0][1].as_str()), (6, Some("User: turn 1\nAssistant: ok")));
        assert_eq!(texts[1], [json!("é".repeat(1500))]);
    }

    /// The turns of a long history go ten texts a request, and those indexed before a failure are kept.
    #[test]
    fn long_history_is_indexed_ten_texts_a_request() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_with(&folder, 25);
        let ten = Answer::vectors(&[0.9; 9]);
        let fails = Answer::refusal(500, &json!({"error": {"message": "overloaded"}}));
        let failing = FakeServer::giving(vec![ten.clone(), fails]);
        let error = recall_with(&failing, &history).closest_excerpts("Hi", 0, &StopFlag::default()).unwrap_err();
        assert!(error.to_string().contains("overloaded"));
        let server = FakeServer::giving(vec![ten, Answer::vectors(&[0.9; 6])]);
        recall_with(&server, &history).closest_excerpts("Hi", 0, &StopFlag::default()).unwrap();
        let texts = texts_sent(&server);
        assert_eq!((texts.len(), texts[0].len(), texts[1].len()), (2, 10, 7));
        assert_eq!(texts[0][1], "User: turn 10\nAssistant: ok");
    }

    /// A stop sends no other request, and the search still answers with what is indexed.
    #[test]
    fn stop_ends_the_indexing_between_two_requests() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_with(&folder, 25);
        let server = FakeServer::giving(vec![Answer::vectors(&[0.9; 9])]);
        let stop_requested = StopFlag::default();
        stop_requested.ask();
        let excerpts = recall_with(&server, &history).closest_excerpts("Hi", 0, &stop_requested).unwrap();
        assert_eq!((excerpts.len(), server.requests().len()), (3, 1));
    }
}
