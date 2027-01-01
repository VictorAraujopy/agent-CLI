//! The search of earlier turns: finds those closest in meaning to the user's message, for the model to read with it.

use crate::AppResult;
use crate::history::queries::History;
use crate::inference::model::{Message, thinking_and_answer};
use crate::rag::embeddings::EmbeddingModel;
use crate::stop::StopFlag;

/// Return up to three excerpts above 0.45 of similarity, closest first, leaving out the turns in the context. A stop
/// ends the search with none, as the turn it was for ends too.
pub fn closest_excerpts(
    embedding_model: &mut EmbeddingModel,
    history: &History,
    user_text: &str,
    turns_in_context: usize,
    stop_requested: &StopFlag,
) -> AppResult<Vec<String>> {
    for turn in history.turns_with_no_excerpt(&embedding_model.name())? {
        if stop_requested.was_asked() {
            return Ok(Vec::new());
        }
        let excerpt = excerpt_of(&turn.messages);
        let vector = embedding_model.vector_of(&excerpt)?;
        history.save_excerpt(&embedding_model.name(), &turn, &excerpt, &vector)?;
    }
    let message_vector = embedding_model.vector_of(&cut_to_an_excerpt(user_text))?;
    // The similarity is the cosine of the angle between the two vectors. At 0.45 or below a turn is taken as unrelated;
    // the scale of the cosine changes with the embedding model.
    let minimum_similarity = 0.45;
    let how_many = 3;
    history.excerpts_closest_to(
        &embedding_model.name(),
        &message_vector,
        turns_in_context,
        minimum_similarity,
        how_many,
    )
}

/// Return the first 1500 characters of a text, which is what an excerpt or a message is searched by.
fn cut_to_an_excerpt(text: &str) -> String {
    text.chars().take(1500).collect()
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
    use tempfile::TempDir;

    use super::*;
    use crate::history::queries::ToolResults;
    use crate::testing::{FakeServer, exchange};

    /// Return the history of a folder with that many turns of an earlier session.
    fn history_with(folder: &TempDir, turns: usize) -> History {
        let open = || History::new(&folder.path().join("history.db"), folder.path()).unwrap();
        let mut earlier = open();
        for turn in 1..=turns {
            earlier.save_turn(&exchange(&format!("turn {turn}"), "ok"), &ToolResults::new(), 10).unwrap();
        }
        open()
    }

    /// Search for the message among the turns of the history, with the vectors of the fake server.
    fn search(server: &FakeServer, history: &History, message: &str) -> AppResult<Vec<String>> {
        closest_excerpts(&mut EmbeddingModel::for_a_test(server.port), history, message, 0, &StopFlag::default())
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

    /// Up to three turns come back, closest first, and only those above 0.45.
    #[test]
    fn closest_turns_come_back() {
        for (similarities, expected) in [
            (
                [("turn 1", 0.7), ("turn 2", 0.95), ("turn 3", 0.65), ("turn 4", 0.8)],
                vec!["turn 2", "turn 4", "turn 1"],
            ),
            ([("turn 1", 0.46), ("turn 2", 0.44), ("turn 3", 0.1), ("turn 4", 0.0)], vec!["turn 1"]),
        ] {
            let folder = tempfile::tempdir().unwrap();
            let server = FakeServer::embedding(&similarities, None);
            let excerpts = search(&server, &history_with(&folder, 4), "Hi").unwrap();
            let expected: Vec<String> = expected.iter().map(|turn| format!("User: {turn}\nAssistant: ok")).collect();
            assert_eq!(excerpts, expected);
        }
    }

    /// The first search makes the vector of every turn and of the message; the next one, only of its message.
    #[test]
    fn each_turn_is_indexed_once() {
        let folder = tempfile::tempdir().unwrap();
        let server = FakeServer::embedding(&[], None);
        let history = history_with(&folder, 2);
        for message in ["Hi", &"é".repeat(2000)] {
            search(&server, &history, message).unwrap();
        }
        let start_of_the_long_message = "é".repeat(1500);
        let expected = ["User: turn 1\nAssistant: ok", "User: turn 2\nAssistant: ok", "Hi", &start_of_the_long_message];
        assert_eq!(server.texts_embedded(), expected);
    }

    /// The turns indexed before a failure are kept, so the next search goes on from there.
    #[test]
    fn failure_loses_only_the_text_it_was_about() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_with(&folder, 5);
        let failing = FakeServer::embedding(&[], Some("turn 4"));
        let error = search(&failing, &history, "Hi").unwrap_err();
        assert_eq!(error.to_string(), "llama-server reported an error: overloaded");
        let server = FakeServer::embedding(&[], None);
        search(&server, &history, "Hi").unwrap();
        assert_eq!(server.texts_embedded(), ["User: turn 4\nAssistant: ok", "User: turn 5\nAssistant: ok", "Hi"]);
    }

    /// A stop is seen between two texts: nothing else is asked of the model, and nothing is brought back.
    #[test]
    fn stop_ends_the_search() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_with(&folder, 2);
        let server = FakeServer::embedding(&[], None);
        let mut model = EmbeddingModel::for_a_test(server.port);
        let stop_requested = StopFlag::default();
        stop_requested.ask();
        let excerpts = closest_excerpts(&mut model, &history, "Hi", 0, &stop_requested).unwrap();
        assert_eq!((excerpts.len(), server.texts_embedded().len()), (0, 0));
    }
}
