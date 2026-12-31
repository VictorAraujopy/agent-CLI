//! The queries of the history: each turn saved as it ends, the conversations read back, and the excerpts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use jiff::ZonedDateTime;
use parking_lot::Mutex;
use rusqlite::{Row, Transaction, named_params};

use crate::AppResult;
use crate::history::database::{create_database, in_a_transaction, load_vector_functions};
use crate::inference::model::{Message, calls_as_json, calls_in_json};
use crate::paths::with_links_followed;
use crate::tools::tool::{Ending, ToolResult};

/// What each tool call of a turn gave, by the id of the call.
pub type ToolResults = HashMap<String, ToolResult>;

/// A conversation of the history, as the list to resume it shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedConversation {
    pub id: i64,
    pub title: String,
    pub updated_at: String,
    pub tokens_in_context: u64,
}

/// A turn read back: its messages as the model reads them, and what the screen showed of each tool result.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SavedTurn {
    pub messages: Vec<Message>,
    pub tool_results: ToolResults,
}

/// A turn of the folder with no excerpt yet: where it is, and the messages of the user and the model in it.
#[derive(Clone, Debug, PartialEq)]
pub struct TurnToIndex {
    pub conversation_id: i64,
    pub turn: i64,
    pub messages: Vec<Message>,
}

/// The text of a turn that the search of earlier turns can bring back, and the vector it is found by.
#[derive(Clone, Debug, PartialEq)]
pub struct SavedExcerpt {
    pub conversation_id: i64,
    pub turn: i64,
    pub text: String,
    pub vector: Vec<f32>,
}

/// The history of the conversations held in one file, and the conversation the turns of this session go to.
pub struct History {
    database_file: PathBuf,
    working_folder: String,
    /// None until the first turn of the session is saved, or an earlier conversation is resumed.
    conversation_id: Mutex<Option<i64>>,
}

impl History {
    /// Create the file if it is missing; the conversation of this session is added at its first turn.
    pub fn new(database_file: &Path, working_folder: &Path) -> AppResult<History> {
        create_database(database_file)?;
        Ok(History {
            database_file: database_file.to_path_buf(),
            working_folder: with_links_followed(working_folder)?.to_string_lossy().to_string(),
            conversation_id: Mutex::new(None),
        })
    }

    /// Save a turn that ended, in the conversation of this session, which the first turn adds.
    pub fn save_turn(&self, messages: &[Message], tool_results: &ToolResults, tokens_in_context: u64) -> AppResult<()> {
        let mut conversation_of_the_session = self.conversation_id.lock();
        let conversation_id = in_a_transaction(&self.database_file, |transaction| {
            let conversation_id = match *conversation_of_the_session {
                Some(conversation_id) => conversation_id,
                None => insert_conversation(transaction, &self.working_folder, &title_of(messages))?,
            };
            insert_turn(transaction, conversation_id, messages, tool_results)?;
            transaction.execute(
                "UPDATE conversations SET updated_at = ?, tokens_in_context = ? WHERE id = ?",
                (now(), tokens_in_context, conversation_id),
            )?;
            Ok(conversation_id)
        })?;
        // Only after the turn is saved: a failed save leaves no conversation behind for the next turn to use.
        *conversation_of_the_session = Some(conversation_id);
        Ok(())
    }

    /// Return the conversations of the working folder, the one with the turn saved last first.
    pub fn conversations_in_folder(&self) -> AppResult<Vec<SavedConversation>> {
        // By the last message saved, not by the time: two turns saved in the same second would tie.
        let query = "SELECT conversations.id, title, updated_at, tokens_in_context FROM conversations
             JOIN messages ON messages.conversation_id = conversations.id
             WHERE working_folder = ? GROUP BY conversations.id ORDER BY MAX(messages.id) DESC";
        in_a_transaction(&self.database_file, |transaction| {
            let mut statement = transaction.prepare(query)?;
            let mut rows = statement.query([&self.working_folder])?;
            let mut conversations = Vec::new();
            while let Some(row) = rows.next()? {
                conversations.push(SavedConversation {
                    id: row.get("id")?,
                    title: row.get("title")?,
                    updated_at: row.get("updated_at")?,
                    tokens_in_context: row.get("tokens_in_context")?,
                });
            }
            Ok(conversations)
        })
    }

    /// Make the conversation the one the next turns go to, and return its turns.
    pub fn resume(&self, conversation_id: i64) -> AppResult<Vec<SavedTurn>> {
        let turns = in_a_transaction(&self.database_file, |transaction| {
            let mut statement = transaction.prepare("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id")?;
            let mut rows = statement.query([conversation_id])?;
            let mut turns = Vec::new();
            let mut turn_of_the_last_row = None;
            while let Some(row) = rows.next()? {
                let turn_of_this_row: i64 = row.get("turn")?;
                if turn_of_the_last_row != Some(turn_of_this_row) {
                    turns.push(SavedTurn::default());
                    turn_of_the_last_row = Some(turn_of_this_row);
                }
                if let Some(turn) = turns.last_mut() {
                    add_row(row, turn)?;
                }
            }
            Ok(turns)
        })?;
        *self.conversation_id.lock() = Some(conversation_id);
        Ok(turns)
    }

    /// Return the turns of the folder the embedding model made no vector of yet, without their tool results.
    pub fn turns_with_no_excerpt(&self, embedding_model: &str) -> AppResult<Vec<TurnToIndex>> {
        let query = "SELECT messages.* FROM messages JOIN conversations ON conversations.id = messages.conversation_id
             WHERE working_folder = ? AND role != 'tool' AND NOT EXISTS (SELECT 1 FROM excerpts
             WHERE excerpts.conversation_id = messages.conversation_id AND excerpts.turn = messages.turn
             AND excerpts.embedding_model = ?) ORDER BY messages.id";
        in_a_transaction(&self.database_file, |transaction| {
            let mut statement = transaction.prepare(query)?;
            let mut rows = statement.query([self.working_folder.as_str(), embedding_model])?;
            let mut turns: Vec<TurnToIndex> = Vec::new();
            while let Some(row) = rows.next()? {
                let conversation_id = row.get("conversation_id")?;
                let turn = row.get("turn")?;
                let message = message_of(row)?;
                // Two sessions of the folder may save at the same time, so the rows of a turn can come apart.
                match turns.iter_mut().find(|known| known.conversation_id == conversation_id && known.turn == turn) {
                    Some(known) => known.messages.push(message),
                    None => turns.push(TurnToIndex { conversation_id, turn, messages: vec![message] }),
                }
            }
            Ok(turns)
        })
    }

    /// Keep the excerpt of each turn with the vector the embedding model made of it.
    pub fn save_excerpts(&self, embedding_model: &str, excerpts: &[SavedExcerpt]) -> AppResult<()> {
        // OR IGNORE: two sessions open in the same folder can index the same turn at the same time.
        let query = "INSERT OR IGNORE INTO excerpts (conversation_id, turn, embedding_model, text, vector)
             VALUES (?, ?, ?, ?, ?)";
        in_a_transaction(&self.database_file, |transaction| {
            for excerpt in excerpts {
                let vector = bytes_of(&excerpt.vector);
                let row = (excerpt.conversation_id, excerpt.turn, embedding_model, &excerpt.text, vector);
                transaction.execute(query, row)?;
            }
            Ok(())
        })
    }

    /// Return the folder's excerpts closest to the vector, closest first, leaving out the turns in the context.
    pub fn excerpts_closest_to(
        &self,
        embedding_model: &str,
        vector: &[f32],
        turns_in_context: usize,
        minimum_similarity: f64,
        how_many: u32,
    ) -> AppResult<Vec<String>> {
        // IS and not =: a session with no turn saved has no conversation, and NULL = NULL is not true.
        let query =
            "SELECT text FROM (SELECT text, 1 - vec_distance_cosine(vector, :vector) AS similarity FROM excerpts
             JOIN conversations ON conversations.id = excerpts.conversation_id
             WHERE working_folder = :working_folder AND embedding_model = :embedding_model
             AND NOT (conversation_id IS :conversation_id AND turn >= :first_turn_in_context))
             WHERE similarity > :minimum_similarity ORDER BY similarity DESC LIMIT :how_many";
        let conversation_id = *self.conversation_id.lock();
        in_a_transaction(&self.database_file, |transaction| {
            load_vector_functions(transaction)?;
            let last_turn = last_turn_of(transaction, conversation_id)?;
            let mut statement = transaction.prepare(query)?;
            let mut rows = statement.query(named_params! {
                ":vector": bytes_of(vector),
                ":working_folder": self.working_folder,
                ":embedding_model": embedding_model,
                ":conversation_id": conversation_id,
                ":first_turn_in_context": last_turn - turns_in_context.cast_signed() as i64 + 1,
                ":minimum_similarity": minimum_similarity,
                ":how_many": how_many,
            })?;
            let mut texts = Vec::new();
            while let Some(row) = rows.next()? {
                texts.push(row.get("text")?);
            }
            Ok(texts)
        })
    }
}

/// Return the time now, to the second, as the history writes it.
fn now() -> String {
    ZonedDateTime::now().strftime("%Y-%m-%d %H:%M:%S").to_string()
}

/// Return the name of a conversation: the first line of the user's first message, cut at 60 characters.
fn title_of(messages: &[Message]) -> String {
    let Some(Message::User(text)) = messages.first() else {
        return String::new();
    };
    let first_line = text.trim().lines().next().unwrap_or_default();
    if first_line.chars().count() > 60 {
        let start: String = first_line.chars().take(60).collect();
        return format!("{start}…");
    }
    first_line.to_string()
}

/// Add a conversation of the working folder, with no turn yet, and return its id.
fn insert_conversation(transaction: &Transaction, working_folder: &str, title: &str) -> AppResult<i64> {
    let started_at = now();
    transaction.execute(
        "INSERT INTO conversations (working_folder, title, started_at, updated_at, tokens_in_context)
         VALUES (?, ?, ?, ?, 0)",
        (working_folder, title, &started_at, &started_at),
    )?;
    Ok(transaction.last_insert_rowid())
}

/// Return the number of the last turn saved in the conversation, 0 when it has none.
fn last_turn_of(transaction: &Transaction, conversation_id: Option<i64>) -> AppResult<i64> {
    let query = "SELECT COALESCE(MAX(turn), 0) FROM messages WHERE conversation_id = ?";
    Ok(transaction.query_row(query, [conversation_id], |row| row.get(0))?)
}

/// Add the messages of the next turn of the conversation, with what the screen showed of each tool result.
fn insert_turn(
    transaction: &Transaction,
    conversation_id: i64,
    messages: &[Message],
    tool_results: &ToolResults,
) -> AppResult<()> {
    let turn = last_turn_of(transaction, Some(conversation_id))? + 1;
    for message in messages {
        insert_message(transaction, conversation_id, turn, message, tool_results)?;
    }
    Ok(())
}

/// Add one message of a turn; only a reply has tool calls, and only the result of a tool has the last three columns.
fn insert_message(
    transaction: &Transaction,
    conversation_id: i64,
    turn: i64,
    message: &Message,
    tool_results: &ToolResults,
) -> AppResult<()> {
    let mut calls = None;
    let mut call_id = None;
    let mut result = None;
    let (role, content) = match message {
        Message::System(content) => ("system", content),
        Message::User(content) => ("user", content),
        Message::Assistant { content, tool_calls } => {
            if !tool_calls.is_empty() {
                calls = Some(calls_as_json(tool_calls).to_string());
            }
            ("assistant", content)
        }
        Message::Tool { call_id: id, content } => {
            call_id = Some(id);
            result = tool_results.get(id);
            ("tool", content)
        }
    };
    let summary = result.map(|result| &result.summary);
    let ending = result.map(|result| result.ending.in_words());
    transaction.execute(
        "INSERT INTO messages (conversation_id, turn, role, content, tool_calls, tool_call_id, tool_summary, tool_ending)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (conversation_id, turn, role, content, calls, call_id, summary, ending),
    )?;
    Ok(())
}

/// Return a message as it was kept in the conversation, from its row.
fn message_of(row: &Row) -> AppResult<Message> {
    let role: String = row.get("role")?;
    let content: String = row.get("content")?;
    match role.as_str() {
        "system" => Ok(Message::System(content)),
        "user" => Ok(Message::User(content)),
        "assistant" => {
            let calls: Option<String> = row.get("tool_calls")?;
            let tool_calls = match calls {
                Some(calls) => calls_in_json(&serde_json::from_str(&calls)?),
                None => Vec::new(),
            };
            Ok(Message::Assistant { content, tool_calls })
        }
        "tool" => Ok(Message::Tool { call_id: row.get("tool_call_id")?, content }),
        _ => Err(format!("the history has a message of an unknown role: {role}").into()),
    }
}

/// Add to a turn the message of a row and, for the result of a tool, what the screen showed of it.
fn add_row(row: &Row, turn: &mut SavedTurn) -> AppResult<()> {
    let message = message_of(row)?;
    let ending: Option<String> = row.get("tool_ending")?;
    if let (Message::Tool { call_id, content }, Some(ending)) = (&message, ending) {
        let Some(ending) = Ending::from_words(&ending) else {
            return Err(format!("the history has a tool result with an unknown ending: {ending}").into());
        };
        let result = ToolResult { text: content.clone(), summary: row.get("tool_summary")?, ending };
        turn.tool_results.insert(call_id.clone(), result);
    }
    turn.messages.push(message);
    Ok(())
}

/// Return the vector as the history keeps it, and sqlite-vec reads it: each number a 32-bit float.
fn bytes_of(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for number in vector {
        bytes.extend(number.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use std::fs;

    use rusqlite::Connection;
    use serde_json::json;
    use tempfile::TempDir;

    use super::*;
    use crate::testing::{call, exchange};

    /// Return the messages of a turn whose reply read a file before answering, and what the tool gave.
    fn turn_with_a_tool() -> (Vec<Message>, ToolResults) {
        let mut messages = exchange("Read a", "<think>\nplan\n</think>\n\nLooking.");
        if let Message::Assistant { tool_calls, .. } = &mut messages[1] {
            tool_calls.push(call("c1", "read_file", json!({"path": "a"})));
        }
        let result = ToolResult { text: "hello\n".to_string(), summary: "1 line".to_string(), ending: Ending::Done };
        messages.push(Message::Tool { call_id: "c1".to_string(), content: result.text.clone() });
        messages.push(exchange("", "It says hello.").remove(1));
        (messages, ToolResults::from([("c1".to_string(), result)]))
    }

    /// Return the history of a working folder, in a file that every folder of the test shares.
    fn history_of(folder: &TempDir, working_folder: &str) -> History {
        let working_folder = folder.path().join(working_folder);
        fs::create_dir_all(&working_folder).unwrap();
        History::new(&folder.path().join("history.db"), &working_folder).unwrap()
    }

    /// Save a turn with no tool.
    fn save(history: &History, question: &str) {
        history.save_turn(&exchange(question, "ok"), &ToolResults::new(), 10).unwrap();
    }

    /// Return a vector whose similarity to [1, 0] is the one given.
    fn at_similarity(cosine: f32) -> Vec<f32> {
        vec![cosine, (1.0 - cosine * cosine).sqrt()]
    }

    /// Keep an excerpt of each turn with none, in order, with those texts and similarities to [1, 0].
    fn index(history: &History, excerpts: &[(&str, f32)]) {
        let turns = history.turns_with_no_excerpt("author/embedding").unwrap();
        assert_eq!(turns.len(), excerpts.len());
        let mut saved = Vec::new();
        for (turn, (text, cosine)) in turns.iter().zip(excerpts) {
            saved.push(SavedExcerpt {
                conversation_id: turn.conversation_id,
                turn: turn.turn,
                text: text.to_string(),
                vector: at_similarity(*cosine),
            });
        }
        history.save_excerpts("author/embedding", &saved).unwrap();
        // Two sessions of the folder may index the same turn at once: the second one changes nothing.
        history.save_excerpts("author/embedding", &saved).unwrap();
    }

    /// Return the excerpts above 0.6 of similarity to [1, 0].
    fn closest(history: &History, turns_in_context: usize, how_many: u32) -> Vec<String> {
        history.excerpts_closest_to("author/embedding", &[1.0, 0.0], turns_in_context, 0.6, how_many).unwrap()
    }

    /// Every message comes back as it was kept, and each tool result with what the screen showed.
    #[test]
    fn turns_come_back_as_they_were_kept() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_of(&folder, "project");
        assert_eq!(history.conversations_in_folder().unwrap(), []);
        let (messages, tool_results) = turn_with_a_tool();
        history.save_turn(&messages, &tool_results, 120).unwrap();
        history.save_turn(&exchange("Thanks", "Welcome."), &ToolResults::new(), 150).unwrap();
        let conversations = history.conversations_in_folder().unwrap();
        assert_eq!((conversations.len(), conversations[0].tokens_in_context), (1, 150));
        let turns = history_of(&folder, "project").resume(conversations[0].id).unwrap();
        let first = SavedTurn { messages, tool_results };
        let second = SavedTurn { messages: exchange("Thanks", "Welcome."), tool_results: ToolResults::new() };
        assert_eq!(turns, [first, second]);
    }

    /// The title is the first line of the user's first message, cut at 60 characters.
    #[test]
    fn conversation_is_named_by_its_first_line() {
        assert_eq!(title_of(&exchange(&"é".repeat(70), "")), format!("{}…", "é".repeat(60)));
        assert_eq!(title_of(&exchange("  fix the bug\nin the loader", "")), "fix the bug");
    }

    /// The time is written to the second, as SQLite and the list of conversations read it.
    #[test]
    fn time_is_written_to_the_second() {
        let written = now();
        let shape: String =
            written.chars().map(|character| if character.is_ascii_digit() { '0' } else { character }).collect();
        assert_eq!(shape, "0000-00-00 00:00:00");
    }

    /// Another folder's conversations stay out, and the one touched last comes first.
    #[test]
    fn conversations_of_the_folder_are_listed_the_newest_first() {
        let folder = tempfile::tempdir().unwrap();
        let first = history_of(&folder, "project");
        save(&first, "first");
        save(&history_of(&folder, "project"), "second");
        save(&history_of(&folder, "other"), "elsewhere");
        save(&first, "first again");
        let mut titles = Vec::new();
        for conversation in history_of(&folder, "project").conversations_in_folder().unwrap() {
            titles.push(conversation.title);
        }
        assert_eq!(titles, ["first", "second"]);
    }

    /// A later session that continues a conversation adds its turns to it instead of starting another.
    #[test]
    fn turns_after_a_resume_go_to_the_conversation_resumed() {
        let folder = tempfile::tempdir().unwrap();
        save(&history_of(&folder, "project"), "Hi");
        let later = history_of(&folder, "project");
        let conversation = later.conversations_in_folder().unwrap().remove(0);
        later.resume(conversation.id).unwrap();
        save(&later, "Again");
        assert_eq!(later.conversations_in_folder().unwrap().len(), 1);
        assert_eq!(later.resume(conversation.id).unwrap().len(), 2);
    }

    /// A turn that could not be saved adds no conversation, so the next turn starts one of its own.
    #[test]
    fn save_that_fails_leaves_no_conversation_for_the_next_turn() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_of(&folder, "project");
        let file = folder.path().join("history.db");
        let run = |query: &str| Connection::open(&file).unwrap().execute_batch(query).unwrap();
        run("CREATE TRIGGER full BEFORE INSERT ON messages BEGIN SELECT RAISE(ABORT, 'no space left'); END");
        let error = history.save_turn(&exchange("Hi", "ok"), &ToolResults::new(), 10).unwrap_err();
        assert!(error.to_string().contains("no space left"));
        run("DROP TRIGGER full");
        save(&history, "Hi");
        assert_eq!(history.conversations_in_folder().unwrap().len(), 1);
        assert_eq!(*history.conversation_id.lock(), Some(1));
    }

    /// Each turn of the folder comes once, without its tool results, until that embedding model indexes it.
    #[test]
    fn turns_to_index_are_those_with_no_vector_of_the_model() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_of(&folder, "project");
        let (mut messages, tool_results) = turn_with_a_tool();
        history.save_turn(&messages, &tool_results, 10).unwrap();
        save(&history, "Thanks");
        save(&history_of(&folder, "other"), "elsewhere");
        let turns = history.turns_with_no_excerpt("author/embedding").unwrap();
        messages.remove(2);
        assert_eq!((turns.len(), &turns[0].messages, turns[1].turn), (2, &messages, 2));
        index(&history, &[("one", 1.0), ("two", 1.0)]);
        assert_eq!(history.turns_with_no_excerpt("author/embedding").unwrap(), []);
        assert_eq!(history.turns_with_no_excerpt("another/embedding").unwrap().len(), 2);
    }

    /// Only the closest come back, from the closest, only above the minimum and only of this folder and model.
    #[test]
    fn closest_excerpts_come_closest_first() {
        let folder = tempfile::tempdir().unwrap();
        let history = history_of(&folder, "project");
        for question in ["a", "b", "c", "d", "e"] {
            save(&history, question);
        }
        index(&history, &[("at 0.7", 0.7), ("at 0.95", 0.95), ("at 0.59", 0.59), ("at 0.8", 0.8), ("at 0.61", 0.61)]);
        let session = history_of(&folder, "project");
        assert_eq!(closest(&session, 0, 3), ["at 0.95", "at 0.8", "at 0.7"]);
        assert_eq!(closest(&session, 0, 10), ["at 0.95", "at 0.8", "at 0.7", "at 0.61"]);
        assert_eq!(closest(&history_of(&folder, "other"), 0, 10), [""; 0]);
        assert_eq!(session.excerpts_closest_to("another/embedding", &[1.0, 0.0], 0, 0.6, 9).unwrap(), [""; 0]);
    }

    /// Of the conversation of the session, only the turns before those the model still reads come back.
    #[test]
    fn excerpts_of_the_turns_in_the_context_are_left_out() {
        let folder = tempfile::tempdir().unwrap();
        save(&history_of(&folder, "project"), "earlier");
        let session = history_of(&folder, "project");
        for question in ["one", "two", "three"] {
            save(&session, question);
        }
        index(&session, &[("earlier", 0.7), ("one", 0.8), ("two", 0.9), ("three", 0.95)]);
        assert_eq!(closest(&session, 2, 10), ["one", "earlier"]);
        assert_eq!(closest(&session, 2, 1), ["one"]);
        assert_eq!(closest(&session, 0, 10), ["three", "two", "one", "earlier"]);
    }

    /// A file made before the search existed gains its table when it is opened, and its turns can be indexed.
    #[test]
    fn history_from_before_the_search_gets_its_table() {
        let folder = tempfile::tempdir().unwrap();
        let working_folder = fs::canonicalize(folder.path()).unwrap().join("project");
        let schema = include_str!("schema.sql").split("CREATE TABLE IF NOT EXISTS excerpts").next().unwrap();
        let old = Connection::open(folder.path().join("history.db")).unwrap();
        old.execute_batch(schema).unwrap();
        let conversation = "INSERT INTO conversations VALUES (1, ?, 'Hi', 'now', 'now', 10)";
        old.execute(conversation, [working_folder.to_str().unwrap()]).unwrap();
        let message = "INSERT INTO messages (conversation_id, turn, role, content) VALUES (1, 1, 'user', 'Hi')";
        old.execute(message, []).unwrap();
        let turns = history_of(&folder, "project").turns_with_no_excerpt("author/embedding").unwrap();
        assert_eq!(turns[0].messages, [Message::User("Hi".to_string())]);
    }
}
