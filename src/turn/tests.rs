//! Tests for the steps of a turn: what the model is sent, what is kept, and what each way a turn can end leaves.

use std::fs;
use std::thread;
use std::time::Duration;

use serde_json::json;
use tempfile::TempDir;

use super::*;
use crate::agent::conversation::TurnEnd;
use crate::history::queries::{History, SavedTurn, ToolResults};
use crate::inference::generation::open_local_model;
use crate::inference::http::HttpClient;
use crate::inference::model::Message;
use crate::rag::embeddings::EmbeddingModel;
use crate::rag::recall::{Recall, with_recalled};
use crate::testing::{
    Answer, FakeServer, ScriptedModel, ScriptedReply, call, exchange, small_model_file, told_to, user_who_answers,
};

/// A conversation in a temporary folder, with a user who gives the same answer about every tool.
struct Session {
    folder: TempDir,
    toolbox: Toolbox,
    conversation: Conversation,
    user_allows: bool,
}

impl Session {
    /// Start a conversation that recalls nothing, with a user who allows every tool.
    fn new() -> Session {
        Session::with_recall(|_| None)
    }

    /// Start a conversation in a folder with one earlier turn, which searches with the vectors of the fake server.
    fn recalling(server: &FakeServer, question: &str, answer: &str) -> Session {
        Session::with_recall(|folder| {
            history_of(folder).save_turn(&exchange(question, answer), &ToolResults::new(), 10).unwrap();
            let client = HttpClient::to_this_machine("OpenRouter", &server.address, "k", Duration::from_secs(5));
            Some(EmbeddingModel::new(Arc::new(client), "author/embedding"))
        })
    }

    /// Start a conversation that searches with the embedding model made for its folder, if any.
    fn with_recall(embedding_model_for: impl Fn(&TempDir) -> Option<EmbeddingModel>) -> Session {
        let folder = tempfile::tempdir().unwrap();
        let embedding_model = embedding_model_for(&folder);
        let history = history_of(&folder);
        let recall = embedding_model.map(|model| Recall::new(model, history.clone()));
        Session {
            toolbox: Toolbox::new(folder.path()).unwrap(),
            conversation: Conversation::new("Be brief.".to_string(), history, recall),
            folder,
            user_allows: true,
        }
    }

    /// Take the steps of a turn as main does, and return how it ended and what the screen was told, in words.
    fn run<M: Model + 'static>(&mut self, model: &Arc<M>, user_text: &str) -> (TurnEnd, Vec<String>) {
        let model: Arc<dyn Model> = model.clone();
        let (screen, happenings, _) = Screen::for_a_test();
        let user = user_who_answers(happenings, self.user_allows);
        self.conversation.cut_oldest_turns_if_full(model.context_limit());
        self.conversation.add_message(user_text.to_string());
        recall_earlier_turns(&mut self.conversation, &screen);
        while let Some(reply) = generate_reply(&model, &mut self.conversation, &self.toolbox, &screen) {
            self.conversation.add_reply(&reply);
            if !reply.asks_for_tools() {
                break;
            }
            let results = run_tools(&reply.tool_calls, &self.toolbox, &screen);
            self.conversation.add_results(results);
        }
        drop(screen);
        (self.conversation.save_turn(), user.join().unwrap())
    }

    /// Keep a turn in the conversation, with the tokens the model counted then.
    fn keep(&mut self, turn: &[Message], tokens_in_context: u64) {
        let [Message::User(question), Message::Assistant { content, .. }] = turn else {
            panic!("only a question and its answer can be kept");
        };
        self.conversation.add_message(question.clone());
        let tokens_counted = Some(tokens_in_context);
        self.conversation.add_reply(&Reply { text: content.clone(), tokens_counted, ..Reply::default() });
        assert_eq!(self.conversation.save_turn(), TurnEnd::Finished);
    }

    /// Return the turns that the history kept of the last conversation, and the tokens saved with it.
    fn saved(&self) -> (Vec<SavedTurn>, u64) {
        let history = history_of(&self.folder);
        let conversation = history.conversations_in_folder().unwrap().remove(0);
        (history.resume(conversation.id).unwrap(), conversation.tokens_in_context)
    }

    /// Return the names of the files that the tools left, other than the history.
    fn files(&self) -> Vec<String> {
        let mut names = Vec::new();
        for entry in fs::read_dir(self.folder.path()).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            if !name.starts_with("history.db") {
                names.push(name);
            }
        }
        names
    }
}

/// Return the history of the folder, kept inside it.
fn history_of(folder: &TempDir) -> Arc<History> {
    Arc::new(History::new(&folder.path().join("history.db"), folder.path()).unwrap())
}

/// Return the messages of a turn that holds exactly this many characters of text.
fn exchange_of_size(characters: usize) -> Vec<Message> {
    exchange("q", &"a".repeat(characters - 1))
}

/// Return the system prompt followed by the messages.
fn after_the_system_prompt(turns: &[Vec<Message>]) -> Vec<Message> {
    let mut messages = vec![Message::System("Be brief.".to_string())];
    messages.extend(turns.concat());
    messages
}

/// Return how many characters of text the messages hold, which are the tokens of a scripted model.
fn tokens_of(messages: &[Message]) -> u64 {
    messages.iter().map(|message| message.characters() as u64).sum()
}

/// Return the message of the user as the only one of its turn.
fn user(text: &str) -> Vec<Message> {
    vec![Message::User(text.to_string())]
}

/// Return a model that always replies with those pieces, with room for that many characters.
fn saying(pieces: &[&'static str], limit: u64) -> Arc<ScriptedModel> {
    Arc::new(ScriptedModel::saying(pieces).with_limit(limit))
}

/// Return a model that says the text and asks for the tools first, and after that only says the text.
fn asking_for(calls: &[ToolCall], text: &'static str) -> ScriptedModel {
    let asks = ScriptedReply { pieces: vec![text], tool_calls: calls.to_vec(), ..ScriptedReply::default() };
    let says = ScriptedReply { pieces: vec![text], ..ScriptedReply::default() };
    ScriptedModel::with_script(vec![asks, says])
}

/// Return a call that writes hi to the file.
fn write_to(id: &str, file: &str) -> ToolCall {
    call(id, "write_file", json!({"path": file, "content": "hi"}))
}

/// Each turn sends the system prompt, every earlier turn and the new message, and keeps the reply and its count.
#[test]
fn turn_sends_the_whole_conversation_and_keeps_the_reply() {
    let mut session = Session::new();
    let model = saying(&["Hel", "lo"], 1000);
    assert_eq!(session.run(&model, "Hi"), (TurnEnd::Finished, vec!["piece Hel".to_string(), "piece lo".to_string()]));
    session.run(&model, "Again");
    let received = model.conversations_received.lock();
    assert_eq!(received[1], after_the_system_prompt(&[exchange("Hi", "Hello"), user("Again")]));
    let kept = after_the_system_prompt(&[exchange("Hi", "Hello"), exchange("Again", "Hello")]);
    assert_eq!(session.conversation.messages_to_send(), kept);
    assert_eq!(session.conversation.tokens_in_context, tokens_of(&kept));
}

/// When the model refuses the conversation, the message goes again with only the system prompt before it.
#[test]
fn conversation_that_does_not_fit_is_sent_again_without_the_earlier_turns() {
    let mut session = Session::new();
    session.keep(&exchange_of_size(100), 10);
    let model = saying(&["Ok"], 100);
    assert_eq!(session.run(&model, "Hi").1, ["piece Ok"]);
    assert_eq!(model.conversations_received.lock()[1], after_the_system_prompt(&[user("Hi")]));
    assert_eq!(session.conversation.messages_to_send(), after_the_system_prompt(&[exchange("Hi", "Ok")]));
}

/// A message that does not fit even alone, or a retry that fails, keeps nothing and brings the earlier turns back.
#[test]
fn turn_that_fails_leaves_the_conversation_as_it_was() {
    let network_down = Some(ModelError::Failed("the network is down".to_string()));
    let failing = ScriptedReply { failure: network_down, ..ScriptedReply::default() };
    for (model, text, end) in [
        (ScriptedModel::saying(&["Ok"]), "x".repeat(200), TurnEnd::MessageTooLong),
        (
            ScriptedModel::with_script(vec![failing]),
            "Hi".to_string(),
            TurnEnd::Failed("the network is down".to_string()),
        ),
    ] {
        let mut session = Session::new();
        session.keep(&exchange_of_size(100), 10);
        assert_eq!(session.run(&Arc::new(model.with_limit(100)), &text).0, end);
        assert_eq!(session.conversation.messages_to_send(), after_the_system_prompt(&[exchange_of_size(100)]));
        assert_eq!((session.conversation.tokens_in_context, session.saved().0.len()), (10, 1));
    }
}

/// A stop keeps the turn with what was written until then, and the turns left out stay out.
#[test]
fn stopped_reply_is_kept_with_what_was_written() {
    for (user_stops_after, answer) in [(1, "One"), (2, "One two")] {
        let pieces = vec!["One", " two", " three"];
        let stopped = ScriptedReply { pieces, user_stops_after: Some(user_stops_after), ..ScriptedReply::default() };
        let model = Arc::new(ScriptedModel::with_script(vec![stopped]).with_limit(100));
        let mut session = Session::new();
        session.keep(&exchange_of_size(100), 10);
        assert_eq!(session.run(&model, "Count").0, TurnEnd::Finished);
        let kept = after_the_system_prompt(&[exchange("Count", answer)]);
        assert_eq!(session.conversation.messages_to_send(), kept);
        assert_eq!(session.conversation.tokens_in_context, tokens_of(&kept));
    }
}

/// A turn stopped before its first reply, while it searches, keeps an empty one, and the model is not asked.
#[test]
fn turn_stopped_before_the_reply_keeps_an_empty_one() {
    let mut session = Session::new();
    session.keep(&exchange_of_size(20), 7);
    let scripted = saying(&["Ok"], 1000);
    let model: Arc<dyn Model> = scripted.clone();
    let (screen, _happenings, _messages) = Screen::for_a_test();
    screen.stop_requested.ask();
    session.conversation.add_message("Hi".to_string());
    let reply = generate_reply(&model, &mut session.conversation, &session.toolbox, &screen);
    assert_eq!((&reply, scripted.conversations_received.lock().len()), (&Some(Reply::default()), 0));
    session.conversation.add_reply(&reply.unwrap());
    assert_eq!(session.conversation.save_turn(), TurnEnd::Finished);
    assert_eq!(session.saved().0[1].messages, exchange("Hi", ""));
    assert_eq!(session.conversation.tokens_in_context, 7, "nothing was counted, so the last count stays");
}

/// A reply cut by the full context marks its turn, and not the next one.
#[test]
fn turn_is_cut_when_its_last_reply_was_cut() {
    let cut = ScriptedReply { pieces: vec!["half a rep"], was_cut: true, ..ScriptedReply::default() };
    let model = Arc::new(ScriptedModel::with_script(vec![cut, ScriptedReply::default()]));
    let mut session = Session::new();
    assert_eq!(session.run(&model, "Hi").0, TurnEnd::Cut);
    assert_eq!(session.run(&model, "Again").0, TurnEnd::Finished);
}

/// The result of a tool goes to the model after the reply that asked for it, and is saved as the screen saw it.
#[test]
fn turn_runs_the_tool_a_reply_asks_for_and_sends_the_result_back() {
    let mut session = Session::new();
    fs::write(session.folder.path().join("notes.txt"), "secret: lighthouse\n").unwrap();
    let read = call("c1", "read_file", json!({"path": "notes.txt"}));
    let model = Arc::new(asking_for(std::slice::from_ref(&read), "Looking."));
    let (end, told) = session.run(&model, "What is the secret?");
    assert_eq!(end, TurnEnd::Finished);
    assert_eq!(told, ["piece Looking.", "started read_file notes.txt", "ended done: 1 line", "piece Looking."]);
    let turn = vec![
        Message::User("What is the secret?".to_string()),
        Message::Assistant { content: "Looking.".to_string(), tool_calls: vec![read] },
        Message::Tool { call_id: "c1".to_string(), content: "secret: lighthouse\n".to_string() },
        exchange("", "Looking.").remove(1),
    ];
    assert_eq!(model.conversations_received.lock()[1], after_the_system_prompt(&[turn[..3].to_vec()]));
    let schemas = session.toolbox.schemas();
    assert_eq!(*model.tools_received.lock(), [schemas.clone(), schemas], "every reply is offered the tools");
    let (saved_turns, tokens_saved) = session.saved();
    assert_eq!((&saved_turns[0].messages, tokens_saved), (&turn, session.conversation.tokens_in_context));
    assert_eq!(saved_turns[0].tool_results["c1"].summary, "1 line");
}

/// A tool that does not exist is answered with an error the model reads, and the model is asked again.
#[test]
fn call_that_cannot_run_gives_the_model_the_reason() {
    let model = Arc::new(asking_for(&[call("c1", "delete_everything", json!({}))], "Ok."));
    Session::new().run(&model, "Go");
    let received = model.conversations_received.lock();
    let Some(Message::Tool { content, .. }) = received[1].last() else {
        panic!("the last message is not the result of the tool");
    };
    assert!(content.starts_with("error: there is no tool delete_everything"), "{content}");
}

/// A change is done only once the user allows it; a refusal ends the turn, and the next turn runs as usual.
#[test]
fn refused_tool_ends_the_turn_and_runs_nothing_after_it() {
    let asks_for = |calls: &[ToolCall]| ScriptedReply { tool_calls: calls.to_vec(), ..ScriptedReply::default() };
    let refused = asks_for(&[write_to("c1", "a.txt"), call("c2", "run_command", json!({"command": "touch x"}))]);
    let allowed = asks_for(&[write_to("c3", "b.txt")]);
    let model = Arc::new(ScriptedModel::with_script(vec![refused, allowed, ScriptedReply::default()]));
    let mut session = Session::new();
    session.user_allows = false;
    let (end, told) = session.run(&model, "Write a");
    assert_eq!(end, TurnEnd::Finished);
    let expected = [
        "started write_file a.txt",
        "asked whether it may run",
        "ended denied: denied",
        "started run_command touch x",
        "ended not run: not run",
    ];
    assert_eq!(told, expected);
    assert_eq!((session.files().len(), model.conversations_received.lock().len()), (0, 1));
    session.user_allows = true;
    session.run(&model, "Write b");
    assert_eq!((session.files(), model.conversations_received.lock().len()), (vec!["b.txt".to_string()], 3));
}

/// A stop that comes with the calls runs none of them, and each one still gets an answer for the model to read.
#[test]
fn stop_before_a_tool_runs_leaves_every_call_unrun_and_answered() {
    let session = Session::new();
    let (screen, happenings, _messages) = Screen::for_a_test();
    screen.stop_requested.ask();
    let results = run_tools(&[write_to("c1", "a.txt"), write_to("c2", "b.txt")], &session.toolbox, &screen);
    assert_eq!((session.files().len(), results.len()), (0, 2));
    for ((id, result), expected_id) in results.iter().zip(["c1", "c2"]) {
        assert_eq!((id.as_str(), result.ending), (expected_id, Ending::NotRun));
        assert_eq!(result.text, "Not run: the turn was stopped before this call.");
    }
    let not_run = "ended not run: not run";
    assert_eq!(told_to(&happenings), ["started write_file a.txt", not_run, "started write_file b.txt", not_run]);
}

/// When the result of a tool makes the turn too large, the turn is kept, ended as cut, after the earlier ones. An
/// earlier turn that had to be left out for the first reply stays out.
#[test]
fn context_that_fills_after_a_tool_ran_keeps_the_turn_as_cut() {
    for (earlier_turn, earlier_turns_kept) in
        [(exchange_of_size(20), vec![exchange_of_size(20)]), (exchange_of_size(100), vec![])]
    {
        let mut session = Session::new();
        session.keep(&earlier_turn, 10);
        fs::write(session.folder.path().join("big.txt"), "x".repeat(500)).unwrap();
        let read = call("c1", "read_file", json!({"path": "big.txt"}));
        let (end, told) = session.run(&Arc::new(asking_for(&[read], "Ok.").with_limit(100)), "Read it");
        assert_eq!((end, told.last().unwrap().as_str()), (TurnEnd::Cut, "ended done: 1 line"));
        let kept = session.conversation.messages_to_send();
        let before_the_turn = after_the_system_prompt(&earlier_turns_kept);
        assert_eq!(kept[..kept.len() - 3], before_the_turn, "the turn is its message, the call and the result");
    }
}

/// What was recalled goes only to the model, in every reply of its turn: what is kept is what the user wrote.
#[test]
fn model_reads_the_recalled_turns_but_the_turn_keeps_the_message_alone() {
    // The first search sends the earlier turn with the message, and the second one the turn that ran meanwhile.
    let server = FakeServer::giving(vec![Answer::vectors(&[0.9]), Answer::vectors(&[0.0])]);
    let mut session = Session::recalling(&server, "a", "b");
    let read = call("c1", "read_file", json!({"path": "missing.txt"}));
    let model = Arc::new(asking_for(&[read], "Ok"));
    assert_eq!(session.run(&model, "Hi").1[..2], ["Muted: earlier turns recalled: 1", "piece Ok"]);
    let with_the_excerpt = with_recalled("Hi", &["User: a\nAssistant: b".to_string()]);
    let received = model.conversations_received.lock().clone();
    assert_eq!(received[0], after_the_system_prompt(&[user(&with_the_excerpt)]));
    assert_eq!(received[1][1], user(&with_the_excerpt)[0], "the reply after a tool reads it too");
    let kept = session.conversation.messages_to_send();
    assert_eq!((&kept[1], &session.saved().0[0].messages[0]), (&user("Hi")[0], &user("Hi")[0]));
    // The count kept for the cut is of what the next turn sends, without what was recalled.
    assert_eq!(session.conversation.tokens_in_context, tokens_of(&kept));
    session.run(&model, "Thanks");
    assert_eq!(model.conversations_received.lock()[2][1], user("Hi")[0]);
}

/// A failed search is told and ends nothing, and what an earlier search brought back is not sent again.
#[test]
fn search_that_fails_is_told_and_the_turn_goes_on_without_it() {
    let refusal = Answer::refusal(500, &json!({"error": {"message": "overloaded"}}));
    let server = FakeServer::giving(vec![Answer::vectors(&[0.9]), refusal]);
    let mut session = Session::recalling(&server, "a", "b");
    let model = saying(&["Ok"], 1000);
    session.run(&model, "Hi");
    let (end, told) = session.run(&model, "Again");
    assert_eq!(end, TurnEnd::Finished);
    let reason = "Warning: earlier turns not searched: OpenRouter reported an error: overloaded";
    assert_eq!(told, [reason, "piece Ok"]);
    assert_eq!(model.conversations_received.lock()[1].last(), Some(&user("Again")[0]));
}

/// The search runs after the cut, so the turns that just left the context can be recalled, and only those.
#[test]
fn turns_cut_from_the_context_can_be_recalled() {
    let similar = |cosine| Answer::vectors(&[cosine]);
    let server = FakeServer::giving(vec![similar(0.1), similar(0.9), similar(0.8), similar(0.95)]);
    let mut session = Session::recalling(&server, "unrelated", "b");
    let model = saying(&["ok"], 1000);
    for letter in ["a", "b", "c"] {
        assert_eq!(session.run(&model, &letter.repeat(290)).1, ["piece ok"], "nothing found, nothing told");
    }
    assert_eq!(session.run(&model, "Hi").1, ["Muted: earlier turns recalled: 2", "piece ok"]);
    let received = model.conversations_received.lock();
    // The fourth request, before what was recalled leaves because it does not fit.
    let Message::User(sent) = &received[3][3] else {
        panic!("the last message is not the user's");
    };
    assert!(sent.contains("User: aaa") && sent.contains("User: bbb") && !sent.contains("User: ccc"));
}

/// What was recalled leaves first when the conversation does not fit, and the earlier turns only after it.
#[test]
fn recalled_turns_leave_before_the_earlier_turns() {
    for (limit, turns_sent) in [(300, 1), (50, 0)] {
        // The turn kept below is searched too, and left out because it is still in the context.
        let server = FakeServer::giving(vec![Answer::vectors(&[0.9, 0.9])]);
        let mut session = Session::recalling(&server, "a", &"b".repeat(200));
        session.keep(&exchange_of_size(100), 10);
        let model = saying(&["Ok"], limit);
        assert_eq!(session.run(&model, "Hi").1, ["Muted: earlier turns recalled: 1", "piece Ok"]);
        let turns = [exchange_of_size(100), user("Hi")];
        let received = model.conversations_received.lock();
        assert_eq!(received[1], after_the_system_prompt(&turns), "without what was recalled");
        assert_eq!(*received.last().unwrap(), after_the_system_prompt(&turns[1 - turns_sent..]));
        assert_eq!(session.conversation.messages_to_send().len(), 1 + 2 * (turns_sent + 1));
    }
}

/// With the real model: a conversation over its context goes again alone, a stop keeps what was written, and a
/// message over its context is refused.
#[test]
fn turns_run_on_the_real_local_model() {
    let model = Arc::new(open_local_model(&small_model_file(), &[]).unwrap());
    let huge_text = "Once upon a time ".repeat(2000);
    let mut session = Session::new();
    session.keep(&exchange(&huge_text, "The end."), 10);
    let (screen, happenings, _messages) = Screen::for_a_test();
    let stop_requested = screen.stop_requested.clone();
    let user = thread::spawn(move || {
        let first_piece = happenings.recv();
        stop_requested.ask();
        assert!(matches!(first_piece, Ok(Happening::Piece(_))));
    });
    session.conversation.add_message("Once upon a time".to_string());
    let reply =
        generate_reply(&(model.clone() as Arc<dyn Model>), &mut session.conversation, &session.toolbox, &screen);
    user.join().unwrap();
    session.conversation.add_reply(&reply.unwrap());
    assert_eq!(session.conversation.save_turn(), TurnEnd::Finished);
    assert_eq!(session.conversation.messages_to_send().len(), 3, "the huge turn is out");
    assert!(session.conversation.tokens_in_context > 10);
    assert_eq!(session.run(&model, &huge_text), (TurnEnd::MessageTooLong, vec![]));
    assert_eq!(session.conversation.messages_to_send().len(), 3);
    model.close();
}
