//! Tests for what the conversation keeps from one turn to the next: the cut of the oldest turns, and the save of each.

use tempfile::TempDir;

use super::*;
use crate::testing::exchange;

/// Return a conversation with that system prompt and no turns, and the folder of its history.
fn conversation(system_prompt: &str) -> (Conversation, TempDir) {
    let folder = tempfile::tempdir().unwrap();
    let history = Arc::new(History::new(&folder.path().join("history.db"), folder.path()).unwrap());
    (Conversation::new(system_prompt.to_string(), history, None), folder)
}

/// Return the messages of a turn that holds exactly this many characters of text.
fn exchange_of_size(characters: usize) -> Vec<Message> {
    exchange("q", &"a".repeat(characters - 1))
}

/// The oldest turns leave only above 80% of the context, until the estimate of the rest is at most half of it.
#[test]
fn cut_drops_the_oldest_turns_until_half_of_the_context() {
    // The turns, the tokens counted, how many turns stay out of a context of 1000 tokens, and the tokens then.
    for (sizes, tokens, turns_cut, tokens_after) in [
        (vec![100, 100], 800, 0, 800),
        (vec![491, 500], 801, 1, 408),
        // 1000 characters, 9 of them the system prompt, hold 900 tokens: 409 characters are left, about 368 tokens.
        (vec![291, 300, 200, 200], 900, 2, 368),
        // A rest of exactly half of the context is kept.
        (vec![500, 491], 1000, 1, 500),
        // The system prompt stays even when every turn has to go.
        (vec![4], 5000, 1, 3462),
    ] {
        let (mut conversation, _folder) = conversation("Be brief.");
        let mut expected = conversation.messages_to_send();
        for (index, size) in sizes.iter().enumerate() {
            conversation.turns.push(exchange_of_size(*size));
            if index >= turns_cut {
                expected.extend(exchange_of_size(*size));
            }
        }
        conversation.tokens_in_context = tokens;
        conversation.cut_oldest_turns_if_full(1000);
        assert_eq!((conversation.messages_to_send(), conversation.tokens_in_context), (expected, tokens_after));
    }
}

/// A long system prompt still counts once the oldest turns leave, so the cut goes on until the estimate fits.
#[test]
fn system_prompt_keeps_its_share_of_the_tokens_after_a_cut() {
    let (mut conversation, _folder) = conversation(&"s".repeat(400));
    conversation.turns = vec![exchange_of_size(300), exchange_of_size(300)];
    conversation.tokens_in_context = 1000;
    conversation.cut_oldest_turns_if_full(1000);
    assert_eq!((conversation.turns.len(), conversation.tokens_in_context), (0, 400));
}

/// A turn that the history cannot save fails with the reason, and the next one does not send it.
#[test]
fn turn_that_cannot_be_saved_is_not_kept() {
    let (mut conversation, folder) = conversation("Be brief.");
    folder.close().unwrap();
    conversation.add_message("Hi".to_string());
    conversation.add_reply(&Reply { text: "Hello".to_string(), ..Reply::default() });
    assert!(matches!(conversation.save_turn(), TurnEnd::Failed(reason) if reason.contains("unable to open")));
    assert_eq!(conversation.messages_to_send(), [Message::System("Be brief.".to_string())]);
}
