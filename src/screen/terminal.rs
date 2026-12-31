//! The terminal the screen is drawn in: taking it over and giving it back, its colors, the clipboard and the browser.

use std::env;
use std::io::{self, Write, stdout};
use std::process::{Command, Stdio};

use ratatui::buffer::Buffer;
use ratatui::crossterm::clipboard::CopyToClipboard;
use ratatui::crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, KeyboardEnhancementFlags,
    PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use ratatui::crossterm::execute;
use ratatui::style::Color;
use ratatui::{DefaultTerminal, Frame};

use crate::AppResult;

/// The terminal while the screen has it. Dropping it gives the terminal back as it was.
pub struct TerminalInUse {
    terminal: DefaultTerminal,
    has_every_color: bool,
}

impl TerminalInUse {
    /// Take the terminal over, asking it for the mouse, for pasted text in one piece and for esc apart from the keys
    /// that start with it.
    pub fn take_over() -> AppResult<TerminalInUse> {
        let terminal = ratatui::try_init()?;
        // From here on, leaving early also gives the terminal back.
        let terminal_in_use = TerminalInUse { terminal, has_every_color: has_every_color() };
        let esc_apart = KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES;
        execute!(stdout(), EnableMouseCapture, EnableBracketedPaste, PushKeyboardEnhancementFlags(esc_apart))?;
        Ok(terminal_in_use)
    }

    /// Draw what changed since the last time.
    pub fn draw(&mut self, draw_the_screen: impl FnOnce(&mut Frame)) -> AppResult<()> {
        let has_every_color = self.has_every_color;
        self.terminal.draw(|frame| {
            draw_the_screen(frame);
            if !has_every_color {
                use_only_256_colors(frame.buffer_mut());
            }
        })?;
        Ok(())
    }

    /// Put the cursor of the terminal there, still hidden: it is where the terminal shows an accent being typed.
    pub fn place_the_hidden_cursor(&mut self, place: ratatui::layout::Position) -> AppResult<()> {
        self.terminal.set_cursor_position(place)?;
        Ok(())
    }
}

impl Drop for TerminalInUse {
    /// Give the terminal back.
    fn drop(&mut self) {
        // When the terminal itself is gone there is nothing left to give back.
        let _ = execute!(stdout(), PopKeyboardEnhancementFlags, DisableBracketedPaste, DisableMouseCapture);
        ratatui::restore();
    }
}

/// Copy the text to the clipboard.
pub fn copy(text: &str) {
    // Each way works in terminals where the other does not, so it is no problem when one of them fails: the first asks
    // the terminal, which may be on another machine, and the second is a program of the Mac.
    let _ = execute!(stdout(), CopyToClipboard::to_clipboard_from(text));
    let _ = copy_with_pbcopy(text);
}

/// Open the address in the browser. Only web addresses are opened, because it was the model who wrote it.
pub fn open_in_the_browser(address: &str) {
    if !address.starts_with("https://") && !address.starts_with("http://") {
        return;
    }
    let program = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    // With no such program the link stays unopened, which the user sees.
    let _ = Command::new(program).arg(address).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn();
}

/// Give the text to the program that writes the clipboard of the Mac.
fn copy_with_pbcopy(text: &str) -> io::Result<()> {
    let mut pbcopy = Command::new("pbcopy").stdin(Stdio::piped()).spawn()?;
    if let Some(mut input) = pbcopy.stdin.take() {
        input.write_all(text.as_bytes())?;
    }
    pbcopy.wait()?;
    Ok(())
}

/// Tell whether the terminal says it shows any color, and not only the 256 of the older ones.
fn has_every_color() -> bool {
    matches!(env::var("COLORTERM").as_deref(), Ok("truecolor" | "24bit"))
}

/// Change each color to the closest one of the 256 that older terminals have.
fn use_only_256_colors(buffer: &mut Buffer) {
    for cell in &mut buffer.content {
        cell.fg = closest_of_256(cell.fg);
        cell.bg = closest_of_256(cell.bg);
    }
}

/// Return the closest of the 256 colors: one of its 24 grays when the color is almost gray, or one of its cube, which
/// has six levels of red, green and blue.
fn closest_of_256(color: Color) -> Color {
    let Color::Rgb(red, green, blue) = color else {
        return color;
    };
    let lightest = red.max(green).max(blue);
    let darkest = red.min(green).min(blue);
    if lightest - darkest < 12 {
        let gray = u16::from(lightest) * 25 / 255;
        return match gray {
            0 => Color::Indexed(16),
            25 => Color::Indexed(231),
            _ => Color::Indexed(231 + gray as u8),
        };
    }
    // The first two levels are 0 and 95, and from there on they are 40 apart.
    let level = |value: u8| {
        if value < 48 { 0 } else { (value.saturating_sub(35) / 40).max(1) }
    };
    Color::Indexed(16 + 36 * level(red) + 6 * level(green) + level(blue))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each color goes to the closest one there is, and a color already of the terminal stays.
    #[test]
    fn colors_become_the_closest_of_the_256() {
        for (color, expected) in [
            (0x000000, 16),
            (0xffffff, 231),
            (0x0b0b0d, 232),
            (0x808080, 243),
            (0xff0000, 196),
            (0xa4112a, 124),
            (0x5fbf6b, 71),
            (0xd9a441, 179),
        ] {
            assert_eq!(closest_of_256(Color::from_u32(color)), Color::Indexed(expected), "{color:06x}");
        }
        assert_eq!(closest_of_256(Color::Reset), Color::Reset);
    }
}
