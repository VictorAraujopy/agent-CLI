//! What the mouse does on the screen: scrolling, selecting text, opening links and choosing in the list.

use ratatui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Position;

use crate::screen::app::{App, Errand};
use crate::screen::conversation_view::{PartOfTheBar, Place};

/// What the button of the mouse took hold of when it went down, until it goes up.
pub enum Held {
    /// The scroll bar: the row where it was grabbed, and the first row of the conversation in view then.
    ScrollBar { grabbed_at: u16, top: usize },
    /// The text of the message box.
    MessageBox,
    /// The text of the conversation: where the selection starts, and where the mouse is now.
    Text { start: Place, mouse: Position },
}

impl App {
    /// Do what the mouse does in the place where it is.
    pub(super) fn use_the_mouse(&mut self, event: MouseEvent) {
        let mouse = Position::new(event.column, event.row);
        match event.kind {
            MouseEventKind::ScrollUp => self.scroll(-2),
            MouseEventKind::ScrollDown => self.scroll(2),
            MouseEventKind::Down(MouseButton::Left) if self.picker.is_some() => self.choose_with_the_mouse(mouse),
            MouseEventKind::Down(MouseButton::Left) => self.held = self.take_hold(mouse),
            MouseEventKind::Drag(MouseButton::Left) => self.drag_to(mouse),
            MouseEventKind::Up(MouseButton::Left) => self.let_go(mouse),
            _ => {}
        }
    }

    /// While text is selected, scroll when the mouse is over or under the conversation, to reach what is out of view.
    pub(super) fn scroll_while_selecting(&mut self) {
        let Some(Held::Text { mouse, .. }) = self.held else {
            return;
        };
        let area = self.view.area;
        if mouse.y < area.top() {
            self.scroll(-2);
        } else if mouse.y >= area.bottom() {
            self.scroll(2);
        }
    }

    /// Scroll the conversation, or the list that is over it, by that many rows; a negative number scrolls up.
    fn scroll(&mut self, rows: isize) {
        if let Some(picker) = &mut self.picker {
            picker.scroll.by(rows);
            return;
        }
        self.view.scroll_to(self.view.scroll.top.saturating_add_signed(rows));
        if let Some(Held::Text { mouse, .. }) = self.held {
            // The mouse did not move, but the text under it did.
            self.drag_to(mouse);
        }
    }

    /// Choose the conversation under the mouse in the list.
    fn choose_with_the_mouse(&mut self, mouse: Position) {
        if self.picker.as_mut().is_some_and(|picker| picker.point_at(mouse)) {
            self.choose_the_highlighted();
        }
    }

    /// Return what the button of the mouse holds from now on, going down in that place.
    fn take_hold(&mut self, mouse: Position) -> Option<Held> {
        if let Some(part) = self.view.part_of_the_bar_at(mouse) {
            return self.press_the_bar(part, mouse);
        }
        if self.is_waiting_for_a_message() && self.message_box.area.contains(mouse) {
            self.view.select_nothing();
            self.message_box.point_at(mouse, false);
            return Some(Held::MessageBox);
        }
        if self.view.area.contains(mouse) {
            self.message_box.select_nothing();
            let start = self.view.place_at(mouse);
            return Some(Held::Text { start, mouse });
        }
        None
    }

    /// Hold the part of the bar that stands for what is in view, or show the page above or below it.
    fn press_the_bar(&mut self, part: PartOfTheBar, mouse: Position) -> Option<Held> {
        let page = self.view.scroll.height as isize;
        match part {
            PartOfTheBar::Above => self.scroll(-page),
            PartOfTheBar::Below => self.scroll(page),
            PartOfTheBar::Thumb => {
                return Some(Held::ScrollBar { grabbed_at: mouse.y, top: self.view.scroll.top });
            }
        }
        None
    }

    /// Take what is held to where the mouse is now.
    fn drag_to(&mut self, mouse: Position) {
        match self.held {
            Some(Held::ScrollBar { grabbed_at, top }) => {
                let rows_of_the_bar = f64::from(mouse.y) - f64::from(grabbed_at);
                let rows = rows_of_the_bar * self.view.scroll.rows_per_row_of_the_bar();
                self.view.scroll_to(top.saturating_add_signed(rows.round() as isize));
            }
            Some(Held::MessageBox) => self.message_box.point_at(mouse, true),
            Some(Held::Text { start, .. }) => {
                self.view.select(start, self.view.place_at(mouse));
                self.held = Some(Held::Text { start, mouse });
            }
            None => {}
        }
    }

    /// Hold nothing. When the mouse did not move it was a click, which selects nothing and opens the link under it.
    fn let_go(&mut self, mouse: Position) {
        let Some(Held::Text { start, .. }) = self.held.take() else {
            return;
        };
        if self.view.place_at(mouse) != start {
            return;
        }
        self.view.select_nothing();
        if let Some(address) = self.view.link_at(start) {
            self.errands.push(Errand::OpenInTheBrowser(address));
        }
    }
}
