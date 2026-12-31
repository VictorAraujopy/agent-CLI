//! The colors of the screen, named by what each one is for.

use ratatui::style::Color;

pub const BACKGROUND: Color = Color::from_u32(0x0b0b0d);
pub const PAPER_WHITE: Color = Color::from_u32(0xe8e3d9);
pub const CRIMSON: Color = Color::from_u32(0xa4112a);
/// A command while it is typed.
pub const ACCENT: Color = Color::from_u32(0xd7263d);
pub const SUCCESS: Color = Color::from_u32(0x5fbf6b);
pub const WARNING: Color = Color::from_u32(0xd9a441);
pub const ERROR: Color = Color::from_u32(0xff4d5e);

/// The name of a value, beside it.
pub const LABEL: Color = Color::from_u32(0x84817d);
/// Text that only helps: what the model thought, the notices and the keys that work.
pub const HINT: Color = Color::from_u32(0x9d9d9e);
/// The part of the context that is free, in its bar.
pub const UNLIT: Color = Color::from_u32(0x2c2b2b);
/// What the message box says while it is empty.
pub const PLACEHOLDER: Color = Color::from_u32(0x676768);
pub const LOCKED_BORDER: Color = Color::from_u32(0x550d1b);
pub const LOCKED_TEXT: Color = Color::from_u32(0x717172);
/// Behind the text selected in the conversation, and in the message box.
pub const SELECTION: Color = Color::from_u32(0x570d1b);
pub const BOX_SELECTION: Color = Color::from_u32(0x51181f);
pub const SCROLL_TRACK: Color = Color::from_u32(0x000000);
pub const SCROLL_THUMB: Color = Color::from_u32(0x410610);

pub const BULLET: Color = Color::from_u32(0xc26172);
pub const QUOTE_BAR: Color = Color::from_u32(0x66363f);
pub const LINK: Color = Color::from_u32(0xdfdfdf);
pub const INLINE_CODE: Color = Color::from_u32(0xdab97b);
pub const INLINE_CODE_BACKGROUND: Color = Color::from_u32(0x1b1711);
pub const FAINT_HEADING: Color = Color::from_u32(0x8f8c87);
pub const TABLE_LINE: Color = Color::from_u32(0x373635);
pub const RULE: Color = Color::from_u32(0x5e0b19);
pub const CODE_BACKGROUND: Color = Color::from_u32(0x09090b);

pub const LIST_BACKGROUND: Color = Color::from_u32(0x161517);
pub const LIST_DATE: Color = Color::from_u32(0x898681);
pub const CHOSEN_TEXT: Color = Color::from_u32(0xf3e0e3);
pub const CHOSEN_DATE: Color = Color::from_u32(0xc9848a);
