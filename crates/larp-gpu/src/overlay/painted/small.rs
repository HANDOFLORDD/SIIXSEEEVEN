//! The small performance panel: one line in the style of the others: the SIIXSEEEVEN tag, the
//! frame rate (and with frame generation the rate shown), the frame time, the 1 % low and the
//! card's memory in use, on a translucent pill with a thin pink accent edge.

use super::super::panels::{self, Part};
use super::canvas::{Align, Canvas};
use super::paint::{O_CYAN, O_LABEL, O_MUTED, O_TAG, O_WHITE, Snapshot};

/// The reference's height: layouts are drawn for a screen of this many pixels and scaled to the
/// screen's own.
const REF_H: f32 = 941.0;

/// Reference units to pixels for a screen `height` high.
pub(super) fn scale(height: u32) -> f32 {
    (height as f32 / REF_H).max(0.5)
}

/// A run of text in the line: what it says, how it is drawn, and the room before it (reference
/// units, scaled with the rest).
struct Piece {
    text: String,
    weight: i32,
    colour: [u8; 3],
    size: f32,
    gap: f32,
}

/// The line's size (reference units), and the micro-tag's.
const LABEL: f32 = 18.0;
const TAG: f32 = 13.0;

/// A rate or a time with a decimal, or its whole part with none while it is not known.
fn figures(value: f64) -> String {
    if value.is_finite() && value > 0.0 {
        format!("{value:.0}")
    } else {
        "--".to_owned()
    }
}

/// `FG 2x 120` while frame generation is on, `FG OFF` otherwise.
fn frame_gen_text(times: u32, shown: f64) -> String {
    if times > 1 {
        format!("FG {times}x {}", figures(shown))
    } else {
        "FG OFF".to_owned()
    }
}

/// The card's own memory in use and its budget, `5.3/7.1G`, for the pill's last figure.
fn vram_text((used, budget): (u64, u64)) -> String {
    let gb = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    format!("VRAM {:.1}/{:.1}G", gb(used), gb(budget))
}

/// The pill's pieces: `SIIX` | the rate | frame generation | the frame time | the 1 % low | the
/// card's memory, in that order.
fn pieces(s: &Snapshot, vram: Option<(u64, u64)>) -> Vec<Piece> {
    let mut parts = vec![
        Piece {
            text: "SIIX".into(),
            weight: 400,
            colour: O_TAG,
            size: TAG,
            gap: 0.0,
        },
        Piece {
            text: figures(s.fps),
            weight: 600,
            colour: O_WHITE,
            size: LABEL,
            gap: 14.0,
        },
        Piece {
            text: "FPS".into(),
            weight: 400,
            colour: O_LABEL,
            size: LABEL,
            gap: 4.0,
        },
        Piece {
            text: frame_gen_text(s.generation.0, s.screen_fps),
            weight: 400,
            colour: if s.generation.0 > 1 { O_CYAN } else { O_MUTED },
            size: LABEL,
            gap: 14.0,
        },
    ];
    if panels::shows(Part::SmallDetail) {
        parts.push(Piece {
            text: format!("{:.1}", s.frame_ms),
            weight: 600,
            colour: O_WHITE,
            size: LABEL,
            gap: 14.0,
        });
        parts.push(Piece {
            text: "ms".into(),
            weight: 400,
            colour: O_LABEL,
            size: LABEL,
            gap: 4.0,
        });
        if s.counted {
            parts.push(Piece {
                text: "1%".into(),
                weight: 400,
                colour: O_LABEL,
                size: LABEL,
                gap: 14.0,
            });
            parts.push(Piece {
                text: figures(s.low1_fps),
                weight: 600,
                colour: O_WHITE,
                size: LABEL,
                gap: 4.0,
            });
        }
    }
    if let Some(vram) = vram {
        parts.push(Piece {
            text: vram_text(vram),
            weight: 400,
            colour: O_LABEL,
            size: LABEL,
            gap: 14.0,
        });
    }
    parts
}

/// The card's own memory in use and its budget, read here (the painting thread, twice a second)
/// so that the frame thread never pays for the query. Nothing while the card's figures are not
/// known, and the pill then leaves the figure out.
fn vram() -> Option<(u64, u64)> {
    let groups = crate::host::host()?.video_memory_groups()?;
    Some((groups[0][1], groups[0][0]))
}

/// The small panel: one line in the medium panel's style. The painting thread shades the pill and
/// calls [`pill`] afterwards, so the rounded edge is cut from the finished picture.
pub(super) fn paint(s: &Snapshot, height: u32) -> Canvas {
    let k = scale(height) * panels::scale();
    let parts = pieces(s, vram());
    // Drawn on a wide picture first, then cut to what it took: the same room at both ends.
    let h = ((16.0 + 18.0) * k).ceil() as u32;
    let mut c = Canvas::new((1400.0 * k).ceil() as u32, h);
    c.k = k;
    let mut x = 14.0;
    for part in &parts {
        x += part.gap;
        // (Each text's middle on the box's: the figures are drawn larger than the size asked,
        // `canvas::FIGURES`, and Bahnschrift sits a little lower in its cell.)
        let (drawn, lift) = if part.weight >= 600 {
            (part.size * super::canvas::FIGURES, 1.5)
        } else {
            (part.size, 0.0)
        };
        let mid = (8.0 + 9.0) - lift;
        x += c.text(
            x * k,
            (mid - drawn * 0.62) * k,
            part.size * k,
            part.weight,
            part.colour,
            1.0,
            Align::Left,
            &part.text,
        ) / k;
    }
    let w = (((x + 14.0) * k).ceil() as u32).min(c.w);
    let mut out = Canvas::new(w, h);
    out.k = k;
    for row in 0..h {
        let from = (row * c.w * 4) as usize;
        let to = (row * w * 4) as usize;
        out.px[to..to + (w * 4) as usize].copy_from_slice(&c.px[from..from + (w * 4) as usize]);
    }
    out
}

/// A pixel's share of the pill: one inside, none outside its rounded corners.
fn coverage(x: f32, y: f32, w: f32, h: f32, radius: f32) -> f32 {
    let cx = x.clamp(radius, w - radius);
    let cy = y.clamp(radius, h - radius);
    let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
    (radius + 0.5 - d).clamp(0.0, 1.0)
}

/// Rounds the pill's corners and draws the 2 px pink accent down its left edge. The picture is
/// premultiplied (see [`Canvas`]), so both are plain multiplications and blends.
pub(super) fn pill(c: &mut Canvas) {
    let (w, h) = (c.w as f32, c.h as f32);
    let radius = (6.0 * c.k).round().max(2.0);
    for y in 0..c.h {
        for x in 0..c.w {
            let a = coverage(x as f32 + 0.5, y as f32 + 0.5, w, h, radius);
            if a < 1.0 {
                let i = ((y * c.w + x) * 4) as usize;
                for byte in &mut c.px[i..i + 4] {
                    *byte = (f32::from(*byte) * a).round() as u8;
                }
            }
        }
    }
    // The accent's edge, inside the rounded corners: a crisp left border on the dark pill.
    let bar = (2.0 * c.k).round().max(2.0) as u32;
    let (top, bottom) = (radius as u32, c.h.saturating_sub(radius as u32));
    let alpha = 0.95f32;
    for y in top..bottom {
        for x in 0..bar.min(c.w) {
            let i = ((y * c.w + x) * 4) as usize;
            let p = &mut c.px[i..i + 4];
            for (at, colour) in [253u8, 116, 175].into_iter().enumerate() {
                p[at] =
                    (f32::from(colour) * alpha + f32::from(p[at]) * (1.0 - alpha)).round() as u8;
            }
            p[3] = (255.0 * alpha + f32::from(p[3]) * (1.0 - alpha)).round() as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(times: u32, shown: f64) -> Snapshot {
        Snapshot {
            fps: 60.0,
            frame_ms: 16.7,
            low1_fps: 56.0,
            generation: (times, false),
            screen_fps: shown,
            counted: true,
            height: 1080,
        }
    }

    #[test]
    fn frame_generation_reads_as_the_multiplier_and_the_shown_rate() {
        assert_eq!(frame_gen_text(2, 118.6), "FG 2x 119");
        assert_eq!(frame_gen_text(3, 59.4), "FG 3x 59");
        assert_eq!(frame_gen_text(1, 60.0), "FG OFF");
        assert_eq!(frame_gen_text(0, 0.0), "FG OFF");
    }

    #[test]
    fn the_card_memory_is_used_over_budget_in_gigabytes() {
        assert_eq!(vram_text((5_700_000_000, 7_600_000_000)), "VRAM 5.3/7.1G");
        assert_eq!(vram_text((0, 8 * 1024 * 1024 * 1024)), "VRAM 0.0/8.0G");
    }

    #[test]
    fn the_tag_comes_first_and_generation_is_pink_only_while_it_runs() {
        let on = pieces(&snapshot(2, 120.0), Some((5_700_000_000, 7_600_000_000)));
        assert_eq!(on[0].text, "SIIX");
        assert_eq!(on[0].size, TAG);
        assert!(on[0].size < on[1].size);
        assert_eq!(on[3].text, "FG 2x 120");
        assert_eq!(on[3].colour, O_CYAN);
        assert_eq!(on.last().unwrap().text, "VRAM 5.3/7.1G");

        let off = pieces(&snapshot(1, 60.0), None);
        assert_eq!(off[3].text, "FG OFF");
        assert_eq!(off[3].colour, O_MUTED);
        assert!(off.iter().all(|p| !p.text.starts_with("VRAM")));
    }

    #[test]
    fn hidden_detail_drops_the_frame_time_and_the_low() {
        // (Another test's environment is not this one's: the parts are read once per process.)
        let parts = pieces(&snapshot(2, 120.0), None);
        assert!(parts.iter().any(|p| p.text == "ms") == panels::shows(Part::SmallDetail));
    }

    #[test]
    fn the_pill_rounds_its_corners_and_edges_its_left_side_in_pink() {
        let mut c = Canvas::new(40, 20);
        for p in c.px.chunks_exact_mut(4) {
            p.copy_from_slice(&[10, 10, 12, 120]);
        }
        pill(&mut c);
        let at = |x: u32, y: u32| {
            let i = ((y * c.w + x) * 4) as usize;
            [c.px[i], c.px[i + 1], c.px[i + 2], c.px[i + 3]]
        };
        // The exact corner is outside the rounded pill; the left edge just inside is pink.
        assert_eq!(at(0, 0)[3], 0);
        let edge = at(1, 10);
        assert!(edge[0] > edge[2], "the edge is pink: {edge:?}");
        assert!(edge[3] > 200, "the accent is opaque: {edge:?}");
        // The far side keeps the pill's shade.
        assert!(at(39, 10)[3] > 0);
    }
}
