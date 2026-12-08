use crate::reference::{Ordinal, Want};
use crate::*;

/// A drawing surface for made-up screens.
struct Canvas {
    w: u32,
    h: u32,
    px: Vec<u8>,
}

impl Canvas {
    fn new(w: u32, h: u32, bg: [u8; 3]) -> Self {
        let mut px = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..w * h {
            px.extend_from_slice(&[bg[0], bg[1], bg[2], 255]);
        }
        Self { w, h, px }
    }

    fn set(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as u32) < self.w && (y as u32) < self.h {
            let i = ((y as u32 * self.w + x as u32) * 4) as usize;
            self.px[i..i + 3].copy_from_slice(&c);
        }
    }

    fn fill(&mut self, r: Rect, c: [u8; 3]) {
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                self.set(x, y, c);
            }
        }
    }

    fn frame(&mut self, r: Rect, c: [u8; 3]) {
        for x in r.x..r.right() {
            self.set(x, r.y, c);
            self.set(x, r.bottom() - 1, c);
        }
        for y in r.y..r.bottom() {
            self.set(r.x, y, c);
            self.set(r.right() - 1, y, c);
        }
    }

    /// A ring (an icon-like glyph).
    fn ring(&mut self, cx: i32, cy: i32, radius: i32, c: [u8; 3]) {
        for y in -radius..=radius {
            for x in -radius..=radius {
                let d = ((x * x + y * y) as f32).sqrt();
                if (d - radius as f32 + 1.5).abs() < 1.5 {
                    self.set(cx + x, cy + y, c);
                }
            }
        }
    }

    /// Something photo-like: many colours.
    fn photo(&mut self, r: Rect) {
        let mut seed = 7u32;
        for y in r.y..r.bottom() {
            for x in r.x..r.right() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let n = (seed >> 16) as u8;
                self.set(x, y, [n, (x * 3) as u8, (y * 5) as u8 ^ (n / 2)]);
            }
        }
    }

    /// Stand-in glyphs for a word: small filled bars, as text looks to the edge detector.
    fn word(&mut self, r: Rect, c: [u8; 3]) {
        let mut x = r.x;
        while x + 3 <= r.right() {
            self.fill(Rect::new(x, r.y + 2, 3, r.h - 4), c);
            x += 5;
        }
    }

    fn image(&self) -> Image<'_> {
        Image::new(self.w, self.h, &self.px).unwrap()
    }
}

fn word(text: &str, x: i32, y: i32) -> Word {
    Word { text: text.into(), rect: Rect::new(x, y, 8 * text.len() as i32, 16) }
}

fn line(words: &[(&str, i32)], y: i32) -> TextLine {
    TextLine { words: words.iter().map(|(t, x)| word(t, *x, y)).collect() }
}

const WHITE: [u8; 3] = [250, 250, 250];
const DARK: [u8; 3] = [30, 30, 30];
const RED: [u8; 3] = [220, 30, 30];
const BLUE: [u8; 3] = [30, 80, 220];

/// A 900x600 screen: a toolbar of four icons at the top left with "Save" after it, a framed
/// "OK" button and an empty field at the bottom, a photo in the middle, and a red icon at the
/// top right.
fn screen() -> (Canvas, Vec<TextLine>) {
    let mut c = Canvas::new(900, 600, WHITE);
    for k in 0..4 {
        c.ring(20 + 40 * k, 24, 10, if k == 2 { BLUE } else { DARK });
    }
    let lines = vec![
        line(&[("Save", 180)], 16),
        line(&[("Hello", 300), ("world", 350)], 120),
        line(&[("Password", 60)], 500),
        line(&[("OK", 712)], 512),
    ];
    for l in &lines {
        for w in &l.words {
            c.word(w.rect, DARK);
        }
    }
    c.ring(870, 24, 12, RED);
    c.photo(Rect::new(350, 220, 200, 150));
    c.frame(Rect::new(690, 500, 70, 40), DARK);
    c.frame(Rect::new(160, 495, 200, 30), DARK);
    (c, lines)
}

fn scene() -> Scene {
    let (c, lines) = screen();
    see(&c.image(), lines, Vec::new()).with_text_read(true)
}

#[test]
fn finds_icons_pictures_and_boxes_from_pixels() {
    let s = scene();
    let icons: Vec<_> = s.elements.iter().filter(|e| e.kind == Kind::Icon).collect();
    assert_eq!(icons.len(), 5, "{icons:#?}");
    let pictures: Vec<_> = s.elements.iter().filter(|e| e.kind == Kind::Picture).collect();
    assert_eq!(pictures.len(), 1);
    assert!(pictures[0].rect.covered_by(&Rect::new(350, 220, 200, 150)) > 0.9);
    let boxes: Vec<_> = s.elements.iter().filter(|e| e.kind == Kind::Box).collect();
    assert_eq!(boxes.len(), 2, "{boxes:#?}");
    // The framed "OK" is a button that says OK; the other box is empty.
    assert!(boxes.iter().any(|b| b.text.as_deref() == Some("OK")));
    assert!(boxes.iter().any(|b| b.text.is_none()));
    // Read text is not also a shape.
    assert!(!s.elements.iter().any(|e| e.kind == Kind::Text && e.text.is_none()));
}

#[test]
fn icons_have_their_colour() {
    let s = scene();
    let red = s.find("the red icon").unwrap();
    assert!(red.element.rect.contains_point((870, 24)));
    let blue = s.find("the blue icon").unwrap();
    assert!(blue.element.rect.contains_point((100, 24)));
}

#[test]
fn finds_text_by_name_and_clicks_its_words() {
    let s = scene();
    let f = s.find("world").unwrap();
    assert_eq!(f.element.text.as_deref(), Some("world"));
    assert!(f.element.rect.contains_point(f.point));
    assert!(f.point.0 > 350);
    // An OCR slip of one letter still matches; "the Save button" is Save.
    assert!(s.find("Passwerd").is_ok());
    assert_eq!(s.find("the Save button").unwrap().element.text.as_deref(), Some("Save"));
    assert!(s.find("Cancel").is_err());
}

#[test]
fn resolves_spatial_references() {
    let s = scene();
    // The icon just left of Save is the fourth in the toolbar.
    let f = s.find("the icon left of Save").unwrap();
    assert!(f.element.rect.contains_point((140, 24)), "{f:?}");
    let f = s.find("the icon to the left of Save").unwrap();
    assert!(f.element.rect.contains_point((140, 24)));
    // Ordinals count in reading order.
    assert!(s.find("the first icon").unwrap().element.rect.contains_point((20, 24)));
    assert!(s.find("the second icon").unwrap().element.rect.contains_point((60, 24)));
    assert!(s.find("the last icon").unwrap().element.rect.contains_point((870, 24)));
    assert!(s.find("the 2nd icon left of Save").unwrap().element.rect.contains_point((100, 24)));
    // Regions: the corner's nearest.
    assert!(s.find("the icon at the top right").unwrap().element.rect.contains_point((870, 24)));
    assert!(s.find("the icon in the top left corner").unwrap().element.rect.contains_point((20, 24)));
    // The field right of Password; the button below "world" is not there, the picture is.
    let field = s.find("the box right of Password").unwrap();
    assert!(field.element.rect.contains_point((260, 510)), "{field:?}");
    assert_eq!(s.find("the picture").unwrap().element.kind, Kind::Picture);
    assert_eq!(s.find("the thing below world").unwrap().element.kind, Kind::Picture);
    // Nested: the icon left of the icon left of Save.
    assert!(s.find("the icon left of the icon left of Save").unwrap().element.rect.contains_point((100, 24)));
    assert!(s.find("the fifth picture").is_err());
}

#[test]
fn named_things_come_first_and_cover_their_shapes() {
    let (c, lines) = screen();
    let named = vec![Named { name: "Bold".into(), role: "button".into(), rect: Rect::new(9, 13, 23, 23) }];
    let s = see(&c.image(), lines, named);
    let f = s.find("Bold").unwrap();
    assert_eq!(f.element.kind, Kind::Named("button".into()));
    // The first ring is the named button now, not an unnamed icon as well.
    assert_eq!(s.elements.iter().filter(|e| e.kind == Kind::Icon).count(), 4);
    assert!(s.find("the button right of Bold").unwrap().element.rect.contains_point((60, 24)));
}

#[test]
fn parses_references() {
    let q = Query::parse("the second red icon to the left of the Save button").unwrap();
    assert_eq!(q.want, Some(Want::Icon));
    assert_eq!(q.color, Some("red"));
    assert_eq!(q.ordinal, Some(Ordinal::Nth(1)));
    assert_eq!(q.relation, Some((Relation::LeftOf, "the Save button".into())));
    let q = Query::parse("the gear icon at the top right").unwrap();
    assert_eq!(q.label.as_deref(), Some("gear"));
    assert_eq!(q.region, Some(Region { row: Some(-1), col: Some(1) }));
    assert_eq!(Query::parse("second to last picture").unwrap().ordinal, Some(Ordinal::FromEnd(1)));
    assert_eq!(Query::parse("icon number 3").unwrap().ordinal, Some(Ordinal::Nth(2)));
    assert_eq!(Query::parse("the field below Password").unwrap().relation, Some((Relation::Below, "Password".into())));
    // Plain names are names.
    assert_eq!(Query::parse("My Projects"), None);
    assert_eq!(Query::parse("Save"), None);
}

#[test]
fn describes_and_reads_the_screen() {
    let s = scene();
    let d = s.describe();
    assert!(d.starts_with("I see 5 words, 1 button, 5 icons, 1 picture and 1 empty box."), "{d}");
    assert!(d.contains("At the top left: \"Save\" and 4 icons in a row."), "{d}");
    assert!(d.contains("At the top right: 1 icon."), "{d}");
    assert!(d.contains("In the middle:"), "{d}");
    let r = s.read();
    assert_eq!(r, "On the screen it says:\nSave\nHello world\nPassword\nOK");
    assert_eq!(s.locate("Save"), "\"Save\" is at the top left of the screen.");
    assert!(s.locate("the red icon").starts_with("The red icon is at the top right of the screen"));
    let none = see(&Canvas::new(100, 100, WHITE).image(), Vec::new(), Vec::new());
    assert_eq!(none.read(), "I can't read text on this computer yet.");
}

#[test]
fn colour_names() {
    use crate::layout::colour_name;
    assert_eq!(colour_name([220, 30, 30]), "red");
    assert_eq!(colour_name([30, 80, 220]), "blue");
    assert_eq!(colour_name([30, 160, 60]), "green");
    assert_eq!(colour_name([240, 200, 20]), "yellow");
    assert_eq!(colour_name([250, 250, 250]), "white");
    assert_eq!(colour_name([20, 20, 20]), "black");
    assert_eq!(colour_name([128, 128, 128]), "gray");
}

#[test]
fn recognises_drawn_icons() {
    let mut c = Canvas::new(300, 80, WHITE);
    // A plus, a cross, a hamburger menu, each 20 pixels, strokes 3 wide.
    c.fill(Rect::new(30, 21, 3, 20), DARK);
    c.fill(Rect::new(21, 30, 20, 3), DARK);
    for k in 0..20 {
        c.fill(Rect::new(90 + k, 21 + k, 3, 3), DARK);
        c.fill(Rect::new(109 - k, 21 + k, 3, 3), DARK);
    }
    for k in 0..3 {
        c.fill(Rect::new(160, 22 + 8 * k, 22, 3), DARK);
    }
    let s = see(&c.image(), Vec::new(), Vec::new());
    let shape_at = |x: i32| s.elements.iter().find(|e| e.rect.contains_point((x, 31))).and_then(|e| e.looks_like);
    assert_eq!(shape_at(31), Some("plus"), "{:#?}", s.elements);
    assert_eq!(shape_at(100), Some("close"), "{:#?}", s.elements);
    assert_eq!(shape_at(170), Some("menu"), "{:#?}", s.elements);
    // Asked for by what they do.
    assert!(s.find("add").unwrap().element.rect.contains_point((31, 31)));
    assert!(s.find("the close button").unwrap().element.rect.contains_point((100, 31)));
    assert!(s.find("the menu icon").unwrap().element.rect.contains_point((170, 31)));
}

/// How long a full HD screen takes (run with --release --ignored).
#[test]
#[ignore]
fn full_hd_timing() {
    let mut c = Canvas::new(1920, 1080, WHITE);
    for k in 0..40 {
        c.ring(20 + 45 * k, 24, 10, DARK);
        c.word(Rect::new(20 + 45 * k, 300 + 10 * (k % 7), 30, 14), DARK);
    }
    c.photo(Rect::new(400, 400, 800, 500));
    let t = std::time::Instant::now();
    let s = see(&c.image(), Vec::new(), Vec::new());
    eprintln!("{} elements in {:?}", s.elements.len(), t.elapsed());
}

#[test]
fn a_named_link_spanning_its_icon_anchors_at_its_words() {
    // A side-menu link "Saved": the platform's box spans its icon and its word.
    let mut c = Canvas::new(400, 200, WHITE);
    c.ring(30, 50, 10, RED);
    let saved = line(&[("Saved", 60)], 42);
    c.word(saved.words[0].rect, DARK);
    let named = vec![Named { name: "Saved".into(), role: "link".into(), rect: Rect::new(10, 30, 120, 40) }];
    let s = see(&c.image(), vec![saved], named);
    let f = s.find("the icon left of Saved").unwrap();
    assert!(f.element.rect.contains_point((30, 50)), "{f:?}");
}

#[test]
fn a_dark_video_with_soft_edges_is_a_picture() {
    let mut c = Canvas::new(800, 500, WHITE);
    // A dark frame whose inside changes gently: few edges, many colours.
    for y in 100..400 {
        for x in 100..700 {
            c.set(x, y, [(x / 8) as u8, (y / 6) as u8, ((x + y) / 10) as u8]);
        }
    }
    let s = see(&c.image(), Vec::new(), Vec::new());
    let f = s.find("the picture").unwrap();
    assert!(f.element.rect.covered_by(&Rect::new(100, 100, 600, 300)) > 0.9, "{f:?}");
}

/// A binary PGM (`P5`, 8-bit) as an RGBA image's bytes: width, height, pixels.
fn pgm(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(std::str::from_utf8(&bytes[start..i]).unwrap().to_string());
    }
    assert_eq!(fields[0], "P5");
    let (w, h): (u32, u32) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    let gray = &bytes[i + 1..];
    assert_eq!(gray.len(), (w * h) as usize);
    (w, h, gray.iter().flat_map(|&g| [g, g, g, 255]).collect())
}

/// The device's own text reader reads a picture of screen-sized text, and says where each
/// word is: Windows.Media.Ocr, Vision on macOS, Tesseract on Linux. CI runs it on each.
#[test]
#[ignore = "needs the device's OCR (on Linux, tesseract-ocr)"]
fn the_devices_own_reader_reads_text_where_it_is() {
    let (w, h, rgba) = pgm(include_bytes!("ocr_fixture.pgm"));
    let image = Image::new(w, h, &rgba).unwrap();
    let mut reader = crate::native_reader().expect("this device reads text");
    let lines = reader.read(&image).unwrap();
    let text: Vec<String> = lines.iter().map(TextLine::text).collect();
    assert!(text.iter().any(|l| l.contains("Sigma reads this screen")), "{text:?}");
    assert!(text.iter().any(|l| l.contains("Save the letter")), "{text:?}");
    let word = |t: &str| lines.iter().flat_map(|l| &l.words).find(|w| w.text == t).unwrap().rect;
    // "Save" starts the second line, 15 px in, its letters 12 px tall above y = 70 (the
    // readers' boxes differ by a few pixels of margin).
    let save = word("Save");
    assert!((8..=20).contains(&save.x) && (50..=62).contains(&save.y), "{save:?}");
    assert!((28..=54).contains(&save.w) && (8..=24).contains(&save.h), "{save:?}");
    assert!(word("Sigma").y < 30 && word("letter").x > save.x + save.w, "{lines:?}");
}

#[cfg(all(target_os = "linux", feature = "native"))]
mod tesseract {
    use crate::ocr::tesseract::{languages, parse_tsv, ppm};
    use crate::{Image, Rect};

    #[test]
    fn the_users_languages_are_read_when_installed_english_too() {
        let installed = ["eng", "ell", "deu"];
        assert_eq!(languages(&installed, "el_GR.UTF-8"), "ell+eng");
        assert_eq!(languages(&installed, "de:el_GR.UTF-8:en_US.UTF-8"), "deu+ell+eng");
        assert_eq!(languages(&installed, "ja_JP.UTF-8"), "eng");
        assert_eq!(languages(&["fra"], ""), "fra");
    }

    #[test]
    fn tesseracts_table_becomes_lines_of_words_in_screen_pixels() {
        let tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n\
                   1\t1\t0\t0\t0\t0\t0\t0\t840\t180\t-1\t\n\
                   4\t1\t1\t1\t1\t0\t28\t40\t400\t30\t-1\t\n\
                   5\t1\t1\t1\t1\t1\t28\t40\t100\t30\t96.5\tSigma\n\
                   5\t1\t1\t1\t1\t2\t140\t40\t90\t30\t91\treads\n\
                   5\t1\t1\t1\t1\t3\t240\t40\t20\t30\t12\t|\n\
                   5\t1\t2\t1\t1\t1\t28\t120\t80\t28\t95\tSave\n\
                   5\t1\t2\t1\t1\t2\t120\t120\t10\t28\t90\t \n";
        let lines = parse_tsv(tsv, 2);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text(), "Sigma reads");
        assert_eq!(lines[0].words[0].rect, Rect::new(14, 20, 50, 15));
        assert_eq!(lines[1].text(), "Save");
    }

    #[test]
    fn the_picture_is_enlarged_pixel_by_pixel() {
        let rgba = [1, 2, 3, 255, 4, 5, 6, 255];
        let out = ppm(&Image::new(2, 1, &rgba).unwrap(), 2);
        let header = b"P6\n4 2\n255\n";
        assert_eq!(&out[..header.len()], header);
        let row = [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6];
        assert_eq!(&out[header.len()..], [row, row].concat());
    }
}
