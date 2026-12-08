//! Reading text on the device, with nothing sent anywhere:
//!
//! * Windows has OCR built in (`Windows.Media.Ocr`, the engine the Snipping Tool and Photos
//!   use): it reads in the user's own languages, with no model to download.
//! * macOS has it in the Vision framework (the engine of Live Text).
//! * Linux reads with Tesseract, when it is installed (`tesseract-ocr` and the language packs
//!   of the user's languages, e.g. `tesseract-ocr-ell` for Greek).

use crate::TextReader;

/// This device's own text reader, if it has one.
pub fn native_reader() -> Option<Box<dyn TextReader>> {
    #[cfg(all(windows, feature = "native"))]
    return windows_ocr::WindowsOcr::new().ok().map(|r| Box::new(r) as Box<dyn TextReader>);
    #[cfg(all(target_os = "macos", feature = "native"))]
    return Some(Box::new(crate::vision_ocr::VisionOcr::new()));
    #[cfg(all(target_os = "linux", feature = "native"))]
    return tesseract::Tesseract::new().ok().map(|r| Box::new(r) as Box<dyn TextReader>);
    #[allow(unreachable_code)]
    None
}

/// Small screen text reads better enlarged: images narrower than this are read at twice
/// their size.
#[cfg(all(feature = "native", any(windows, target_os = "linux")))]
const ENLARGE_BELOW: u32 = 2200;

/// Tesseract, run as a program: the image goes in on its standard input, the words and their
/// boxes come out as a table.
#[cfg(all(target_os = "linux", feature = "native"))]
pub(crate) mod tesseract {
    use super::ENLARGE_BELOW;
    use crate::{Image, Rect, TextLine, TextReader, Word};
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// The longest one reading may take.
    const TIMEOUT: Duration = Duration::from_secs(60);
    /// Words read with less confidence than this (0 to 100) are left out: they are mostly
    /// icons taken for letters.
    const MIN_CONFIDENCE: f32 = 30.0;
    /// The screen's dots per inch, as Tesseract is told (it can't tell from a bare image).
    const SCREEN_DPI: u32 = 96;

    /// Tesseract's names of the languages people set their desktop to.
    const LANGUAGES: [(&str, &str); 28] = [
        ("en", "eng"),
        ("el", "ell"),
        ("de", "deu"),
        ("fr", "fra"),
        ("es", "spa"),
        ("it", "ita"),
        ("pt", "por"),
        ("nl", "nld"),
        ("ru", "rus"),
        ("pl", "pol"),
        ("tr", "tur"),
        ("sv", "swe"),
        ("da", "dan"),
        ("nb", "nor"),
        ("no", "nor"),
        ("fi", "fin"),
        ("cs", "ces"),
        ("hu", "hun"),
        ("ro", "ron"),
        ("uk", "ukr"),
        ("bg", "bul"),
        ("ja", "jpn"),
        ("zh", "chi_sim"),
        ("ko", "kor"),
        ("ar", "ara"),
        ("he", "heb"),
        ("hi", "hin"),
        ("ca", "cat"),
    ];

    pub(crate) struct Tesseract {
        program: String,
        /// `eng+ell`: the user's languages that are installed.
        languages: String,
    }

    impl Tesseract {
        /// Finds Tesseract (or the program `SIGMA_TESSERACT` names) and the user's languages
        /// among those installed.
        pub(crate) fn new() -> Result<Self, String> {
            let program = std::env::var("SIGMA_TESSERACT").unwrap_or_else(|_| "tesseract".into());
            let out = Command::new(&program)
                .arg("--list-langs")
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("Tesseract is not installed ({e})"))?;
            let listed = String::from_utf8_lossy(&out.stdout);
            let installed: Vec<&str> =
                listed.lines().skip(1).map(str::trim).filter(|l| !l.is_empty() && *l != "osd").collect();
            if !out.status.success() || installed.is_empty() {
                return Err("Tesseract has no languages installed".into());
            }
            let wanted = ["LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG"]
                .iter()
                .filter_map(|v| std::env::var(v).ok())
                .collect::<Vec<_>>()
                .join(":");
            Ok(Self { program, languages: languages(&installed, &wanted) })
        }
    }

    /// The installed languages the locale settings `wanted` ask for ("el_GR.UTF-8:en"),
    /// English always among them when installed; the first installed when none is.
    pub(crate) fn languages(installed: &[&str], wanted: &str) -> String {
        let mut out: Vec<&str> = Vec::new();
        for code in wanted.split(':').chain(["en"]) {
            let short = code.split(['_', '.', '@', '-']).next().unwrap_or("").to_lowercase();
            if let Some((_, t)) = LANGUAGES.iter().find(|(iso, _)| *iso == short) {
                if installed.contains(t) && !out.contains(t) {
                    out.push(t);
                }
            }
        }
        if out.is_empty() {
            out.push(installed[0]);
        }
        out.join("+")
    }

    /// The image as a binary PPM, enlarged `scale` times (each pixel repeated).
    pub(crate) fn ppm(image: &Image, scale: u32) -> Vec<u8> {
        let (w, h, s) = (image.width as usize, image.height as usize, scale as usize);
        let mut out = format!("P6\n{} {}\n255\n", w * s, h * s).into_bytes();
        let header = out.len();
        out.reserve(w * h * s * s * 3);
        for y in 0..h {
            let start = out.len();
            for x in 0..w {
                let i = (y * w + x) * 4;
                for _ in 0..s {
                    out.extend_from_slice(&image.rgba[i..i + 3]);
                }
            }
            for _ in 1..s {
                out.extend_from_within(start..start + w * s * 3);
            }
        }
        debug_assert_eq!(out.len(), header + w * h * s * s * 3);
        out
    }

    /// The lines of Tesseract's table (`tsv`), its pixels divided by `scale`.
    pub(crate) fn parse_tsv(tsv: &str, scale: i32) -> Vec<TextLine> {
        let mut lines: Vec<((u32, u32, u32, u32), TextLine)> = Vec::new();
        for row in tsv.lines().skip(1) {
            let cols: Vec<&str> = row.splitn(12, '\t').collect();
            let [level, page, block, par, line, _word, left, top, width, height, conf, text] = cols[..] else {
                continue;
            };
            let text = text.trim();
            let num = |s: &str| s.trim().parse::<i32>().ok();
            if level != "5" || text.is_empty() || conf.trim().parse::<f32>().map_or(true, |c| c < MIN_CONFIDENCE) {
                continue;
            }
            let (Some(x), Some(y), Some(w), Some(h)) = (num(left), num(top), num(width), num(height)) else { continue };
            let key = |s: &str| s.trim().parse::<u32>().unwrap_or(0);
            let key = (key(page), key(block), key(par), key(line));
            let rect = Rect::new(x / scale, y / scale, (w / scale).max(1), (h / scale).max(1));
            let word = Word { text: text.to_string(), rect };
            match lines.last_mut() {
                Some((k, l)) if *k == key => l.words.push(word),
                _ => lines.push((key, TextLine { words: vec![word] })),
            }
        }
        lines.into_iter().map(|(_, l)| l).collect()
    }

    impl TextReader for Tesseract {
        fn read(&mut self, image: &Image) -> Result<Vec<TextLine>, String> {
            let scale = if image.width < ENLARGE_BELOW { 2 } else { 1 };
            let ppm = ppm(image, scale);
            let dpi = (SCREEN_DPI * scale).to_string();
            let mut child = Command::new(&self.program)
                .args(["stdin", "stdout", "-l", &self.languages, "--dpi", &dpi, "--psm", "11", "tsv"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .map_err(|e| format!("I can't read the screen's text: {e}"))?;
            let mut stdin = child.stdin.take().expect("piped");
            let writer = std::thread::spawn(move || stdin.write_all(&ppm));
            let mut stdout = child.stdout.take().expect("piped");
            let reader = std::thread::spawn(move || {
                let mut out = String::new();
                stdout.read_to_string(&mut out).map(|_| out)
            });
            let mut stderr = child.stderr.take().expect("piped");
            let errors = std::thread::spawn(move || {
                let mut out = String::new();
                let _ = stderr.read_to_string(&mut out);
                out
            });
            let start = Instant::now();
            let status = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break status,
                    Ok(None) if start.elapsed() < TIMEOUT => std::thread::sleep(Duration::from_millis(20)),
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("reading the screen's text took too long".into());
                    }
                }
            };
            let _ = writer.join();
            let tsv = reader.join().map_err(|_| "the text reader failed")?.map_err(|e| e.to_string())?;
            if !status.success() {
                let why = errors.join().unwrap_or_default();
                return Err(format!("I can't read the screen's text: {}", why.trim()));
            }
            Ok(parse_tsv(&tsv, scale as i32))
        }
    }
}

#[cfg(all(windows, feature = "native"))]
mod windows_ocr {
    use crate::{Image, Rect, TextLine, TextReader, Word};
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;

    use super::ENLARGE_BELOW;

    pub(super) struct WindowsOcr {
        engine: OcrEngine,
        max_side: u32,
    }

    // The engine is an agile WinRT object: usable from any thread.
    unsafe impl Send for WindowsOcr {}

    fn err(e: windows::core::Error) -> String {
        format!("I can't read the screen's text: {}", e.message())
    }

    impl WindowsOcr {
        pub(super) fn new() -> Result<Self, String> {
            // The languages in the user's Windows settings; English when none can be read.
            let engine = OcrEngine::TryCreateFromUserProfileLanguages().map_err(err)?;
            let max_side = OcrEngine::MaxImageDimension().map_err(err)?;
            Ok(Self { engine, max_side })
        }
    }

    impl TextReader for WindowsOcr {
        fn read(&mut self, image: &Image) -> Result<Vec<TextLine>, String> {
            let (w, h) = (image.width, image.height);
            let scale = if w < ENLARGE_BELOW && w * 2 <= self.max_side && h * 2 <= self.max_side { 2 } else { 1 };
            if w * scale > self.max_side || h * scale > self.max_side {
                return Err(format!("the screen is too large to read ({w}x{h})"));
            }
            let bgra = to_bgra(image, scale);
            let writer = DataWriter::new().map_err(err)?;
            writer.WriteBytes(&bgra).map_err(err)?;
            let buffer = writer.DetachBuffer().map_err(err)?;
            let bitmap = SoftwareBitmap::CreateCopyFromBuffer(
                &buffer,
                BitmapPixelFormat::Bgra8,
                (w * scale) as i32,
                (h * scale) as i32,
            )
            .map_err(err)?;
            let result = self.engine.RecognizeAsync(&bitmap).map_err(err)?.join().map_err(err)?;
            let s = scale as f32;
            let mut lines = Vec::new();
            for line in result.Lines().map_err(err)? {
                let mut words = Vec::new();
                for word in line.Words().map_err(err)? {
                    let r = word.BoundingRect().map_err(err)?;
                    let text = word.Text().map_err(err)?.to_string();
                    let rect = Rect::new(
                        (r.X / s).round() as i32,
                        (r.Y / s).round() as i32,
                        (r.Width / s).round().max(1.0) as i32,
                        (r.Height / s).round().max(1.0) as i32,
                    );
                    words.push(Word { text, rect });
                }
                if !words.is_empty() {
                    lines.push(TextLine { words });
                }
            }
            Ok(lines)
        }
    }

    /// The image as BGRA, enlarged `scale` times (each pixel repeated: sharp edges read best).
    fn to_bgra(image: &Image, scale: u32) -> Vec<u8> {
        let (w, h, s) = (image.width as usize, image.height as usize, scale as usize);
        let mut out = vec![0u8; w * h * s * s * 4];
        let row_len = w * s * 4;
        for y in 0..h {
            let row = &mut out[y * s * row_len..(y * s + 1) * row_len];
            for x in 0..w {
                let i = (y * w + x) * 4;
                let px = [image.rgba[i + 2], image.rgba[i + 1], image.rgba[i], 255];
                for k in 0..s {
                    row[(x * s + k) * 4..(x * s + k) * 4 + 4].copy_from_slice(&px);
                }
            }
            for k in 1..s {
                let (done, rest) = out.split_at_mut((y * s + k) * row_len);
                rest[..row_len].copy_from_slice(&done[y * s * row_len..(y * s + 1) * row_len]);
            }
        }
        out
    }
}
