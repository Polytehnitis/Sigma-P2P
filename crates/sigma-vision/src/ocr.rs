//! Reading text on the device. Windows has OCR built in (`Windows.Media.Ocr`, the engine the
//! Snipping Tool and Photos use): it reads in the user's own languages, with no model to
//! download and nothing sent anywhere. Other systems have no reader here yet.

use crate::TextReader;

/// This device's own text reader, if it has one.
pub fn native_reader() -> Option<Box<dyn TextReader>> {
    #[cfg(all(windows, feature = "native"))]
    return windows_ocr::WindowsOcr::new().ok().map(|r| Box::new(r) as Box<dyn TextReader>);
    #[allow(unreachable_code)]
    None
}

#[cfg(all(windows, feature = "native"))]
mod windows_ocr {
    use crate::{Image, Rect, TextLine, TextReader, Word};
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;

    /// Small screen text reads better enlarged: images narrower than this are read at twice
    /// their size.
    const ENLARGE_BELOW: u32 = 2200;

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
