//! macOS: the Vision framework's text recognition (the engine of Live Text), on the device,
//! with no model to download. Each word's box is asked of Vision too, so "click Save" lands
//! on the word and not on the middle of its line.

use crate::{Image, Rect, TextLine, TextReader, Word};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::NSObjectProtocol;
use objc2::{sel, AnyThread};
use objc2_core_foundation::{CFData, CFRetained, CGRect};
use objc2_core_graphics::{
    CGBitmapInfo, CGColorRenderingIntent, CGColorSpace, CGDataProvider, CGImage, CGImageAlphaInfo,
};
use objc2_foundation::{NSArray, NSDictionary, NSRange};
use objc2_vision::{
    VNImageRequestHandler, VNRecognizeTextRequest, VNRecognizedText, VNRequest, VNRequestTextRecognitionLevel,
};

pub(crate) struct VisionOcr;

impl VisionOcr {
    pub(crate) fn new() -> Self {
        Self
    }
}

impl TextReader for VisionOcr {
    fn read(&mut self, image: &Image) -> Result<Vec<TextLine>, String> {
        autoreleasepool(|_| read(image))
    }
}

/// The image as a CGImage (RGBA, the alpha left out).
fn cg_image(image: &Image) -> Option<CFRetained<CGImage>> {
    let (w, h) = (image.width as usize, image.height as usize);
    let data = CFData::from_bytes(image.rgba.get(..w * h * 4)?);
    let provider = CGDataProvider::with_cf_data(Some(&data))?;
    let space = CGColorSpace::new_device_rgb()?;
    // SAFETY: the provider holds w * h * 4 bytes, as the sizes given say; no decode array.
    unsafe {
        CGImage::new(
            w,
            h,
            8,
            32,
            w * 4,
            Some(&space),
            CGBitmapInfo(CGImageAlphaInfo::NoneSkipLast.0),
            Some(&provider),
            std::ptr::null(),
            false,
            CGColorRenderingIntent::RenderingIntentDefault,
        )
    }
}

/// Vision's box (0 to 1, from the bottom-left corner) in image pixels.
fn to_pixels(r: CGRect, w: f64, h: f64) -> Rect {
    let x = (r.origin.x * w).round() as i32;
    let y = ((1.0 - r.origin.y - r.size.height) * h).round() as i32;
    Rect::new(x, y, (r.size.width * w).round().max(1.0) as i32, (r.size.height * h).round().max(1.0) as i32)
}

/// The words of `line`, each with where it starts and how long it is in UTF-16 units (as
/// NSString counts).
pub(crate) fn words_utf16(line: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    let mut word: Option<(String, usize)> = None;
    for c in line.chars() {
        if c.is_whitespace() {
            if let Some((w, start)) = word.take() {
                out.push((w, start, at - start));
            }
        } else {
            word.get_or_insert_with(|| (String::new(), at)).0.push(c);
        }
        at += c.len_utf16();
    }
    if let Some((w, start)) = word {
        out.push((w, start, at - start));
    }
    out
}

fn word_box(text: &VNRecognizedText, start: usize, len: usize) -> Option<CGRect> {
    // SAFETY: the range lies inside the recognized string.
    let found = unsafe { text.boundingBoxForRange_error(NSRange::new(start, len)) }.ok()?;
    // SAFETY: a plain getter.
    Some(unsafe { found.boundingBox() })
}

fn read(image: &Image) -> Result<Vec<TextLine>, String> {
    let fail = |why: &str| format!("I can't read the screen's text: {why}");
    let cg = cg_image(image).ok_or_else(|| fail("the picture can't be made"))?;
    let request = VNRecognizeTextRequest::new();
    request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
    request.setUsesLanguageCorrection(true);
    // macOS 13 and later: the language is found on its own (else English).
    if request.respondsToSelector(sel!(setAutomaticallyDetectsLanguage:)) {
        request.setAutomaticallyDetectsLanguage(true);
    }
    // SAFETY: no options, so none of the wrong type.
    let handler = unsafe {
        VNImageRequestHandler::initWithCGImage_options(VNImageRequestHandler::alloc(), &cg, &NSDictionary::new())
    };
    let as_request: &VNRequest = &request;
    let requests: Retained<NSArray<VNRequest>> = NSArray::from_slice(&[as_request]);
    handler.performRequests_error(&requests).map_err(|e| fail(&e.localizedDescription().to_string()))?;
    let (w, h) = (f64::from(image.width), f64::from(image.height));
    let mut lines = Vec::new();
    for observation in request.results().unwrap_or_default().iter() {
        let Some(text) = observation.topCandidates(1).firstObject() else { continue };
        let line = text.string().to_string();
        // SAFETY: a plain getter.
        let whole = unsafe { observation.boundingBox() };
        let words: Vec<Word> = words_utf16(&line)
            .into_iter()
            .map(|(word, start, len)| {
                let rect = to_pixels(word_box(&text, start, len).unwrap_or(whole), w, h);
                Word { text: word, rect }
            })
            .collect();
        if !words.is_empty() {
            lines.push(TextLine { words });
        }
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_counted_as_nsstring_counts() {
        assert_eq!(
            words_utf16("Save  ένα 😀x"),
            [("Save".to_string(), 0, 4), ("ένα".to_string(), 6, 3), ("😀x".to_string(), 10, 3)]
        );
        let r = to_pixels(
            CGRect::new(objc2_core_foundation::CGPoint::new(0.1, 0.5), objc2_core_foundation::CGSize::new(0.2, 0.25)),
            100.0,
            200.0,
        );
        assert_eq!(r, Rect::new(10, 50, 20, 50));
    }
}
