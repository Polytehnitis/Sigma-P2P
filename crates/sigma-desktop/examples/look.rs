//! Looks at this computer's screen once and says what Sigma sees, without clicking anything:
//!
//! ```sh
//! cargo run --release -p sigma-desktop --example look -- "the icon left of Save" "settings"
//! ```
//!
//! Prints whether text can be read, the time the look took, the description, the text read,
//! and where each description given on the command line points.

use sigma_desktop::DesktopControl;
use sigma_vision::Question;
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut d = DesktopControl::native()?;
    println!("can read text: {}", d.can_read_text());
    let t = Instant::now();
    let (scene, origin) = d.look_closely()?;
    println!(
        "looked in {:?}: {}x{} at {origin:?}, {} elements",
        t.elapsed(),
        scene.width,
        scene.height,
        scene.elements.len()
    );
    let icons: Vec<String> =
        scene.elements.iter().filter_map(|e| e.looks_like.map(|l| format!("{l} at {:?}", e.center()))).collect();
    println!("recognised icons: {icons:?}");
    println!("\n{}", d.answer(&Question::Describe)?);
    println!("\n{}", d.answer(&Question::Read)?);
    for words in std::env::args().skip(1) {
        let (scene, (ox, oy)) = d.look_closely()?;
        match scene.find(&words) {
            Ok(f) => println!(
                "\n\"{words}\" -> {} at ({}, {}), one of {}",
                f.element.say(),
                f.point.0 + ox,
                f.point.1 + oy,
                f.of
            ),
            Err(e) => println!("\n\"{words}\" -> {e}"),
        }
    }
    Ok(())
}
