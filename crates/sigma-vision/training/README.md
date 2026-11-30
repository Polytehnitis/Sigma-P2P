# Training the icon recognizer

`src/icons.bin` (85 KB) is a small CNN that names 47 common icon shapes (`classes.py`,
`icons::SHAPES`) or "something else". It was trained on icons rendered from open icon fonts:

| Set | Licence | Files (put them in `fonts/`, or point `ICON_FONTS` at them) |
| --- | --- | --- |
| Microsoft Fluent System Icons | MIT | `FluentSystemIcons-{Regular,Filled}.{ttf,json}` (github.com/microsoft/fluentui-system-icons, `fonts/`) |
| Google Material Icons | Apache 2.0 | `MaterialIcons-Regular.{ttf,codepoints}`, `MaterialIconsOutlined-Regular.{otf,codepoints}` (github.com/google/material-design-icons, `font/`) |
| Bootstrap Icons | MIT | `bootstrap-icons.{woff,json}` (github.com/twbs/icons, `font/`) |
| Font Awesome Free 6 | CC BY 4.0 (icons) | `fa-solid-900.ttf`, `fa-regular-400.ttf`, `icons.json` (github.com/FortAwesome/Font-Awesome, 6.x) |

No icon is shipped, only the trained weights. "Something else" is made of every other icon in
those sets whose name does not suggest one of the 47 shapes, letters and digits in DejaVu,
Inter and FreeSans, and plain filled circles and rectangles.

Each sample is drawn at 11 to 40 pixels in random colours (some with noise, some thickened),
and turned into the network's 24x24 input by exactly the steps `icons.rs` takes on the screen.

```sh
pip install torch numpy pillow
python build.py 1500 30000          # data.npz: 1,500 per shape, 30,000 "something else"
python train.py 12                  # net.pt; 98.8% on held-out samples
python export.py                     # icons.bin (8-bit weights) and test fixtures
```

`EXCLUDE=bs OUT=data_nobs.npz python build.py` leaves the Bootstrap set out and writes
`holdout.npz` from it; trained without it, the network named 69% of Bootstrap's icons at
confidence 0.5 and every one of those was right.
