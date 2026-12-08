#!/usr/bin/env python3
"""A small GTK window for the Linux desktop tests: a button that writes "pressed" to the
file named first, a check box, a text box and a password box.

    python3 gtk_window.py OUT_FILE [TITLE]
"""

import sys

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk  # noqa: E402

out = sys.argv[1]
title = sys.argv[2] if len(sys.argv) > 2 else "Sigma Fixture"

window = Gtk.Window(title=title)
window.set_default_size(420, 260)
window.move(60, 60)
window.connect("destroy", Gtk.main_quit)

box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=16)
window.add(box)

button = Gtk.Button(label="Press me")


def pressed(_):
    with open(out, "a") as f:
        f.write("pressed\n")


button.connect("clicked", pressed)
box.pack_start(button, False, False, 0)
box.pack_start(Gtk.CheckButton(label="Remember"), False, False, 0)

text = Gtk.Entry()
text.set_placeholder_text("Notes")
box.pack_start(text, False, False, 0)

secret = Gtk.Entry()
secret.set_visibility(False)
secret.set_placeholder_text("Password")
box.pack_start(secret, False, False, 0)

window.show_all()
Gtk.main()
