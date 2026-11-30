/// The wake word for hands-free listening: "Sigma, back up my files".
///
/// When hands-free listening is on, the microphone hears one utterance after another on this
/// device (the endpointer finds where each ends, whisper.cpp transcribes it), and only those
/// that start with the wake word are acted on. Everything else is dropped unheard. Saying the
/// wake word alone ("Sigma?") makes Sigma answer "Yes?" and take the next utterance without
/// it, as AD-CASPAR's hotword does.
class WakeWord {
  const WakeWord({this.name = 'sigma'});

  /// The wake word, lowercase.
  final String name;

  /// Words that may come before the wake word.
  static const _lead = {'hey', 'hi', 'ok', 'okay', 'hello', 'so', 'um', 'uh'};

  /// The command after the wake word ("Hey Sigma, back up my files." -> "back up my files."),
  /// '' when the wake word was said alone, or null when it was not said.
  String? command(String heard) {
    final words = heard.trim().split(RegExp(r'\s+'));
    var i = 0;
    while (i < words.length && _lead.contains(_bare(words[i]))) {
      i++;
    }
    if (i >= words.length) return null;
    var used = 0;
    if (_close(_bare(words[i]))) {
      used = 1;
    } else if (i + 1 < words.length &&
        _close(_bare(words[i]) + _bare(words[i + 1]))) {
      used = 2; // "sig ma"
    }
    if (used == 0) return null;
    final rest = words.sublist(i + used).join(' ');
    return rest.replaceFirst(RegExp(r'^[\s,.:;!?-]+'), '').trim();
  }

  static String _bare(String w) => w
      .toLowerCase()
      .replaceAll(RegExp(r"'s$"), '')
      .replaceAll(RegExp(r'[^a-z]'), '');

  /// The wake word, or one recognition slip away from it ("sigmar", "stigma").
  bool _close(String w) =>
      w.isNotEmpty && _distance(w, name) <= (name.length >= 5 ? 1 : 0);
}

int _distance(String a, String b) {
  final row = List<int>.generate(b.length + 1, (j) => j);
  for (var i = 1; i <= a.length; i++) {
    var diag = row[0];
    row[0] = i;
    for (var j = 1; j <= b.length; j++) {
      final next = [
        diag + (a[i - 1] == b[j - 1] ? 0 : 1),
        row[j] + 1,
        row[j - 1] + 1,
      ].reduce((x, y) => x < y ? x : y);
      diag = row[j];
      row[j] = next;
    }
  }
  return row[b.length];
}
