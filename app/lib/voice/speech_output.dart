import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_tts/flutter_tts.dart';

/// A voice that reads text aloud. One `speak` call says one reply.
abstract class SpeechOutput {
  /// Whether this device can speak at all.
  bool get available;

  /// Says `text`; completes when it has been said, or was stopped.
  Future<void> speak(String text);

  /// Stops speaking now.
  Future<void> stop();

  void dispose();
}

/// The operating system's own speech synthesizer, on this device: Windows (WinRT
/// SpeechSynthesizer), macOS and iOS (AVSpeechSynthesizer) and Android (TextToSpeech, with
/// an installed voice preferred over a network one). No text leaves the device on Windows,
/// macOS and iOS; on Android it does not either, as long as an offline voice is installed.
class SystemSpeechOutput implements SpeechOutput {
  SystemSpeechOutput({FlutterTts? tts})
    : _tts = supported ? (tts ?? FlutterTts()) : null;

  /// flutter_tts has no Linux implementation.
  static bool get supported =>
      !kIsWeb &&
      (Platform.isWindows ||
          Platform.isMacOS ||
          Platform.isIOS ||
          Platform.isAndroid);

  final FlutterTts? _tts;
  Future<void>? _ready;

  @override
  bool get available => supported;

  Future<void> _setUp(FlutterTts tts) async {
    // `speak` returns once the words have been said, so the caller knows when Sigma is quiet.
    await tts.awaitSpeakCompletion(true);
    if (Platform.isIOS) {
      // Keep the microphone usable after Sigma speaks (voice input records right after).
      await tts.setSharedInstance(true);
      await tts.setIosAudioCategory(
        IosTextToSpeechAudioCategory.playAndRecord,
        [
          IosTextToSpeechAudioCategoryOptions.defaultToSpeaker,
          IosTextToSpeechAudioCategoryOptions.allowBluetoothA2DP,
        ],
        IosTextToSpeechAudioMode.voicePrompt,
      );
    }
    if (Platform.isAndroid) await _preferOfflineVoice(tts);
  }

  /// Android may synthesize on a server with a network voice; pick an installed one.
  static Future<void> _preferOfflineVoice(FlutterTts tts) async {
    try {
      final language = Platform.localeName
          .replaceAll('_', '-')
          .split('.')
          .first;
      final voices = (await tts.getVoices as List?) ?? const [];
      final offline = [
        for (final v in voices)
          if (v is Map &&
              '${v['network_required']}' != '1' &&
              '${v['locale']}'.toLowerCase().startsWith(
                language.split('-').first.toLowerCase(),
              ))
            {'name': '${v['name']}', 'locale': '${v['locale']}'},
      ];
      if (offline.isEmpty) return;
      final exact = offline.where(
        (v) => v['locale']!.toLowerCase() == language.toLowerCase(),
      );
      await tts.setVoice(exact.isNotEmpty ? exact.first : offline.first);
    } catch (_) {
      // The engine's default voice still speaks.
    }
  }

  @override
  Future<void> speak(String text) async {
    final tts = _tts;
    if (tts == null || text.isEmpty) return;
    await (_ready ??= _setUp(tts));
    await tts.speak(text);
  }

  @override
  Future<void> stop() async => _tts?.stop();

  @override
  void dispose() => _tts?.stop();
}

/// Sigma's spoken replies: says each reply aloud when turned on, a newer reply cutting off an
/// older one, and remembers the choice in `settings` (a small file in Sigma's storage).
class ReplyVoice {
  ReplyVoice(this.output, {this.settings, this.enabled = true});

  final SpeechOutput output;

  /// Where the choice is saved; null keeps it for this run only.
  final File? settings;

  /// Whether replies are spoken. Off: they are only shown.
  bool enabled;

  /// True while Sigma is saying something (the avatar moves its mouth).
  final speaking = ValueNotifier(false);
  int _turn = 0;

  bool get available => output.available;

  /// Reads the saved choice, if there is one.
  Future<void> load() async {
    final file = settings;
    if (file == null || !await file.exists()) return;
    final saved = (await file.readAsString()).trim();
    if (saved == 'off') enabled = false;
    if (saved == 'on') enabled = true;
  }

  /// Turns spoken replies on or off, and saves the choice.
  Future<void> setEnabled(bool on) async {
    enabled = on;
    if (!on) await quiet();
    final file = settings;
    if (file != null) {
      await file.parent.create(recursive: true);
      await file.writeAsString(on ? 'on' : 'off');
    }
  }

  /// Says `reply` aloud, if spoken replies are on. Errors are swallowed: the reply is shown
  /// on screen anyway, and a missing voice must not break the conversation.
  Future<void> say(String reply) async {
    if (!enabled || !available) return;
    final text = spokenText(reply);
    if (text.isEmpty) return;
    final turn = ++_turn;
    try {
      await output.stop();
      if (turn != _turn) return;
      speaking.value = true;
      await output.speak(text);
    } catch (_) {
      // Shown, not said.
    } finally {
      if (turn == _turn) speaking.value = false;
    }
  }

  /// Stops speaking, such as when the user starts talking.
  Future<void> quiet() async {
    _turn++;
    speaking.value = false;
    try {
      await output.stop();
    } catch (_) {}
  }

  void dispose() {
    _turn++;
    output.dispose();
    speaking.dispose();
  }
}

/// The longest reply read out in full; longer ones stop at a sentence end before it.
const maxSpokenChars = 400;

/// A reply as it should be said: no typographic quotes or ellipses that a synthesizer reads
/// out oddly, no "tap Confirm" button talk run together, one space between words.
String spokenText(String reply) {
  var t = reply
      .replaceAll(RegExp('[“”„«»"]'), '')
      .replaceAll(RegExp('[‘’]'), "'")
      .replaceAll('…', '.')
      .replaceAll(RegExp(r'\.{2,}'), '.')
      .replaceAll(RegExp(r'[_*`#]'), ' ')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
  if (t.length <= maxSpokenChars) return t;
  final cut = t.substring(0, maxSpokenChars);
  final end = cut.lastIndexOf(RegExp(r'[.!?](\s|$)'));
  return end > 0 ? cut.substring(0, end + 1) : '$cut.';
}
