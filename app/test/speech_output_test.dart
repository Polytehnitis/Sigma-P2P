import 'dart:async';
import 'dart:io';

import 'package:app/avatar/avatar_mood.dart';
import 'package:app/avatar/avatar_view.dart';
import 'package:app/voice/speech_output.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

/// A voice that records what it was asked to say; each speak lasts until `finish` or `stop`.
class FakeSpeechOutput implements SpeechOutput {
  FakeSpeechOutput({this.available = true, this.fails = false});

  @override
  final bool available;
  final bool fails;
  final said = <String>[];
  int stops = 0;
  bool disposed = false;
  Completer<void>? _current;

  @override
  Future<void> speak(String text) {
    if (fails) return Future.error(StateError('no voice'));
    said.add(text);
    return (_current = Completer<void>()).future;
  }

  void finish() => _current?.complete();

  @override
  Future<void> stop() async {
    stops++;
    final c = _current;
    _current = null;
    if (c != null && !c.isCompleted) c.complete();
  }

  @override
  void dispose() => disposed = true;
}

void main() {
  group('spokenText', () {
    test('drops quotes and ellipses a synthesizer reads oddly', () {
      expect(
        spokenText('I heard “back up my files”…  Done!'),
        'I heard back up my files. Done!',
      );
      expect(spokenText('It’s *fine*'), "It's fine");
    });

    test('a long reply stops at a sentence end', () {
      final long = '${'This is one sentence. ' * 30}End';
      final t = spokenText(long);
      expect(t.length, lessThanOrEqualTo(maxSpokenChars));
      expect(t, endsWith('sentence.'));
    });
  });

  group('ReplyVoice', () {
    test('says the reply and reports when it is speaking', () async {
      final out = FakeSpeechOutput();
      final voice = ReplyVoice(out);
      final saying = voice.say('Backing up your files.');
      await Future<void>.delayed(Duration.zero);
      expect(out.said, ['Backing up your files.']);
      expect(voice.speaking.value, isTrue);
      out.finish();
      await saying;
      expect(voice.speaking.value, isFalse);
    });

    test('a newer reply cuts off an older one', () async {
      final out = FakeSpeechOutput();
      final voice = ReplyVoice(out);
      final first = voice.say('First.');
      await Future<void>.delayed(Duration.zero);
      final second = voice.say('Second.');
      await first;
      await Future<void>.delayed(Duration.zero);
      // The first one ending does not mark Sigma quiet: the second is being said.
      expect(voice.speaking.value, isTrue);
      expect(out.said, ['First.', 'Second.']);
      out.finish();
      await second;
      expect(voice.speaking.value, isFalse);
    });

    test('quiet stops speaking (the user starts talking)', () async {
      final out = FakeSpeechOutput();
      final voice = ReplyVoice(out);
      final saying = voice.say('A long answer.');
      await Future<void>.delayed(Duration.zero);
      await voice.quiet();
      await saying;
      expect(voice.speaking.value, isFalse);
      expect(out.stops, greaterThanOrEqualTo(2));
    });

    test('says nothing when turned off or without a voice', () async {
      final off = FakeSpeechOutput();
      await ReplyVoice(off, enabled: false).say('Hello.');
      expect(off.said, isEmpty);

      final none = FakeSpeechOutput(available: false);
      await ReplyVoice(none).say('Hello.');
      expect(none.said, isEmpty);
    });

    test('a failing voice does not throw: the reply is still shown', () async {
      final voice = ReplyVoice(FakeSpeechOutput(fails: true));
      await voice.say('Hello.');
      expect(voice.speaking.value, isFalse);
    });

    test('the choice is saved and read back', () async {
      final dir = await Directory.systemTemp.createTemp('sigma-voice');
      addTearDown(() => dir.delete(recursive: true));
      final file = File('${dir.path}/sigma/speak_replies');

      final fresh = ReplyVoice(FakeSpeechOutput(), settings: file);
      await fresh.load();
      expect(fresh.enabled, isTrue, reason: 'on by default');

      await fresh.setEnabled(false);
      final again = ReplyVoice(FakeSpeechOutput(), settings: file);
      await again.load();
      expect(again.enabled, isFalse);
    });
  });

  testWidgets('the avatar talks while speaking and offers Answer aloud', (
    tester,
  ) async {
    bool? changed;
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Center(
            child: SigmaAvatar(
              mood: AvatarMood.of(null, online: true),
              speaking: true,
              speakReplies: true,
              onSpeakRepliesChanged: (v) => changed = v,
              onThink: () {},
            ),
          ),
        ),
      ),
    );
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 50));
    }
    expect(tester.takeException(), isNull);

    await tester.tapAt(
      tester.getTopLeft(find.byKey(const Key('avatar-body'))) +
          const Offset(20, 20),
      buttons: kSecondaryButton,
    );
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    await tester.tap(
      find.ancestor(
        of: find.text('Answer aloud'),
        matching: find.byWidgetPredicate((w) => w is PopupMenuEntry),
      ),
    );
    for (var i = 0; i < 10; i++) {
      await tester.pump(const Duration(milliseconds: 100));
    }
    expect(changed, isFalse);
  });
}
