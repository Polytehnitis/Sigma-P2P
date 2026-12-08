import 'dart:io';
import 'dart:typed_data';

import 'package:app/src/rust/api/agent.dart';
import 'package:app/voice/speech_input.dart';
import 'package:app/src/rust/api/speech.dart' show SpeechEngine;
import 'package:app/voice/speech_model.dart';
import 'package:app/voice/voice_commands.dart';
import 'package:flutter_test/flutter_test.dart';

/// Records what the voice layer asks of the agent. It has no way to confirm anything,
/// just like the real [VoiceActions].
class FakeActions implements VoiceActions {
  final calls = <String>[];
  @override
  String? pendingAction;
  @override
  bool canUndo = false;
  @override
  bool desktopControl = true;
  @override
  String actionWords(String action) =>
      action.replaceFirst('desktop.', '').replaceAll('_', '-');

  @override
  ActionOutcome? lastActionOutcome;

  @override
  Future<void> setGoal(String goal) async => calls.add('goal $goal');
  @override
  Future<void> observe(
    String predicate,
    int value, {
    required double confidence,
  }) async => calls.add('observe $predicate=$value @$confidence');
  @override
  Future<void> think() async => calls.add('think');
  @override
  Future<void> feedback(double reward) async => calls.add('feedback $reward');
  @override
  Future<void> undo() async => calls.add('undo');
  @override
  Future<void> cancel() async => calls.add('cancel');
  @override
  Future<void> teach() async => calls.add('teach');
  @override
  String explain() => 'explaining';

  /// What the built-in knowledge would answer, by question.
  final answers = <String, String>{};
  @override
  Future<String?> answer(String question) async {
    calls.add('ask $question');
    return answers[question];
  }

  /// What telling would reply, by sentence (null: not a statement).
  final told = <String, String>{};
  @override
  Future<String?> tell(String sentence) async {
    calls.add('tell $sentence');
    return told[sentence];
  }
}

SpokenIntent intent(IntentKind kind, {String? predicate, int value = 0}) =>
    SpokenIntent(kind: kind, predicate: predicate, value: value);

Interpretation heard(
  SpokenIntent? i, {
  double confidence = 0.9,
  String text = 'something',
  List<ScoredIntent> alternatives = const [],
  InterpretationRoute? route,
  List<SpokenIntent> then = const [],
  String? question,
  String? followUp,
}) => Interpretation(
  normalized: text,
  intent: i,
  confidence: confidence,
  route:
      route ??
      (i == null ? InterpretationRoute.noMatch : InterpretationRoute.fastPath),
  alternatives: alternatives,
  then: then,
  question: question,
  followUp: followUp,
);

void main() {
  late FakeActions actions;
  late VoiceCommands voice;
  setUp(() {
    actions = FakeActions();
    voice = VoiceCommands(actions, stepPause: Duration.zero);
  });

  test('several commands said at once run in order', () async {
    final r = await voice.handle(
      heard(
        intent(
          IntentKind.setGoal,
          predicate: 'desktop.open(notepad)',
          value: 1,
        ),
        then: [
          intent(
            IntentKind.setGoal,
            predicate: 'desktop.type(hello)',
            value: 1,
          ),
        ],
      ),
    );
    expect(actions.calls, [
      'goal desktop.open(notepad)',
      'goal desktop.type(hello)',
    ]);
    expect(r.text, contains('open(notepad)'));
    expect(r.text, contains('type(hello)'));
  });

  test('a command missing its object is asked about, once', () async {
    final r = await voice.handle(
      heard(
        null,
        text: 'open',
        question: 'What should I open?',
        followUp: 'open',
      ),
    );
    expect(r.text, 'What should I open?');
    expect(actions.calls, isEmpty);
    expect(voice.takeFollowUp(), 'open');
    expect(voice.takeFollowUp(), isNull);
  });

  test('a spoken goal is pushed', () async {
    final r = await voice.handle(
      heard(intent(IntentKind.setGoal, predicate: 'GoalBackup', value: 1)),
    );
    expect(actions.calls, ['goal GoalBackup']);
    expect(r.text, 'OK, I will backup.');
  });

  test('observations carry the confidence they were heard with', () async {
    final o = intent(
      IntentKind.observe,
      predicate: 'SubgoalMountNAS',
      value: 1,
    );
    final sure = await voice.handle(heard(o, confidence: 0.9));
    final unsure = await voice.handle(heard(o, confidence: 0.4));
    expect(actions.calls, [
      'observe SubgoalMountNAS=1 @0.9',
      'observe SubgoalMountNAS=1 @0.4',
    ]);
    expect(sure.text, startsWith('Noted'));
    expect(unsure.text, startsWith('I think you said'));
  });

  test(
    '"yes, do it" never confirms; it points at the Confirm button',
    () async {
      actions.pendingAction = 'ActionDeleteBackups';
      final r = await voice.handle(heard(intent(IntentKind.confirmRequested)));
      expect(actions.calls, isEmpty);
      expect(r.text, contains('tap Confirm'));
      expect(r.text, contains('delete backups'));

      actions.pendingAction = null;
      final idle = await voice.handle(
        heard(intent(IntentKind.confirmRequested)),
      );
      expect(idle.text, 'Nothing is waiting for your approval.');
      expect(actions.calls, isEmpty);
    },
  );

  test('cancel and undo only act when there is something to act on', () async {
    await voice.handle(heard(intent(IntentKind.cancel)));
    await voice.handle(heard(intent(IntentKind.undo)));
    expect(actions.calls, isEmpty);
    actions
      ..pendingAction = 'ActionDeleteBackups'
      ..canUndo = true;
    await voice.handle(heard(intent(IntentKind.cancel)));
    await voice.handle(heard(intent(IntentKind.undo)));
    expect(actions.calls, ['cancel', 'undo']);
  });

  test('commands map to the agent', () async {
    await voice.handle(heard(intent(IntentKind.think)));
    await voice.handle(heard(intent(IntentKind.feedback, value: 1)));
    await voice.handle(heard(intent(IntentKind.feedback, value: 0)));
    await voice.handle(heard(intent(IntentKind.teach)));
    final e = await voice.handle(heard(intent(IntentKind.explain)));
    expect(actions.calls, ['think', 'feedback 1.0', 'feedback -1.0', 'teach']);
    expect(e.text, 'explaining');
  });

  test('no match offers the alternatives', () async {
    final alt = intent(IntentKind.setGoal, predicate: 'GoalBackup', value: 1);
    final r = await voice.handle(
      heard(null, alternatives: [ScoredIntent(intent: alt, score: 0.4)]),
    );
    expect(r.text, 'Did you mean…?');
    expect(r.suggestions, [alt]);
    expect(describeIntent(alt), 'backup');
    // "something" is not a question, so the knowledge was not asked, and it was not a
    // statement to remember either; nothing was done.
    expect(actions.calls, ['tell something']);
    final empty = await voice.handle(heard(null, text: ''));
    expect(empty.text, "I didn't catch that.");
  });

  test('PCM16 becomes floats', () {
    final bytes = Uint8List.fromList([0x00, 0x80, 0xff, 0x7f, 0x00, 0x00]);
    expect(pcm16ToFloat(bytes), [-1.0, 32767 / 32768, 0.0]);
  });

  test('the speech model is pinned and not installed until verified', () async {
    final dir = await Directory.systemTemp.createTemp('sigma-speech');
    final store = SpeechModelStore(dir, spec: SpeechModelSpec.desktop);
    expect(store.installed, isFalse);
    for (final spec in [SpeechModelSpec.desktop, SpeechModelSpec.mobile]) {
      expect(spec.url, startsWith('https://huggingface.co/'));
      expect(spec.url, endsWith('/${spec.file}'));
      expect(spec.sha256, matches(RegExp(r'^[0-9a-f]{64}$')));
      expect(spec.bytes, greaterThan(10 * 1000 * 1000));
    }
    expect(store.file.path, endsWith('/ggml-parakeet-tdt-0.6b-v3-q8_0.bin'));
    expect(SpeechModelSpec.desktop.engine, SpeechEngine.parakeet);
    expect(SpeechModelSpec.mobile.engine, SpeechEngine.whisper);
    // A partial download is not a model.
    File('${store.file.path}.part').writeAsStringSync('half');
    expect(store.installed, isFalse);
  });

  group('desktop commands', () {
    test('run at once, with no Confirm tap', () async {
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'desktop.double_click'),
          text: 'double click',
        ),
        said: 'double click',
      );
      expect(r.text, 'OK, I will double-click where the mouse pointer is.');
      expect(actions.calls, ['goal desktop.double_click']);
    });

    test('one Sigma only guessed waits for the Confirm tap', () async {
      // The app holds back a desktop command it did not read from the user's own words.
      actions.pendingAction = 'desktop.double_click';
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'desktop.double_click'),
          text: 'dubble clik',
          route: InterpretationRoute.inference,
        ),
        said: 'dubble clik',
      );
      expect(r.text, 'To let me double-click, tap Confirm.');
    });

    test('say honestly when the action did not work', () async {
      actions.lastActionOutcome = const ActionOutcome(
        ok: false,
        message:
            'I tried to open "notepad" through the system\'s search, but no window for it appeared',
      );
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'desktop.open(notepad)'),
          text: 'open notepad',
        ),
        said: 'open notepad',
      );
      expect(r.text, startsWith('Sorry, I tried to open "notepad"'));
      expect(r.text, isNot(contains('OK')));
    });

    test('say what was seen when it worked', () async {
      actions.lastActionOutcome = const ActionOutcome(
        ok: true,
        message: 'opened "notepad": I can see "Untitled - Notepad" open',
      );
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'desktop.open(notepad)'),
          text: 'open notepad',
        ),
        said: 'open notepad',
      );
      expect(
        r.text,
        'Done: opened "notepad": I can see "Untitled - Notepad" open.',
      );
    });

    test('ask for desktop control when it is off', () async {
      actions.desktopControl = false;
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'desktop.open(notepad)'),
          text: 'open notepad',
        ),
        said: 'open notepad',
      );
      expect(r.text, contains('Let Sigma use my mouse and keyboard'));
      expect(actions.calls, isEmpty);
    });
  });

  group('general questions', () {
    test('are answered from the knowledge, as said', () async {
      actions.answers['What is 47 plus 38?'] = '47 plus 38 is 85.';
      final r = await voice.handle(
        heard(null, text: 'what is 47 plus 38'),
        said: 'What is 47 plus 38?',
      );
      expect(r.text, '47 plus 38 is 85.');
      expect(actions.calls, ['ask What is 47 plus 38?']);
    });

    test('commands come first: "what next?" thinks, without asking', () async {
      actions.answers['what next?'] = 'Next is a concept.';
      final r = await voice.handle(
        heard(intent(IntentKind.think), text: 'what next'),
        said: 'what next?',
      );
      expect(r.text, 'Let me think.');
      expect(actions.calls, ['think']);
    });

    test('a guessed reading gives way to an answer', () async {
      actions.answers['can I fill a mug?'] = 'Yes, a mug is fillable.';
      final r = await voice.handle(
        heard(
          intent(IntentKind.observe, predicate: 'SubgoalFill', value: 1),
          route: InterpretationRoute.inference,
          text: 'can i fill a mug',
        ),
        said: 'can I fill a mug?',
      );
      expect(r.text, 'Yes, a mug is fillable.');
      expect(actions.calls, ['ask can I fill a mug?']);
    });

    test('a guessed reading stands when the knowledge has no answer', () async {
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'GoalBackup', value: 1),
          route: InterpretationRoute.inference,
          text: 'can you save my stuff',
        ),
        said: 'can you save my stuff?',
      );
      expect(r.text, 'OK, I will backup.');
      expect(actions.calls, ['ask can you save my stuff?', 'goal GoalBackup']);
    });

    test('a guessed goal that is not a question is not asked', () async {
      actions.answers['clean the desk'] = 'A desk is a kind of furniture.';
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'GoalTidyDesk', value: 1),
          route: InterpretationRoute.inference,
          text: 'clean the desk',
        ),
        said: 'clean the desk',
      );
      expect(r.text, 'OK, I will tidy desk.');
      expect(actions.calls, ['goal GoalTidyDesk']);
    });

    test('a guessed goal is done, not remembered as a fact', () async {
      // Telling would take the command for a fact, and nothing would run.
      actions.told['Turn off the lights.'] = 'Got it: Turn off the lights.';
      final r = await voice.handle(
        heard(
          intent(IntentKind.setGoal, predicate: 'GoalLightsOff', value: 1),
          route: InterpretationRoute.inference,
          text: 'turn off the lights',
        ),
        said: 'Turn off the lights.',
      );
      expect(r.text, 'OK, I will lights off.');
      expect(actions.calls, ['goal GoalLightsOff']);
    });

    test('a statement is remembered, not guessed at', () async {
      actions.told['Cuba is a hostile nation.'] =
          'Got it: Cuba is a hostile nation.';
      final r = await voice.handle(
        heard(
          intent(IntentKind.observe, predicate: 'Hostile', value: 1),
          route: InterpretationRoute.inference,
          text: 'cuba is a hostile nation',
        ),
        said: 'Cuba is a hostile nation.',
      );
      expect(r.text, 'Got it: Cuba is a hostile nation.');
      expect(actions.calls, ['tell Cuba is a hostile nation.']);
    });

    test('a routine or a dated statement is told, not asked', () async {
      actions.told['When the NAS is mounted, back up my files.'] = 'OK.';
      final r = await voice.handle(
        heard(null, text: 'when the nas is mounted back up my files'),
        said: 'When the NAS is mounted, back up my files.',
      );
      expect(r.text, 'OK.');
      expect(actions.calls, [
        'tell When the NAS is mounted, back up my files.',
      ]);
      actions.calls.clear();
      // Not a statement after all: then it is asked.
      actions.answers['What is 47 plus 38.'] = '85.';
      final a = await voice.handle(
        heard(null, text: 'what is 47 plus 38'),
        said: 'What is 47 plus 38.',
      );
      expect(a.text, '85.');
      expect(actions.calls, [
        'tell What is 47 plus 38.',
        'ask What is 47 plus 38.',
      ]);
      expect(
        looksLikeStatement('When the door opens, water the plants'),
        isTrue,
      );
      expect(looksLikeStatement('When did Obama become president?'), isFalse);
      expect(looksLikeStatement('when is the meeting'), isFalse);
    });

    test('a question about it is asked, not told', () async {
      actions.answers['Is Cuba hostile?'] = 'Yes.';
      final r = await voice.handle(
        heard(null, text: 'is cuba hostile'),
        said: 'Is Cuba hostile?',
      );
      expect(r.text, 'Yes.');
      expect(actions.calls, ['ask Is Cuba hostile?']);
    });

    test('a command still comes first', () async {
      actions.told['the nas is mounted'] = 'Got it.';
      await voice.handle(
        heard(
          intent(IntentKind.observe, predicate: 'SubgoalMountNAS', value: 1),
          route: InterpretationRoute.fastPath,
          text: 'the nas is mounted',
        ),
        said: 'the nas is mounted',
      );
      expect(actions.calls.first, startsWith('observe SubgoalMountNAS=1'));
    });

    test('"write …" asks for code in the chat, it is not remembered', () async {
      const ask = 'Write a Python function that reverses a string.';
      actions.answers[ask] = 'Here is Python code …';
      final r = await voice.handle(heard(null, text: ask), said: ask);
      expect(r.text, 'Here is Python code …');
      expect(actions.calls, ['ask $ask']);
      expect(looksLikeStatement(ask), isFalse);
      expect(looksLikeQuestion('write fizzbuzz in c++'), isTrue);
      expect(looksLikeQuestion('Sigma, profile bench.c 3 times'), isTrue);
    });

    test('what counts as a question', () {
      for (final q in [
        'What is a fork',
        'can I fill a mug',
        'Hey Sigma, who is a CS research faculty',
        'subtract 98 from 125',
        '47 plus 38',
        'list my Documents folder',
        'read the folder names',
        'a dog?',
        'google the speed of light',
        'look up Ada Lovelace',
        'search Google for Marie Curie',
      ]) {
        expect(looksLikeQuestion(q), isTrue, reason: q);
      }
      for (final s in [
        'clean the desk',
        'back up my files',
        'the nas is mounted',
        '',
      ]) {
        expect(looksLikeQuestion(s), isFalse, reason: s);
      }
    });

    test('greetings and "who are you" get a reply', () async {
      final hi = await voice.handle(heard(null, text: 'hello sigma'));
      expect(hi.text, startsWith('Hello!'));
      final who = await voice.handle(heard(null, text: 'who are you'));
      expect(who.text, startsWith("I'm Sigma"));
    });

    test('nothing known is still not understood', () async {
      final r = await voice.handle(heard(null, text: 'what is love'));
      expect(r.text, contains("don't understand"));
    });
  });
}
