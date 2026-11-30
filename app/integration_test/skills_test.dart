import 'dart:io';

import 'package:app/src/rust/api/agent.dart';
import 'package:app/src/rust/api/skills.dart';
import 'package:app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

/// Skills Sigma learns by itself, through the FFI: told, run, noticed, renamed, forgotten.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async => await RustLib.init());

  test('Sigma learns skills it was told, and ones it noticed', () async {
    final dir = await Directory.systemTemp.createTemp('sigma-skills');
    await initAgent(
      storageDir: dir.path,
      swarmPassphrase: 'skills-test-${DateTime.now().microsecondsSinceEpoch}',
      bootstrapPeers: const [],
    );
    expect(await learnedSkills(), isEmpty);
    expect(await skillUtterance(text: 'what is a fork?'), isNull);

    // Told: the steps are commands Sigma already understands.
    var reply = (await skillUtterance(
      text: 'To nudge the page, scroll down 2, wait half a second, then scroll up 2.',
    ))!;
    expect(reply.text, startsWith('Got it!'));
    expect(reply.changed, isTrue);
    final skills = await learnedSkills();
    expect(skills.single.name, 'nudge the page');
    expect(skills.single.how, 'told');
    expect(skills.single.steps, contains('scroll down 2 line(s)'));

    // A step Sigma can't do yet is named.
    reply = (await skillUtterance(
      text: "Here's how to cook: scroll down, fly to the moon",
    ))!;
    expect(reply.text, contains('fly to the moon'));

    // Running it needs the mouse and keyboard, which are off at every start.
    reply = (await skillUtterance(text: 'nudge the page'))!;
    expect(reply.run, isEmpty);
    expect(reply.text, contains('turn on'));
    await setDesktopControl(enabled: true);
    reply = (await skillUtterance(text: 'please nudge the page'))!;
    expect(reply.run, [
      'desktop.scroll(2)',
      'desktop.wait(500)',
      'desktop.scroll(-2)',
    ]);
    var step = await runCognitiveStep(
      evidence: const [],
      activeGoals: reply.run,
    );
    expect(step.desktopEvents.map((e) => e.ok), everyElement(isTrue));
    expect(step.desktopEvents, hasLength(3));
    expect(step.skillNotice, isNull);

    // Noticed: the same commands three times in a row become a skill.
    String? notice;
    for (var i = 0; i < 3; i++) {
      for (final c in ['desktop.key(shift)', 'desktop.key(ctrl)']) {
        step = await runCognitiveStep(evidence: const [], activeGoals: [c]);
        notice ??= step.skillNotice;
      }
    }
    expect(notice, contains('I noticed you often'));
    reply = (await skillUtterance(text: 'call it tap the keys'))!;
    expect(reply.text, contains('tap the keys'));
    expect(
      (await learnedSkills()).map((s) => s.name),
      contains('tap the keys'),
    );
    reply = (await skillUtterance(text: 'how do you tap the keys?'))!;
    expect(reply.text, 'To tap the keys, I press shift, then press ctrl.');

    // Watching the user is Windows-only for now; the lesson in words still works.
    if (!canWatch()) {
      reply = (await skillUtterance(text: 'watch me'))!;
      expect(reply.watching, isFalse);
      expect(reply.text, contains('Windows'));
    }

    reply = (await skillUtterance(text: 'forget how to nudge the page'))!;
    expect(reply.changed, isTrue);
    expect(await forgetSkill(name: 'tap the keys'), isTrue);
    expect(await learnedSkills(), isEmpty);
    await stopDesktopControl();
  });
}
