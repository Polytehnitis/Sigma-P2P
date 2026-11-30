import 'dart:convert';
import 'dart:io';

import 'package:app/src/rust/api/agent.dart';
import 'package:app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async => await RustLib.init());

  test('impasse -> teach -> resolve through the FFI, then language', () async {
    final dir = await Directory.systemTemp.createTemp('sigma-app');
    final info = await initAgent(
      storageDir: dir.path,
      swarmPassphrase: 'ffi-test-${DateTime.now().microsecondsSinceEpoch}',
      bootstrapPeers: const [],
    );
    expect(info.authorPubkey, hasLength(64));

    var step = await runCognitiveStep(
      evidence: const [],
      activeGoals: ['GoalTidyDesk'],
    );
    expect(step.impasse, 'GoalTidyDesk');
    expect(step.selectedAction, isNull);
    // The avatar's inputs: a lost agent is afraid and has no candidate action.
    expect(step.appraisal.emotion, Emotion.fear);
    expect(step.appraisal.control, 0);
    expect(step.decisionImpasse?.kind, DecisionImpasseKind.noCandidates);
    expect(step.decisionImpasse?.goal, 'GoalTidyDesk');

    await teachAndShareSkill(
      skillName: 'tidy',
      predicates: [
        PredicateDemo(name: 'GoalTidyDesk', role: Role.goal, value: 1),
        PredicateDemo(name: 'ActionSortPapers', role: Role.action, value: 1),
      ],
    );
    step = await runCognitiveStep(evidence: const [], activeGoals: const []);
    expect(step.goalStack, ['GoalTidyDesk']);
    expect(step.selectedAction, 'ActionSortPapers');
    expect(step.impasse, isNull);
    expect(step.provenance.single.authorPubkey, info.authorPubkey);
    expect(step.appraisal.control, inInclusiveRange(0, 1));
    expect(step.appraisal.desirability, inInclusiveRange(-1, 1));

    expect(step.motorCommands, ['ActionSortPapers']);
    expect(step.awaitingConfirmation, isNull);

    // Undo: the action has a reverse, so it can be taken back.
    await setActionRules(
      rules: const [
        ActionRule(
          action: 'ActionSortPapers',
          reverse: 'ActionUnsortPapers',
          irreversible: false,
        ),
      ],
    );
    step = await runCognitiveStep(evidence: const [], activeGoals: const []);
    expect(step.undoStack, ['ActionSortPapers']);
    final undone = await undoLastAction();
    expect(undone.reverseAction, 'ActionUnsortPapers');
    await expectLater(undoLastAction(), throwsA(anything));

    // Irreversible: held until the UI hands back the token it was shown.
    await setActionRules(
      rules: const [ActionRule(action: 'ActionSortPapers', irreversible: true)],
    );
    expect((await actionRules()).single.irreversible, isTrue);
    step = await runCognitiveStep(evidence: const [], activeGoals: const []);
    expect(step.motorCommands, isEmpty);
    final req = step.awaitingConfirmation!;
    expect(req.action, 'ActionSortPapers');
    await expectLater(confirmAction(token: 'forged'), throwsA(anything));
    step = await runCognitiveStep(evidence: const [], activeGoals: const []);
    expect(
      (await confirmAction(token: step.awaitingConfirmation!.token)).action,
      'ActionSortPapers',
    );
    await expectLater(
      confirmAction(token: step.awaitingConfirmation!.token),
      throwsA(anything),
    );
    expect(req.token, isNot(step.awaitingConfirmation!.token));
    await setActionRules(rules: const []);

    // General questions are answered from the built-in knowledge, on this device.
    expect(
      await answerQuestion(text: 'What is 47 plus 38?'),
      '47 plus 38 is 85.',
    );
    expect(await answerQuestion(text: 'what is a fork?'), contains('utensil'));
    // Not in Sigma's own knowledge: looked up on the web (DuckDuckGo, then Wikipedia), or,
    // without a network, said so. Either way it is not made up.
    expect(
      await answerQuestion(text: 'what is love?'),
      anyOf(contains('(from '), contains("couldn't")),
    );
    // Questions about the user never go to the web.
    expect(
      await answerQuestion(text: 'where are my keys?'),
      predicate((String? a) => a == null || !a.contains('(from ')),
    );

    // Language: what the user says maps onto the agent's own predicates.
    var heard = await interpretUtterance(
      text: 'Tidy my desk, please',
      recognitionConfidence: 1,
    );
    expect(heard.intent?.kind, IntentKind.setGoal);
    expect(heard.intent?.predicate, 'GoalTidyDesk');
    expect(heard.route, InterpretationRoute.fastPath);
    heard = await interpretUtterance(
      text: 'sort papers',
      recognitionConfidence: 1,
    );
    // An action is never a language target.
    expect(heard.intent?.predicate, isNot('ActionSortPapers'));
    heard = await interpretUtterance(
      text: 'yes do it',
      recognitionConfidence: 0.9,
    );
    expect(heard.intent?.kind, IntentKind.confirmRequested);
    expect(heard.confidence, closeTo(0.9, 1e-6));
    // A taught phrase wins from then on and is listed.
    expect(
      await teachPhrase(
        phrase: 'Clean up, Sigma!',
        intent: const SpokenIntent(
          kind: IntentKind.setGoal,
          predicate: 'GoalTidyDesk',
          value: 1,
        ),
      ),
      'clean up sigma',
    );
    heard = await interpretUtterance(
      text: 'clean up sigma',
      recognitionConfidence: 1,
    );
    expect(heard.route, InterpretationRoute.taught);
    expect((await taughtPhrases()).single.phrase, 'clean up sigma');
    await forgetPhrase(phrase: 'clean up sigma');
    expect(await taughtPhrases(), isEmpty);
    await perceive(predicate: 'DeskClean', probability: 0.8);
    await expectLater(
      perceive(predicate: 'ActionSortPapers', probability: 1),
      throwsA(anything),
    );
    await expectLater(
      perceive(predicate: 'DeskClean', probability: 2),
      throwsA(anything),
    );

    final fb = await provideFeedback(reward: 1);
    expect(fb.evictedSkills, isEmpty);
    expect(fb.reputations.single.reputation, 1.0);

    // Multi-device sync surface: no paired devices yet, nothing to reach.
    expect(await pairedDevices(), isEmpty);
    expect(await syncNow(), 0);
    final code = await createPairingCode();
    expect(code, startsWith('sigma-pair:${info.endpointId}:'));
    await expectLater(pairDevice(code: code), throwsA(anything));
    await expectLater(pairDevice(code: 'not-a-code'), throwsA(anything));
    // Errors come back as exceptions and the app keeps running.
    await expectLater(trustPeerAuthor(hexPubkey: 'zz'), throwsA(anything));
    expect(await pairedDevices(), isEmpty);

    // An imported OWL ontology expands what it knows, until it is forgotten.
    const turtle = '''
@prefix : <http://example.org/geo#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
<http://example.org/geo> a owl:Ontology .
:Country a owl:Class .
:France a :Country ; :hasCapital :Paris .
''';
    final imported = await importOntology(
      fileName: 'geo.ttl',
      contents: turtle.codeUnits,
    );
    expect(imported.name, 'geo');
    expect(imported.format, 'Turtle');
    expect((imported.classes, imported.individuals), (1, 2));
    expect((await importedOntologies()).map((o) => o.name), ['geo']);
    expect(
      await answerQuestion(text: 'What is the capital of France?'),
      'The capital of France is Paris.',
    );
    await expectLater(
      importOntology(fileName: 'bad.owl', contents: '<rdf:RDF>'.codeUnits),
      throwsA(anything),
    );
    expect(await forgetOntology(name: 'geo'), isTrue);
    expect(await importedOntologies(), isEmpty);
    // Forgotten here, so it is not answered from the ontology (it may be looked up on the web).
    expect(
      await answerQuestion(text: 'What is the capital of France?'),
      isNot('The capital of France is Paris.'),
    );

    // Common sense from a ConceptNet file (the download is the same importer), until it is
    // forgotten.
    expect((await commonsenseStatus()).installed, isFalse);
    String edge(String rel, String a, String b) =>
        '/a/x\t/r/$rel\t/c/en/$a\t/c/en/$b\t{"weight": 2.0}\n';
    final dump = File('${Directory.systemTemp.path}/sigma-conceptnet-test.csv')
      ..writeAsStringSync(
        edge('IsA', 'poodle', 'dog') + edge('CapableOf', 'dog', 'bark'),
      );
    await importCommonsenseFile(path: dump.path);
    var status = await commonsenseStatus();
    while (status.busy) {
      await Future<void>.delayed(const Duration(milliseconds: 100));
      status = await commonsenseStatus();
    }
    expect(status.error, isNull);
    expect((status.installed, status.assertions), (true, 2));
    expect(
      await answerQuestion(text: 'Can a poodle bark?'),
      'Yes. A poodle is a dog, and a dog can bark. (from ConceptNet)',
    );
    expect(await forgetCommonsense(), isTrue);
    expect((await commonsenseStatus()).installed, isFalse);
    dump.deleteSync();

    // Facts and rules told in plain English, reasoned over, kept, and forgotten. (A web
    // lookup above may have learned a fact already.)
    final toldBefore = (await toldSentences()).length;
    for (final s in [
      'Colonel West is American.',
      'Cuba is a hostile nation.',
      'Missiles are weapons.',
      'Colonel West sells missiles to Cuba.',
      'When an American sells weapons to a hostile nation, '
          'that American is a criminal.',
    ]) {
      expect(await tellSigma(text: s), startsWith('Got it'), reason: s);
    }
    expect(await tellSigma(text: 'back up my files'), isNull);
    expect(await toldSentences(), hasLength(toldBefore + 5));
    expect(
      await answerQuestion(text: 'Is Colonel West a criminal?'),
      startsWith('Yes'),
    );
    expect(await answerQuestion(text: 'Who is a criminal?'), 'Colonel West.');
    expect(
      await tellSigma(text: 'forget that Colonel West sells missiles to Cuba'),
      'OK, I forgot that.',
    );
    expect(await forgetTold(sentence: 'Missiles are weapons.'), isTrue);
    expect(await toldSentences(), hasLength(toldBefore + 3));
    expect(
      await answerQuestion(text: 'Who is a criminal?'),
      startsWith("I don't know"),
    );

    // A routine pushes its goal when its condition becomes true, once.
    await runCognitiveStep(
      evidence: [Evidence(predicate: 'DoorOpen', value: 0)],
      activeGoals: const [],
    );
    expect(
      await tellSigma(text: 'When the door is open, tidy the desk.'),
      startsWith('OK. When the door is open'),
    );
    expect(await routineSentences(), ['When the door is open, tidy the desk']);
    final fired = await runCognitiveStep(
      evidence: [Evidence(predicate: 'DoorOpen', value: 1)],
      activeGoals: const [],
    );
    expect(fired.routinesFired, ['When the door is open, tidy the desk']);
    final again = await runCognitiveStep(
      evidence: [Evidence(predicate: 'DoorOpen', value: 1)],
      activeGoals: const [],
    );
    expect(again.routinesFired, isEmpty);
    expect(
      await tellSigma(text: 'When the moon is full, tidy the desk.'),
      contains('the moon is full'),
    );
    expect(
      await forgetRoutine(sentence: 'When the door is open, tidy the desk'),
      isTrue,
    );
    expect(await routineSentences(), isEmpty);

    // A text file of sentences (as AD-CASPAR's feed()), and a spreadsheet back.
    final report = await tellFile(
      contents: utf8.encode(
        '# west25\nColonel West sells missiles to Cuba. Missiles are weapons.\n'
        'When the door is open, tidy the desk.\nzzz qqq\n',
      ),
    );
    expect(report.told, 2);
    expect(report.routines, 1);
    expect(report.failed, ['zzz qqq']);
    final csv = await exportTold();
    expect(csv, contains('kind,sentence,logic'));
    expect(csv, contains('fact,Colonel West sells missiles to Cuba'));
  });
}
