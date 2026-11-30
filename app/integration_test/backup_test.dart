import 'dart:io';

import 'package:app/src/rust/api/agent.dart';
import 'package:app/src/rust/frb_generated.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

/// Sigma's first goal, end to end through the FFI: "back up my files" proposes a backup,
/// asking for it backs up at once, and Undo takes the backup back.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async => await RustLib.init());

  test('back up my files: confirm, copy, undo', () async {
    final dir = await Directory.systemTemp.createTemp('sigma-backup');
    await initAgent(
      storageDir: '${dir.path}/sigma',
      swarmPassphrase: 'backup-test-${DateTime.now().microsecondsSinceEpoch}',
      bootstrapPeers: const [],
    );
    final docs = Directory('${dir.path}/Documents')..createSync();
    File('${docs.path}/letter.txt').writeAsStringSync('dear sigma');
    final usb = Directory('${dir.path}/usb')..createSync();
    final copy = File('${usb.path}/Sigma Backup/Documents/letter.txt');

    // Without a plan, Sigma says what to do first.
    expect(describeAction(action: 'files.backup'), contains('Backup section'));
    await expectLater(
      setBackupPlan(sources: const [], destination: usb.path),
      throwsA(anything),
    );
    expect(
      await setBackupPlan(sources: [docs.path], destination: usb.path),
      startsWith('back up '),
    );
    final plan = await backupPlan();
    expect(plan.sources, [docs.path]);
    expect(plan.destination, usb.path);

    // The words "back up my files" push Sigma's backup goal.
    final heard = await interpretUtterance(
      text: 'back up my files',
      recognitionConfidence: 1,
    );
    expect(heard.intent?.kind, IntentKind.setGoal);
    expect(heard.intent?.predicate, 'GoalBackup');

    // Asked in so many words: the backup runs at once, without the Confirm tap.
    var step = await runCognitiveStep(
      evidence: const [],
      activeGoals: [heard.intent!.predicate!],
    );
    expect(step.selectedAction, 'files.backup');
    expect(step.awaitingConfirmation, isNull);
    expect(step.motorCommands, ['files.backup']);
    final done = step.desktopEvents.single;
    expect(done.ok, isTrue);
    expect(done.message, startsWith('Backed up 1 new'));
    expect(step.undoStack, ['files.backup']);
    expect(copy.readAsStringSync(), 'dear sigma');

    // The goal is reached, so Sigma does not ask again on its own.
    step = await runCognitiveStep(evidence: const [], activeGoals: const []);
    expect(step.goalStack, isNot(contains('GoalBackup')));
    expect(step.awaitingConfirmation, isNull);

    final undone = await undoLastAction();
    expect(undone.reverseAction, 'files.undo_backup');
    expect(undone.message, startsWith('Undid the backup'));
    expect(copy.existsSync(), isFalse);
    expect(File('${docs.path}/letter.txt').readAsStringSync(), 'dear sigma');

    // Asking again opens the goal again, and backs up again.
    step = await runCognitiveStep(
      evidence: const [],
      activeGoals: const ['GoalBackup'],
    );
    expect(step.awaitingConfirmation, isNull);
    expect(step.motorCommands, ['files.backup']);
    expect(copy.readAsStringSync(), 'dear sigma');
  });
}
