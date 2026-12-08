import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import 'avatar/avatar_mood.dart';
import 'avatar/avatar_view.dart';
import 'avatar/avatar_window.dart';
import 'src/rust/api/agent.dart';
import 'src/rust/api/skills.dart';
import 'src/rust/frb_generated.dart';
import 'voice/speech_input.dart';
import 'voice/speech_model.dart';
import 'voice/speech_output.dart';
import 'voice/voice_commands.dart';
import 'voice/wake_word.dart';

Future<void> main() async {
  await RustLib.init();
  runApp(const SigmaApp());
}

class SigmaApp extends StatelessWidget {
  const SigmaApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Sigma',
    theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
    darkTheme: ThemeData(
      colorSchemeSeed: Colors.indigo,
      brightness: Brightness.dark,
      useMaterial3: true,
    ),
    home: const AgentPage(),
  );
}

class AgentPage extends StatefulWidget {
  const AgentPage({super.key});

  @override
  State<AgentPage> createState() => _AgentPageState();
}

class _AgentPageState extends State<AgentPage> implements VoiceActions {
  final _swarm = TextEditingController(text: 'sigma-public');
  final _peer = TextEditingController();
  final _trust = TextEditingController();
  final _goal = TextEditingController(text: 'GoalBackup');
  final _evidence = TextEditingController();
  final _pairCode = TextEditingController();

  /// The backup plan: folders to back up (one per line) and where to. On this device only.
  final _backupSources = TextEditingController();
  final _backupDestination = TextEditingController();
  AgentInfo? _info;
  List<String> _devices = const [];
  List<OntologyInfo> _ontologies = const [];

  /// Common-sense knowledge (ConceptNet) on this device, and any download under way.
  CommonSenseStatus? _commonSense;
  Timer? _commonSensePoll;

  /// What the user told Sigma in plain English, oldest first.
  List<String> _told = const [];

  /// "When X, do Y" routines, oldest first.
  List<String> _routines = const [];

  /// Skills Sigma learned: told, shown or noticed.
  List<LearnedSkill> _skills = const [];

  /// Sigma is watching the user show it a skill.
  bool _watching = false;
  CognitiveStep? _step;
  ConfirmationRequest? _pending;
  List<String> _undoStack = const [];
  bool _busy = false;

  /// Keyboard, mouse and screen: off at every start until the user turns them on.
  final _desktopSupported = desktopControlSupported();
  DesktopStatus? _desktop;
  List<DesktopEvent> _desktopLog = const [];

  /// What came of the last desktop or file action, as Sigma checked it.
  ActionOutcome? _lastOutcome;

  /// Desktop avatar mode: the window becomes a small always-on-top companion.
  bool _avatar = false;
  final _avatarWindow = AvatarWindow();
  bool _autoThink = true;
  Timer? _heartbeat;
  String? _note;
  Timer? _noteTimer;

  /// Voice: on-device recognition, then the language layer in Rust.
  final _utterance = TextEditingController();
  late final _voice = VoiceCommands(this);
  SpeechModelStore? _speechModel;
  SpeechInput? _speech;

  /// Hands-free: listening all the time on this device, acting on what starts with "Sigma".
  /// Off at every start.
  bool _handsFree = false;

  /// The wake word was said alone: the next utterance is for Sigma without it.
  bool _awake = false;
  static const _wake = WakeWord();
  bool _listening = false;
  String _heard = '';

  /// The user stopped speaking; whisper is working out the words.
  bool _recognizing = false;

  /// The live transcription shown in this window: the words as they are heard, then the
  /// final words of the last utterance, with how sure and how quick the recognizer was.
  String _transcript = '';
  String _transcriptStatus = 'Tap the microphone and speak';
  double? _modelProgress;
  String? _lastUtterance;

  /// The last thing Sigma remembered as a fact, since its last cycle: when the user then asks
  /// why nothing happened, the answer says so.
  String? _toldSinceCycle;
  List<SpokenIntent> _suggestions = const [];

  /// Spoken replies: Sigma answers aloud with this device's own voice (on by default).
  ReplyVoice _replyVoice = ReplyVoice(SystemSpeechOutput());

  @override
  void initState() {
    super.initState();
    _replyVoice.speaking.addListener(_onSpeaking);
  }

  void _onSpeaking() {
    if (mounted) setState(() {});
  }

  @override
  void dispose() {
    _heartbeat?.cancel();
    _commonSensePoll?.cancel();
    _noteTimer?.cancel();
    _handsFree = false;
    _speech?.dispose();
    _replyVoice.dispose();
    super.dispose();
  }

  Future<void> _guard(Future<void> Function() body) async {
    setState(() => _busy = true);
    try {
      await body();
    } catch (e) {
      _toast('$e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _toast(String msg) {
    if (_avatar) return _say(msg);
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
    }
  }

  /// Shows `msg` in the avatar's speech bubble for a few seconds.
  void _say(String msg) {
    _noteTimer?.cancel();
    setState(() => _note = msg);
    _noteTimer = Timer(const Duration(seconds: 5), () {
      if (mounted) setState(() => _note = null);
    });
  }

  void _enterAvatar() {
    final error = _avatarWindow.enter();
    setState(() => _avatar = true);
    if (error != null) _say(error);
    _scheduleHeartbeat();
  }

  void _exitAvatar() {
    _heartbeat?.cancel();
    final error = _avatarWindow.exit();
    setState(() {
      _avatar = false;
      _note = null;
    });
    if (error != null) _toast(error);
  }

  /// While the avatar is out, Sigma keeps thinking on its own every few seconds.
  void _scheduleHeartbeat() {
    _heartbeat?.cancel();
    if (!_avatar || !_autoThink) return;
    _heartbeat = Timer.periodic(const Duration(seconds: 10), (_) {
      if (_info != null && !_busy) _think();
    });
  }

  Future<void> _teachFromAvatar() async {
    _exitAvatar();
    await _teach();
    if (mounted) _enterAvatar();
  }

  Future<void> _start() => _guard(() async {
    final dir = await getApplicationDocumentsDirectory();
    final info = await initAgent(
      storageDir: '${dir.path}/sigma',
      swarmPassphrase: _swarm.text,
      bootstrapPeers: [_peer.text],
    );
    final devices = await pairedDevices();
    final ontologies = await importedOntologies();
    final told = await toldSentences();
    final routines = await routineSentences();
    final skills = await learnedSkills();
    final plan = await backupPlan();
    _commonSense = await commonsenseStatus();
    _backupSources.text = plan.sources.join('\n');
    _backupDestination.text = plan.destination;
    setState(() {
      _info = info;
      _devices = devices;
      _ontologies = ontologies;
      _told = told;
      _routines = routines;
      _skills = skills;
      _speechModel = SpeechModelStore(Directory('${dir.path}/sigma/speech'));
    });
    // The spoken-replies choice is kept with Sigma's other data.
    final voice = ReplyVoice(
      _replyVoice.output,
      settings: File('${dir.path}/sigma/speak_replies'),
    );
    await voice.load();
    _replyVoice.speaking.removeListener(_onSpeaking);
    _replyVoice.speaking.dispose();
    _replyVoice = voice..speaking.addListener(_onSpeaking);
    if (mounted) setState(() {});
    _toast('Agent online, ${info.restoredSkills} skill(s) restored');
  });

  Future<void> _showPairingCode() => _guard(() async {
    final code = await createPairingCode();
    if (!mounted) return;
    await showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Pair another device'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          spacing: 8,
          children: [
            const Text(
              'Enter this code on your other device within 10 minutes. '
              'It works once.',
            ),
            SelectableText(
              code,
              style: const TextStyle(fontFamily: 'monospace'),
            ),
          ],
        ),
        actions: [
          TextButton.icon(
            onPressed: () => Clipboard.setData(ClipboardData(text: code)),
            icon: const Icon(Icons.copy),
            label: const Text('Copy'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Done'),
          ),
        ],
      ),
    );
    final devices = await pairedDevices();
    setState(() => _devices = devices);
  });

  /// Picks an OWL file (RDF/XML, Turtle, OWL/XML or functional syntax) and adds what it
  /// says to Sigma's knowledge.
  Future<void> _importOntology() => _guard(() async {
    final file = await FilePicker.pickFile(
      dialogTitle: 'Import an OWL ontology',
    );
    if (file == null) return;
    final info = await importOntology(
      fileName: file.name,
      contents: await file.readAsBytes(),
    );
    final ontologies = await importedOntologies();
    setState(() => _ontologies = ontologies);
    _toast(
      'Imported "${info.name}" (${info.format ?? 'OWL'}): '
      '${_ontologySummary(info)}',
    );
  });

  Future<void> _forgetOntology(OntologyInfo o) => _guard(() async {
    await forgetOntology(name: o.name);
    final ontologies = await importedOntologies();
    setState(() => _ontologies = ontologies);
    _toast('Forgot "${o.name}"');
  });

  /// Asks before downloading ConceptNet (about 500 MB, once), then installs it in the
  /// background.
  Future<void> _downloadCommonSense() => _guard(() async {
    final status = await commonsenseStatus();
    if (!mounted) return;
    final mb = (status.downloadBytes / 1e6).round();
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Download common-sense knowledge?'),
        content: Text(
          'Sigma will download ConceptNet 5.7 ($mb MB, once) and keep its '
          'English common sense on this device (about 65 MB). It then '
          'answers everyday questions such as "what is a knife used for?" '
          'or "can a poodle bark?" without the internet.\n\n'
          '${status.attribution}',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Not now'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Download'),
          ),
        ],
      ),
    );
    if (ok != true) return;
    await downloadCommonsense();
    _watchCommonSense();
  });

  /// Installs common sense from a ConceptNet assertions file already on this device.
  Future<void> _importCommonSense() => _guard(() async {
    final file = await FilePicker.pickFile(
      dialogTitle: 'ConceptNet assertions (.csv.gz)',
    );
    final path = file?.path;
    if (path == null) return;
    await importCommonsenseFile(path: path);
    _watchCommonSense();
  });

  Future<void> _forgetCommonSense() => _guard(() async {
    await forgetCommonsense();
    final status = await commonsenseStatus();
    setState(() => _commonSense = status);
    _toast('Forgot the common-sense knowledge');
  });

  /// Polls the download or import until it ends.
  void _watchCommonSense() {
    _commonSensePoll?.cancel();
    _commonSensePoll = Timer.periodic(const Duration(seconds: 1), (t) async {
      final status = await commonsenseStatus();
      if (!mounted) return t.cancel();
      setState(() => _commonSense = status);
      if (!status.busy) {
        t.cancel();
        _toast(
          status.error != null
              ? 'Common sense not installed: ${status.error}'
              : 'Common sense installed: ${_commonSenseSummary(status)}',
        );
      }
    });
  }

  String _commonSenseSummary(CommonSenseStatus s) =>
      '${s.concepts} concepts, ${s.assertions} assertions, '
      '${(s.bytesOnDisk / 1e6).round()} MB';

  List<Widget> _commonSenseTiles() {
    final cs = _commonSense;
    if (cs == null) return const [];
    return [
      ListTile(
        dense: true,
        contentPadding: EdgeInsets.zero,
        leading: const Icon(Icons.lightbulb_outline),
        title: const Text('Common sense (ConceptNet)'),
        subtitle: Text(
          cs.busy
              ? '${cs.stage}… ${(cs.progress * 100).round()}%'
              : cs.installed
              ? _commonSenseSummary(cs)
              : 'Not installed. Everyday knowledge: what things are for, '
                    'where they are, what they can do, causes and effects.',
        ),
        trailing: cs.busy
            ? TextButton(
                onPressed: () => cancelCommonsense(),
                child: const Text('Cancel'),
              )
            : cs.installed
            ? IconButton(
                tooltip: 'Forget',
                onPressed: _busy ? null : _forgetCommonSense,
                icon: const Icon(Icons.delete_outline),
              )
            : null,
      ),
      if (cs.busy) LinearProgressIndicator(value: cs.progress),
      if (!cs.busy)
        Wrap(
          spacing: 8,
          children: [
            OutlinedButton.icon(
              key: const Key('download-commonsense'),
              onPressed: _busy ? null : _downloadCommonSense,
              icon: const Icon(Icons.download),
              label: Text(
                cs.installed
                    ? 'Download again'
                    : 'Download (${(cs.downloadBytes / 1e6).round()} MB)',
              ),
            ),
            OutlinedButton.icon(
              key: const Key('import-commonsense'),
              onPressed: _busy ? null : _importCommonSense,
              icon: const Icon(Icons.folder_open),
              label: const Text('From a ConceptNet file'),
            ),
          ],
        ),
      if (cs.installed)
        Text(cs.attribution, style: Theme.of(context).textTheme.bodySmall),
    ];
  }

  String _ontologySummary(OntologyInfo o) =>
      '${o.classes} classes, ${o.individuals} individuals, ${o.facts} facts';

  Future<void> _pair() => _guard(() async {
    final device = await pairDevice(code: _pairCode.text);
    _pairCode.clear();
    final devices = await pairedDevices();
    setState(() => _devices = devices);
    _toast('Paired with ${_short(device)} and synced');
  });

  Future<void> _syncNow() => _guard(() async {
    final reached = await syncNow();
    final devices = await pairedDevices();
    final ontologies = await importedOntologies();
    final told = await toldSentences();
    final routines = await routineSentences();
    setState(() {
      _devices = devices;
      _ontologies = ontologies;
      _told = told;
      _routines = routines;
    });
    _toast('Synced with $reached of ${devices.length} device(s)');
  });

  Future<void> _unpair(String hex) => _guard(() async {
    await unpairDevice(hexPubkey: hex);
    final devices = await pairedDevices();
    setState(() => _devices = devices);
    _toast('Unpaired ${_short(hex)}');
  });

  Future<void> _run() => _guard(() async {
    final evidence = _evidence.text
        .split(',')
        .map((e) => e.split('='))
        .where((kv) => kv.length == 2 && kv[0].trim().isNotEmpty)
        .map(
          (kv) => Evidence(
            predicate: kv[0].trim(),
            value: int.tryParse(kv[1].trim()) ?? 0,
          ),
        )
        .toList();
    await _cycle(evidence, [_goal.text]);
  });

  /// One cognitive cycle without new observations or goals (the avatar's own pace).
  Future<void> _think() => _guard(() => _cycle(const [], const []));

  Future<void> _cycle(List<Evidence> evidence, List<String> goals) async {
    final step = await runCognitiveStep(evidence: evidence, activeGoals: goals);
    if (!mounted) return;
    final wasOn = _desktop?.control ?? false;
    setState(() {
      _step = step;
      _toldSinceCycle = null;
      _pending = step.awaitingConfirmation;
      _undoStack = step.undoStack;
      _desktop = step.desktop;
      if (step.desktopEvents.isNotEmpty) {
        _desktopLog = [...step.desktopEvents, ..._desktopLog].take(8).toList();
      }
    });
    final failed = step.desktopEvents.where((e) => !e.ok).firstOrNull;
    final shown = failed ?? step.desktopEvents.lastOrNull;
    _lastOutcome = shown == null
        ? null
        : ActionOutcome(ok: shown.ok, message: shown.message);
    final backedUp = step.desktopEvents
        .where((e) => e.ok && e.action.startsWith('files.'))
        .lastOrNull;
    if (backedUp != null && failed == null) {
      _toast(backedUp.message);
    } else if (failed != null) {
      _toast('Could not ${_actionWords(failed.action)}: ${failed.message}');
    } else if (wasOn && !step.desktop.control) {
      _toast('Stopped using your mouse and keyboard');
    } else if (step.routinesFired.isNotEmpty) {
      _toast('Routine: ${step.routinesFired.join('; ')}');
    }
    // Sigma noticed the user repeating the same commands and learned them as a skill.
    if (step.skillNotice case final notice?) {
      _answer(notice);
      await _refreshSkills();
    }
  }

  // ---- Learned skills ------------------------------------------------------

  Future<void> _refreshSkills() async {
    final skills = await learnedSkills();
    if (mounted) setState(() => _skills = skills);
  }

  /// Says Sigma's reply about a learned skill, then runs what it stands for, if anything.
  Future<void> _applySkill(SkillReply reply) async {
    setState(() => _watching = reply.watching);
    _answer(reply.text);
    if (reply.changed) await _refreshSkills();
    if (reply.run.isNotEmpty) await _cycle(const [], reply.run);
  }

  /// The Done and Cancel buttons while Sigma watches the user show it a skill.
  Future<void> _finishWatching(bool keep) =>
      _guard(() async => _applySkill(await finishWatching(keepIt: keep)));

  Future<void> _forgetSkill(LearnedSkill s) => _guard(() async {
    await forgetSkill(name: s.name);
    await _refreshSkills();
    _toast('Forgot how to ${s.name}');
  });

  // ---- Desktop control -----------------------------------------------------

  /// Plain words for an action: desktop and file actions are described, others humanized.
  String _actionWords(String action) =>
      action.startsWith('desktop.') || action.startsWith('files.')
      ? describeAction(action: action)
      : humanize(action);

  // ---- Backup --------------------------------------------------------------

  Future<void> _saveBackupPlan() => _guard(() async {
    final plan = await setBackupPlan(
      sources: _backupSources.text.split('\n'),
      destination: _backupDestination.text,
    );
    _toast('Saved. When Sigma backs up, it will $plan');
  });

  /// Asks for a backup now: pushes the backup goal, and Sigma proposes the backup.
  Future<void> _backUpNow() => _guard(() => _cycle(const [], ['GoalBackup']));

  Widget _backupSection() => _section('Backup', [
    TextField(
      key: const Key('backup-sources'),
      controller: _backupSources,
      minLines: 2,
      maxLines: 6,
      decoration: const InputDecoration(
        labelText: 'Folders to back up, one per line',
        hintText: 'C:\\Users\\me\\Documents\nC:\\Users\\me\\Pictures',
        border: OutlineInputBorder(),
      ),
    ),
    TextField(
      key: const Key('backup-destination'),
      controller: _backupDestination,
      decoration: const InputDecoration(
        labelText: 'Back up to (a drive or folder)',
        hintText: 'E:\\',
        border: OutlineInputBorder(),
      ),
    ),
    Wrap(
      spacing: 8,
      children: [
        OutlinedButton.icon(
          onPressed: _busy ? null : _saveBackupPlan,
          icon: const Icon(Icons.save),
          label: const Text('Save'),
        ),
        FilledButton.icon(
          onPressed: _busy ? null : _backUpNow,
          icon: const Icon(Icons.backup),
          label: const Text('Back up now'),
        ),
      ],
    ),
    const Text(
      'Sigma copies only new and changed files into a "Sigma Backup" folder '
      'there. Your folders are only read, older copies are kept, and nothing '
      'is copied until you tap Confirm. Undo takes the last backup back. Or '
      'just say "back up my files".',
      style: TextStyle(fontSize: 12),
    ),
  ]);

  Future<void> _setDesktopControl(bool on) async {
    if (on && !await _askDesktopControl()) return;
    await _guard(() async {
      final s = await setDesktopControl(enabled: on);
      setState(() => _desktop = s);
      if (on) _toast('Sigma may use your mouse and keyboard');
    });
  }

  Future<void> _setScreenPerception(bool on) => _guard(() async {
    final s = await setScreenPerception(enabled: on);
    setState(() => _desktop = s);
  });

  /// Not behind [_guard]: Stop works while an action or a step is still running.
  Future<void> _stopDesktop() async {
    try {
      final s = await stopDesktopControl();
      if (!mounted) return;
      setState(() {
        _desktop = s;
        _watching = false;
        if (_pending?.action.startsWith('desktop.') ?? false) _pending = null;
      });
      _toast('Stopped using your mouse and keyboard');
    } catch (e) {
      _toast('$e');
    }
  }

  Future<bool> _askDesktopControl() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        icon: const Icon(Icons.mouse),
        title: const Text('Let Sigma use your mouse and keyboard?'),
        content: const Text(
          'Sigma may then move the pointer and scroll on its own. Every '
          'click, key press and piece of typing waits for you to tap '
          'Confirm, each time.\n\n'
          'To stop Sigma at once: tap Stop, say "stop", or push your mouse '
          'into the top-left corner of the screen. It is off again whenever '
          'Sigma restarts.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Not now'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Allow'),
          ),
        ],
      ),
    );
    return ok == true;
  }

  Widget _desktopSection() {
    final d = _desktop;
    final control = d?.control ?? false;
    return _section('Desktop', [
      SwitchListTile(
        key: const Key('desktop-control'),
        contentPadding: EdgeInsets.zero,
        secondary: const Icon(Icons.mouse),
        title: const Text('Let Sigma use my mouse and keyboard'),
        subtitle: const Text(
          'Clicks, keys and typing wait for your Confirm. Push the mouse into '
          'the top-left corner to stop.',
        ),
        value: control,
        onChanged: _busy ? null : _setDesktopControl,
      ),
      SwitchListTile(
        key: const Key('desktop-perception'),
        contentPadding: EdgeInsets.zero,
        secondary: const Icon(Icons.visibility),
        title: const Text('Let Sigma see my screen'),
        subtitle: Text(
          d?.focusedApp == null
              ? 'Before each step: did the screen change, which app is in '
                    'front. Nothing is stored or sent.'
              : 'In front: ${d!.focusedApp}',
        ),
        value: d?.perception ?? false,
        onChanged: _busy ? null : _setScreenPerception,
      ),
      if (control || (d?.perception ?? false))
        Align(
          alignment: Alignment.centerLeft,
          child: FilledButton.icon(
            style: FilledButton.styleFrom(
              backgroundColor: Theme.of(context).colorScheme.error,
              foregroundColor: Theme.of(context).colorScheme.onError,
            ),
            onPressed: _stopDesktop,
            icon: const Icon(Icons.pan_tool),
            label: const Text('Stop'),
          ),
        ),
      const Text(
        'Teach Sigma desktop skills with actions such as '
        'desktop.click(640,360), desktop.type(hello), desktop.key(ctrl+s), '
        'desktop.scroll(3) or desktop.move(100,200). It sees the screen as '
        'desktop.screen_changed, desktop.user_moved_mouse and '
        'desktop.app.<name>. Ask it to "read the screen", "describe the '
        'screen" or "where is the gear icon?", or say "click the icon left '
        'of Save": it reads the text and finds unlabelled icons and pictures '
        'on this device.',
        style: TextStyle(fontSize: 12),
      ),
      for (final e in _desktopLog)
        ListTile(
          dense: true,
          contentPadding: EdgeInsets.zero,
          leading: Icon(e.ok ? Icons.check : Icons.error_outline),
          title: Text(e.ok ? e.message : _actionWords(e.action)),
          subtitle: e.ok ? null : Text(e.message),
        ),
    ]);
  }

  // ---- Voice ---------------------------------------------------------------

  /// Tap to talk: hears one utterance on this device, then acts on it.
  Future<void> _listen() async {
    if (_listening) return _speech?.stop();
    // The user talks over Sigma: it stops speaking (and the mic does not hear it).
    await _replyVoice.quiet();
    final model = _speechModel;
    if (model == null) return;
    if (!model.installed && !await _installSpeechModel(model)) return;
    final speech = _speech ??= OnDeviceSpeechInput(model);
    setState(() {
      _listening = true;
      _heard = '';
      _suggestions = const [];
      _transcript = '';
      _transcriptStatus = 'Listening…';
    });
    try {
      await for (final h in speech.listen()) {
        if (!mounted) return;
        setState(() {
          _recognizing = h.recognizing;
          _heard = h.text;
          _transcript = h.text;
          _transcriptStatus = transcriptStatus(h);
        });
        if (h.isFinal) {
          setState(() => _listening = false);
          // Speech never counts quite as much as typed text.
          if (h.text.isNotEmpty) {
            await _understand(h.text, h.confidence.clamp(0, 0.95).toDouble());
          }
          if (h.text.isEmpty) _answer("I didn't hear anything.");
        }
      }
    } catch (e) {
      if (mounted) setState(() => _transcriptStatus = 'Failed: $e');
      _toast('$e');
    } finally {
      if (mounted) {
        setState(() {
          _listening = false;
          _recognizing = false;
        });
      }
    }
  }

  /// Turns hands-free listening on or off.
  Future<void> _toggleHandsFree() async {
    if (_handsFree) {
      setState(() => _handsFree = false);
      await _speech?.stop();
      return;
    }
    final model = _speechModel;
    if (model == null) return;
    if (!model.installed && !await _installSpeechModel(model)) return;
    setState(() {
      _handsFree = true;
      _awake = false;
    });
    _toast('Listening for "Sigma, …"');
    unawaited(_handsFreeLoop(model));
  }

  /// Hears one utterance after another while hands-free is on, and acts on those that start
  /// with the wake word (or follow it said alone). Nothing else is acted on or kept.
  Future<void> _handsFreeLoop(SpeechModelStore model) async {
    final speech = _speech ??= OnDeviceSpeechInput(model);
    while (mounted && _handsFree) {
      // Not while Sigma is talking: the microphone would hear it.
      while (mounted && _replyVoice.speaking.value) {
        await Future<void>.delayed(const Duration(milliseconds: 200));
      }
      if (_listening) {
        await Future<void>.delayed(const Duration(milliseconds: 300));
        continue;
      }
      try {
        String heard = '';
        double confidence = 0;
        await for (final h in speech.listen()) {
          if (h.isFinal) {
            heard = h.text;
            confidence = h.confidence;
          }
        }
        if (!mounted || !_handsFree || heard.isEmpty) continue;
        final command = _awake ? heard : _wake.command(heard);
        if (command == null) continue;
        if (command.isEmpty) {
          setState(() => _awake = true);
          _answer('Yes?');
          continue;
        }
        setState(() {
          _awake = false;
          _transcript = command;
          _transcriptStatus = 'Heard';
        });
        await _understand(command, confidence.clamp(0, 0.95).toDouble());
      } catch (e) {
        if (mounted) {
          setState(() => _handsFree = false);
          _toast('Hands-free stopped: $e');
        }
        return;
      }
    }
  }

  Future<bool> _installSpeechModel(SpeechModelStore model) async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Talk to Sigma'),
        content: Text(
          'Speech is recognized on this device. Sigma needs to download a '
          'speech model once (about ${model.spec.downloadMegabytes} MB, '
          'checked against a pinned checksum). Your voice never leaves '
          'this device.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Not now'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Download'),
          ),
        ],
      ),
    );
    if (ok != true) return false;
    setState(() => _modelProgress = 0);
    try {
      await model.install(
        onProgress: (p) {
          if (mounted) setState(() => _modelProgress = p);
        },
      );
      return true;
    } catch (e) {
      _toast('$e');
      return false;
    } finally {
      if (mounted) setState(() => _modelProgress = null);
    }
  }

  /// Typed or spoken: the language layer interprets it against Sigma's own predicates.
  Future<void> _understand(String text, double recognitionConfidence) =>
      _guard(() async {
        // Lessons ("to make a note, open Notepad, then type hello", "watch me"), and the
        // names of skills Sigma learned, come first.
        final learned = await skillUtterance(text: text);
        if (learned != null) {
          setState(() => _suggestions = const []);
          return _applySkill(learned);
        }
        var i = await interpretUtterance(
          text: text,
          recognitionConfidence: recognitionConfidence,
        );
        // The answer to "What should I open?": "Notepad" is "open Notepad".
        final followUp = _voice.takeFollowUp();
        if (followUp != null && i.intent == null && i.question == null) {
          final answered = await interpretUtterance(
            text: '$followUp $text',
            recognitionConfidence: recognitionConfidence,
          );
          if (answered.intent != null) i = answered;
        }
        final reply = await _voice.handle(i, said: text);
        setState(() {
          _lastUtterance = i.normalized;
          _suggestions = reply.suggestions;
        });
        _reply(reply);
      });

  /// The user picked a "did you mean" reading: remember the phrase, then do it.
  Future<void> _pickSuggestion(SpokenIntent intent) => _guard(() async {
    final phrase = _lastUtterance;
    setState(() => _suggestions = const []);
    // A desktop or file action is never taught to a phrase: only the command itself, said
    // in so many words, runs without the Confirm tap.
    final p = intent.predicate ?? '';
    final action = p.startsWith('desktop.') || p.startsWith('files.');
    if (phrase != null && phrase.isNotEmpty && !action) {
      await teachPhrase(phrase: phrase, intent: intent);
    }
    _reply(await _voice.run(intent));
  });

  void _reply(VoiceReply reply) {
    final pending = _pending;
    final text = pending != null && !reply.text.contains('Confirm')
        ? '${reply.text} I need your OK to ${_actionWords(pending.action)}: '
              'tap Confirm.'
        : reply.text;
    _answer(text);
  }

  /// Shows Sigma's answer, and says it aloud when spoken replies are on.
  void _answer(String text) {
    _toast(text);
    unawaited(_replyVoice.say(text));
  }

  Future<void> _toggleSpokenReplies() async {
    final on = !_replyVoice.enabled;
    await _replyVoice.setEnabled(on);
    if (!mounted) return;
    setState(() {});
    _toast(on ? 'Sigma will answer aloud' : 'Sigma will answer in text only');
  }

  @override
  String? get pendingAction => _pending?.action;

  @override
  bool get canUndo => _undoStack.isNotEmpty;

  @override
  bool get desktopControl => _desktop?.control ?? false;

  @override
  ActionOutcome? get lastActionOutcome => _lastOutcome;

  @override
  String actionWords(String action) => _actionWords(action);

  @override
  Future<void> setGoal(String goal) async {
    // A desktop command is done once, not kept as the goal to run again.
    if (!goal.startsWith('desktop.')) _goal.text = goal;
    await _cycle(const [], [goal]);
  }

  @override
  Future<void> observe(
    String predicate,
    int value, {
    required double confidence,
  }) async {
    if (confidence >= hardEvidenceConfidence) {
      return _cycle([Evidence(predicate: predicate, value: value)], const []);
    }
    // Unsure what was said: soft evidence for one cycle, leaning the way it was heard.
    final lean = 0.5 + 0.5 * confidence.clamp(0, 1);
    await perceive(
      predicate: predicate,
      probability: value == 1 ? lean : 1 - lean,
    );
    await _cycle(const [], const []);
  }

  @override
  Future<void> think() => _cycle(const [], const []);

  @override
  Future<String?> answer(String question) => answerQuestion(text: question);

  @override
  Future<String?> tell(String sentence) async {
    final reply = await tellSigma(text: sentence);
    if (reply != null) {
      final told = await toldSentences();
      final routines = await routineSentences();
      setState(() {
        _told = told;
        _routines = routines;
        _toldSinceCycle = sentence;
      });
    }
    return reply;
  }

  /// Reads a text file of facts, rules and routines (as AD-CASPAR's `feed()`).
  Future<void> _tellFile() => _guard(() async {
    final file = await FilePicker.pickFile(
      dialogTitle: 'Tell Sigma what a text file says',
    );
    if (file == null) return;
    final report = await tellFile(contents: await file.readAsBytes());
    final told = await toldSentences();
    final routines = await routineSentences();
    setState(() {
      _told = told;
      _routines = routines;
    });
    final failed = report.failed.isEmpty
        ? ''
        : ' Not understood: ${report.failed.take(3).map((f) => '"$f"').join(', ')}'
              '${report.failed.length > 3 ? ' and ${report.failed.length - 3} more' : ''}.';
    _toast(
      'Read ${file.name}: ${report.told} fact(s) and rule(s), '
      '${report.routines} routine(s).$failed',
    );
  });

  /// Saves what Sigma was told, and what follows from it, as a spreadsheet (CSV).
  Future<void> _exportTold() => _guard(() async {
    final csv = await exportTold();
    final saved = await FilePicker.saveFile(
      dialogTitle: 'Export what you told Sigma',
      fileName: 'sigma-told.csv',
      bytes: Uint8List.fromList(utf8.encode(csv)),
      mimeType: 'text/csv',
    );
    if (saved != null) _toast('Exported ${_told.length} sentence(s)');
  });

  Future<void> _forgetRoutine(String sentence) => _guard(() async {
    await forgetRoutine(sentence: sentence);
    final routines = await routineSentences();
    setState(() => _routines = routines);
  });

  Future<void> _forgetTold(String sentence) => _guard(() async {
    await forgetTold(sentence: sentence);
    final told = await toldSentences();
    setState(() => _told = told);
  });

  @override
  Future<void> feedback(double reward) => provideFeedback(reward: reward);

  @override
  Future<void> undo() async {
    final r = await undoLastAction();
    setState(() => _undoStack = _undoStack.sublist(0, _undoStack.length - 1));
    if (r.message case final m?) _toast(m);
  }

  /// "Stop" or "cancel": drops the waiting action, and takes back the mouse and keyboard.
  @override
  Future<void> cancel() async {
    if (_desktop?.control ?? false) await _stopDesktop();
    await cancelPendingAction();
    setState(() => _pending = null);
  }

  @override
  Future<void> teach() async {
    // After the current voice step finishes, so the dialog is not under its busy state.
    Timer.run(() => _avatar ? _teachFromAvatar() : _teach());
  }

  @override
  String explain() {
    final step = _step;
    final told = _toldSinceCycle;
    if (told != null) {
      return 'I took "$told" as something to remember, not something to do, '
          "so I haven't acted on it.";
    }
    if (step == null) {
      return "I haven't done anything yet: nothing you said was something I know "
          'how to do. Tell me a goal, or tap Teach to show me.';
    }
    final bubble = AvatarMood.of(step, online: _info != null).bubble;
    final goals = step.goalStack.map(humanize).join(', then ');
    return [
      bubble ?? "I'm not doing anything right now.",
      if (goals.isNotEmpty) 'My goals: $goals.',
    ].join(' ');
  }

  // The token comes only from this button: engine and skill data never carry it.
  Future<void> _confirm(ConfirmationRequest req) => _guard(() async {
    setState(() => _pending = null);
    final done = await confirmAction(token: req.token);
    setState(() => _undoStack = done.undoStack);
    _toast(done.message ?? 'Done: ${_actionWords(done.action)}');
  });

  Future<void> _cancelPending() => _guard(() async {
    await cancelPendingAction();
    setState(() => _pending = null);
    _toast('Cancelled');
  });

  Future<void> _undo() => _guard(() async {
    final r = await undoLastAction();
    setState(() => _undoStack = _undoStack.sublist(0, _undoStack.length - 1));
    _toast(
      r.message ??
          (r.reverseAction == null
              ? 'Withdrew ${r.action}'
              : 'Undid ${r.action} with ${r.reverseAction}'),
    );
  });

  Future<void> _editRules() async {
    final rules = await actionRules();
    if (!mounted) return;
    final text = await showDialog<String>(
      context: context,
      builder: (_) => RulesDialog(
        initial: rules
            .map(
              (r) => r.irreversible
                  ? '!${r.action}'
                  : '${r.action} > ${r.reverse ?? ''}',
            )
            .join('\n'),
      ),
    );
    if (text == null) return;
    await _guard(() async {
      await setActionRules(rules: parseActionRules(text));
      _toast('Action rules saved');
    });
  }

  Future<void> _feedback(double reward) => _guard(() async {
    final r = await provideFeedback(reward: reward);
    if (_avatar) {
      return _say(
        reward > 0
            ? "Thanks! I'll do that again."
            : "Sorry. I'll do that less.",
      );
    }
    final reps = r.reputations
        .map(
          (p) =>
              '${_short(p.authorPubkey)}: ${p.reputation.toStringAsFixed(2)}',
        )
        .join(', ');
    _toast(
      'Reputation $reps'
      '${r.evictedSkills.isEmpty ? '' : ' · evicted ${r.evictedSkills.join(', ')}'}',
    );
  });

  Future<void> _trustAuthor() => _guard(() async {
    await trustPeerAuthor(hexPubkey: _trust.text);
    _toast('Author trusted');
  });

  Future<void> _teach() async {
    final demo = await showDialog<(String, List<PredicateDemo>)>(
      context: context,
      builder: (_) => TeachDialog(goal: _step?.impasse ?? _goal.text),
    );
    if (demo == null) return;
    await _guard(() async {
      final id = await teachAndShareSkill(
        skillName: demo.$1,
        predicates: demo.$2,
      );
      _toast('Signed and shared $id');
    });
    await _run();
  }

  Widget _buildAvatar() {
    final avatar = SigmaAvatar(
      mood: AvatarMood.of(_step, online: _info != null),
      listening: _listening,
      speaking: _replyVoice.speaking.value,
      onListen: _info == null ? null : _listen,
      speakReplies: _info == null || !_replyVoice.available
          ? null
          : _replyVoice.enabled,
      onSpeakRepliesChanged: (_) => _toggleSpokenReplies(),
      note:
          (_recognizing ? 'One moment…' : null) ??
          (_listening ? (_heard.isEmpty ? 'Listening…' : '“$_heard”') : null) ??
          (_modelProgress == null
              ? null
              : 'Getting my ears… ${(_modelProgress! * 100).round()}%') ??
          _note ??
          (_pending == null
              ? null
              : 'May I ${_actionWords(_pending!.action)}? '
                    'Double-click me to confirm.'),
      busy: _busy,
      onThink: _info == null ? null : (_step == null ? _run : _think),
      onOpen: _exitAvatar,
      onFeedback: _info == null || _step == null ? null : _feedback,
      onTeach: _info == null ? null : _teachFromAvatar,
      onDragStart: AvatarWindow.supported ? _avatarWindow.startDragging : null,
      autoThink: _info == null ? null : _autoThink,
      onAutoThinkChanged: (v) {
        setState(() => _autoThink = v);
        _scheduleHeartbeat();
      },
      alwaysShowControls: !AvatarWindow.supported,
      onStopDesktop: (_desktop?.control ?? false) ? _stopDesktop : null,
    );
    if (AvatarWindow.supported) {
      return Material(
        type: MaterialType.transparency,
        child: Center(child: avatar),
      );
    }
    return Scaffold(
      appBar: AppBar(
        title: const Text('Sigma'),
        leading: IconButton(
          tooltip: 'Back',
          onPressed: _exitAvatar,
          icon: const Icon(Icons.close),
        ),
      ),
      body: Center(child: avatar),
    );
  }

  @override
  Widget build(BuildContext context) {
    if (_avatar) return _buildAvatar();
    final step = _step;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Sigma cognitive agent'),
        actions: [
          if (_watching) ...[
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4),
              child: FilledButton.icon(
                key: const Key('watch-done'),
                onPressed: () => _finishWatching(true),
                icon: const Icon(Icons.check),
                label: const Text('Done'),
              ),
            ),
            TextButton(
              key: const Key('watch-cancel'),
              onPressed: () => _finishWatching(false),
              child: const Text('Cancel'),
            ),
          ],
          if (_desktop?.control ?? false)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8),
              child: FilledButton.icon(
                key: const Key('desktop-stop'),
                style: FilledButton.styleFrom(
                  backgroundColor: Theme.of(context).colorScheme.error,
                  foregroundColor: Theme.of(context).colorScheme.onError,
                ),
                onPressed: _stopDesktop,
                icon: const Icon(Icons.pan_tool),
                label: const Text('Stop'),
              ),
            ),
          if (_info != null)
            IconButton(
              key: const Key('voice-listen'),
              tooltip: _listening ? 'Stop listening' : 'Talk to Sigma',
              onPressed: _modelProgress != null ? null : _listen,
              isSelected: _listening,
              icon: const Icon(Icons.mic_none),
              selectedIcon: const Icon(Icons.mic),
            ),
          if (_info != null && _replyVoice.available)
            IconButton(
              key: const Key('voice-speak'),
              tooltip: _replyVoice.enabled
                  ? 'Sigma answers aloud (tap for text only)'
                  : 'Sigma answers in text (tap to hear it)',
              onPressed: _toggleSpokenReplies,
              isSelected: _replyVoice.enabled,
              icon: const Icon(Icons.volume_off),
              selectedIcon: const Icon(Icons.volume_up),
            ),
          IconButton(
            tooltip: AvatarWindow.supported
                ? 'Put Sigma on the desktop'
                : 'Show Sigma',
            onPressed: _enterAvatar,
            icon: const Icon(Icons.face),
          ),
        ],
        bottom: _busy
            ? const PreferredSize(
                preferredSize: Size.fromHeight(4),
                child: LinearProgressIndicator(),
              )
            : null,
      ),
      body: ListView(
        padding: const EdgeInsets.all(12),
        children: [
          _section('Identity', [
            if (_info == null) ...[
              _field(_swarm, 'Swarm passphrase'),
              _field(_peer, 'Home NAS / bootstrap peer EndpointId'),
              FilledButton.icon(
                onPressed: _busy ? null : _start,
                icon: const Icon(Icons.power_settings_new),
                label: const Text('Start agent'),
              ),
            ] else ...[
              _copyRow('EndpointId', _info!.endpointId),
              _copyRow('Author Pubkey', _info!.authorPubkey),
              Row(
                children: [
                  Expanded(
                    child: _field(
                      _trust,
                      'Trust my device (author pubkey hex)',
                    ),
                  ),
                  IconButton(
                    onPressed: _busy ? null : _trustAuthor,
                    icon: const Icon(Icons.verified_user),
                  ),
                ],
              ),
            ],
          ]),
          if (_info != null)
            _section('My devices', [
              const Text(
                'Paired devices keep memories, reputations, learned weights '
                'and goals in sync, end-to-end encrypted. Nothing private '
                'goes to the swarm.',
              ),
              for (final d in _devices)
                ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  leading: const Icon(Icons.devices),
                  title: Text(
                    _short(d),
                    style: const TextStyle(fontFamily: 'monospace'),
                  ),
                  trailing: IconButton(
                    tooltip: 'Unpair',
                    onPressed: _busy ? null : () => _unpair(d),
                    icon: const Icon(Icons.link_off),
                  ),
                ),
              if (_devices.isEmpty) const Text('No paired devices yet'),
              Row(
                children: [
                  Expanded(
                    child: _field(_pairCode, 'Pairing code from my device'),
                  ),
                  IconButton(
                    tooltip: 'Pair',
                    onPressed: _busy ? null : _pair,
                    icon: const Icon(Icons.add_link),
                  ),
                ],
              ),
              Wrap(
                spacing: 8,
                children: [
                  OutlinedButton.icon(
                    onPressed: _busy ? null : _showPairingCode,
                    icon: const Icon(Icons.qr_code),
                    label: const Text('Show pairing code'),
                  ),
                  OutlinedButton.icon(
                    onPressed: _busy ? null : _syncNow,
                    icon: const Icon(Icons.sync),
                    label: const Text('Sync now'),
                  ),
                ],
              ),
            ]),
          if (_info != null)
            _section('Knowledge', [
              const Text(
                'Import OWL ontologies (RDF/XML, Turtle, OWL/XML or functional '
                'syntax) to teach Sigma their classes, individuals and facts. '
                'Then ask, e.g. "what is a margherita?". Imports reach your '
                'paired devices.',
              ),
              for (final o in _ontologies)
                ListTile(
                  dense: true,
                  contentPadding: EdgeInsets.zero,
                  leading: const Icon(Icons.account_tree),
                  title: Text(o.name),
                  subtitle: Text(_ontologySummary(o)),
                  trailing: IconButton(
                    tooltip: 'Forget',
                    onPressed: _busy ? null : () => _forgetOntology(o),
                    icon: const Icon(Icons.delete_outline),
                  ),
                ),
              ..._commonSenseTiles(),
              const Text(
                'You can also tell Sigma facts and rules in plain English, '
                'typed or spoken: "Cuba is a hostile nation.", "When an '
                'American sells weapons to a hostile nation, that American is '
                'a criminal." Then ask "Who is a criminal?". Say "forget '
                'that …" to take one back.',
              ),
              if (_told.isNotEmpty)
                ExpansionTile(
                  key: const Key('told'),
                  tilePadding: EdgeInsets.zero,
                  leading: const Icon(Icons.record_voice_over),
                  title: Text('What you told me (${_told.length})'),
                  children: [
                    for (final t in _told)
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: Text(t),
                        trailing: IconButton(
                          tooltip: 'Forget',
                          onPressed: _busy ? null : () => _forgetTold(t),
                          icon: const Icon(Icons.delete_outline),
                        ),
                      ),
                  ],
                ),
              const Text(
                'Routines: say "When the NAS is mounted, back up my files." '
                'and Sigma takes on that goal each time it happens. A routine '
                'only sets goals; actions still wait for your Confirm.',
              ),
              if (_routines.isNotEmpty)
                ExpansionTile(
                  key: const Key('routines'),
                  tilePadding: EdgeInsets.zero,
                  leading: const Icon(Icons.alt_route),
                  title: Text('Routines (${_routines.length})'),
                  children: [
                    for (final r in _routines)
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: Text(r),
                        trailing: IconButton(
                          tooltip: 'Forget',
                          onPressed: _busy ? null : () => _forgetRoutine(r),
                          icon: const Icon(Icons.delete_outline),
                        ),
                      ),
                  ],
                ),
              const Text(
                'Skills: teach Sigma something new by saying the steps, '
                '"To make a note, open Notepad, type hello, then press '
                'ctrl+s.", or say "watch me", do it, and say "done". Use X '
                'for what changes: "To search the web for X, open Chrome, '
                'press ctrl+l, type X, then press enter." Sigma also learns '
                'commands you keep giving in the same order. Learned skills '
                'reach your paired devices.',
              ),
              if (_skills.isNotEmpty)
                ExpansionTile(
                  key: const Key('learned-skills'),
                  tilePadding: EdgeInsets.zero,
                  leading: const Icon(Icons.school),
                  title: Text('Skills I learned (${_skills.length})'),
                  children: [
                    for (final k in _skills)
                      ListTile(
                        dense: true,
                        contentPadding: EdgeInsets.zero,
                        title: Text('"${k.name}" (${k.how})'),
                        subtitle: Text(k.steps),
                        trailing: IconButton(
                          tooltip: 'Forget',
                          onPressed: _busy ? null : () => _forgetSkill(k),
                          icon: const Icon(Icons.delete_outline),
                        ),
                      ),
                  ],
                ),
              Wrap(
                spacing: 8,
                children: [
                  if (canWatch())
                    OutlinedButton.icon(
                      key: const Key('watch-me'),
                      onPressed: _busy || _watching
                          ? null
                          : () => _understand('watch me', 1),
                      icon: const Icon(Icons.visibility),
                      label: const Text('Show Sigma a skill'),
                    ),
                  OutlinedButton.icon(
                    key: const Key('import-owl'),
                    onPressed: _busy ? null : _importOntology,
                    icon: const Icon(Icons.upload_file),
                    label: const Text('Import OWL file'),
                  ),
                  OutlinedButton.icon(
                    key: const Key('tell-file'),
                    onPressed: _busy ? null : _tellFile,
                    icon: const Icon(Icons.description),
                    label: const Text('Tell from a text file'),
                  ),
                  OutlinedButton.icon(
                    key: const Key('export-told'),
                    onPressed: _busy || _told.isEmpty ? null : _exportTold,
                    icon: const Icon(Icons.table_view),
                    label: const Text('Export to spreadsheet'),
                  ),
                ],
              ),
            ]),
          if (_info != null)
            _section('Talk to Sigma', [
              Row(
                spacing: 8,
                children: [
                  Expanded(
                    child: TextField(
                      key: const Key('voice-text'),
                      controller: _utterance,
                      decoration: const InputDecoration(
                        labelText: 'Say or type, e.g. "back up my files"',
                        border: OutlineInputBorder(),
                      ),
                      onSubmitted: (t) {
                        _utterance.clear();
                        _understand(t, 1);
                      },
                    ),
                  ),
                  IconButton.filled(
                    tooltip: _listening ? 'Stop listening' : 'Speak',
                    onPressed: _modelProgress != null || _handsFree
                        ? null
                        : _listen,
                    icon: Icon(_listening ? Icons.stop : Icons.mic),
                  ),
                ],
              ),
              SwitchListTile(
                key: const Key('hands-free'),
                contentPadding: EdgeInsets.zero,
                secondary: const Icon(Icons.record_voice_over),
                title: const Text('Hands-free: say "Sigma, …"'),
                subtitle: Text(
                  _handsFree
                      ? (_awake
                            ? 'Listening for what you want…'
                            : 'Listening on this device for "Sigma". '
                                  'Nothing else is acted on or kept.')
                      : 'Off. The microphone is used only when you tap it.',
                ),
                value: _handsFree,
                onChanged: _modelProgress != null
                    ? null
                    : (_) => _toggleHandsFree(),
              ),
              if (_modelProgress case final p?)
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  spacing: 4,
                  children: [
                    const Text('Downloading the on-device speech model…'),
                    LinearProgressIndicator(value: p),
                  ],
                ),
              if (_listening)
                ListTile(
                  leading: const Icon(Icons.hearing),
                  title: Text(
                    _recognizing
                        ? 'One moment…'
                        : _heard.isEmpty
                        ? 'Listening…'
                        : _heard,
                  ),
                  subtitle: const Text('Recognized on this device'),
                ),
              InputDecorator(
                key: const Key('live-transcription'),
                decoration: InputDecoration(
                  labelText: 'Live transcription',
                  helperText: _transcriptStatus,
                  border: const OutlineInputBorder(),
                ),
                child: SelectableText(
                  _transcript.isEmpty ? '—' : _transcript,
                  style: const TextStyle(fontFamily: 'monospace'),
                ),
              ),
              if (_suggestions.isNotEmpty)
                Wrap(
                  spacing: 8,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    const Text('Did you mean'),
                    for (final s in _suggestions)
                      ActionChip(
                        label: Text(describeIntent(s)),
                        onPressed: _busy ? null : () => _pickSuggestion(s),
                      ),
                  ],
                ),
            ]),
          if (_info != null && _desktopSupported) _desktopSection(),
          if (_info != null) _backupSection(),
          if (_info != null)
            _section('Goal', [
              _field(_goal, 'Top-level goal'),
              _field(_evidence, 'Observations, e.g. SubgoalMountNAS=1'),
              Wrap(
                spacing: 8,
                children: [
                  FilledButton.icon(
                    onPressed: _busy ? null : _run,
                    icon: const Icon(Icons.play_arrow),
                    label: const Text('Run cognitive step'),
                  ),
                  OutlinedButton.icon(
                    onPressed: _busy ? null : _editRules,
                    icon: const Icon(Icons.shield),
                    label: const Text('Action rules'),
                  ),
                ],
              ),
            ]),
          if (step != null) ...[
            _section('Goal stack', [
              Wrap(
                crossAxisAlignment: WrapCrossAlignment.center,
                children: [
                  for (final (i, g) in step.goalStack.indexed) ...[
                    if (i > 0) const Icon(Icons.chevron_right),
                    Chip(label: Text(g)),
                  ],
                  if (step.goalStack.isEmpty) const Text('All goals satisfied'),
                ],
              ),
            ]),
            _section('Decision', [
              ListTile(
                leading: const Icon(Icons.bolt),
                title: Text(step.selectedAction ?? 'No action selected'),
                subtitle: const Text('Rate the outcome to reinforce the chain'),
                trailing: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    IconButton(
                      onPressed: _busy ? null : () => _feedback(1),
                      icon: const Icon(Icons.thumb_up),
                    ),
                    IconButton(
                      onPressed: _busy ? null : () => _feedback(-1),
                      icon: const Icon(Icons.thumb_down),
                    ),
                  ],
                ),
              ),
              if (_pending case final req?)
                Card(
                  color: Theme.of(context).colorScheme.tertiaryContainer,
                  child: ListTile(
                    leading: const Icon(Icons.warning_amber),
                    title: Text('Confirm: ${_actionWords(req.action)}?'),
                    subtitle: Text(confirmationNote(req.action)),
                    trailing: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        TextButton(
                          onPressed: _busy ? null : _cancelPending,
                          child: const Text('Cancel'),
                        ),
                        FilledButton(
                          onPressed: _busy ? null : () => _confirm(req),
                          child: const Text('Confirm'),
                        ),
                      ],
                    ),
                  ),
                ),
              if (_undoStack.isNotEmpty)
                Align(
                  alignment: Alignment.centerLeft,
                  child: OutlinedButton.icon(
                    onPressed: _busy ? null : _undo,
                    icon: const Icon(Icons.undo),
                    label: Text('Undo: ${_actionWords(_undoStack.last)}'),
                  ),
                ),
              if (step.impasse != null)
                Card(
                  color: Theme.of(context).colorScheme.errorContainer,
                  child: ListTile(
                    leading: const Icon(Icons.link_off),
                    title: Text('Impasse: no skill bridges ${step.impasse}'),
                    subtitle: const Text(
                      'Asked the swarm. You can also demonstrate it.',
                    ),
                    trailing: TextButton(
                      onPressed: _teach,
                      child: const Text('Teach'),
                    ),
                  ),
                ),
            ]),
            _section('Beliefs', [
              for (final b in step.beliefs)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: Row(
                    children: [
                      SizedBox(
                        width: 170,
                        child: Text(
                          b.predicate,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      Expanded(
                        child: LinearProgressIndicator(
                          value: b.distribution.length > 1
                              ? b.distribution[1]
                              : 0,
                        ),
                      ),
                      SizedBox(
                        width: 48,
                        child: Text(
                          b.distribution.length > 1
                              ? b.distribution[1].toStringAsFixed(2)
                              : '-',
                          textAlign: TextAlign.end,
                        ),
                      ),
                    ],
                  ),
                ),
            ]),
            _section('Skill provenance', [
              for (final p in step.provenance)
                ListTile(
                  dense: true,
                  leading: Icon(
                    p.reputation >= 0.25 ? Icons.verified : Icons.block,
                  ),
                  title: Text(p.skillName),
                  subtitle: Text('author ${_short(p.authorPubkey)}'),
                  trailing: Text('rep ${p.reputation.toStringAsFixed(2)}'),
                ),
            ]),
          ],
        ],
      ),
      floatingActionButton: _info == null
          ? null
          : FloatingActionButton.extended(
              onPressed: _busy ? null : _teach,
              icon: const Icon(Icons.school),
              label: const Text('Teach skill'),
            ),
    );
  }

  Widget _section(String title, List<Widget> children) => Card(
    child: Padding(
      padding: const EdgeInsets.all(12),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        spacing: 8,
        children: [
          Text(title, style: Theme.of(context).textTheme.titleMedium),
          ...children,
        ],
      ),
    ),
  );

  Widget _copyRow(String label, String value) => ListTile(
    contentPadding: EdgeInsets.zero,
    title: Text(label),
    subtitle: SelectableText(
      value,
      style: const TextStyle(fontFamily: 'monospace'),
    ),
    trailing: IconButton(
      icon: const Icon(Icons.copy),
      onPressed: () async {
        await Clipboard.setData(ClipboardData(text: value));
        _toast('$label copied');
      },
    ),
  );
}

Widget _field(TextEditingController c, String label) => TextField(
  controller: c,
  decoration: InputDecoration(
    labelText: label,
    border: const OutlineInputBorder(),
  ),
);

/// What the live transcription field says about a hearing: still listening, working out
/// the words, or done, with the recognizer's confidence and time.
String transcriptStatus(Hearing h) {
  if (h.recognizing) return 'Working out the final words…';
  if (!h.isFinal) return 'Hearing… (partial)';
  if (h.text.isEmpty) return "Didn't hear anything";
  final took = h.took;
  final secs = took == null
      ? ''
      : ' in ${(took.inMilliseconds / 1000).toStringAsFixed(2)} s';
  return 'Final, confidence ${h.confidence.toStringAsFixed(2)}$secs';
}

String _short(String hex) => hex.length > 12 ? '${hex.substring(0, 12)}…' : hex;

/// Collects a demonstration: which predicates were involved, their roles and values.
class TeachDialog extends StatefulWidget {
  const TeachDialog({super.key, required this.goal});
  final String goal;

  @override
  State<TeachDialog> createState() => _TeachDialogState();
}

class _TeachDialogState extends State<TeachDialog> {
  final _name = TextEditingController();
  late final List<(TextEditingController, Role, bool)> _rows = [
    (TextEditingController(text: widget.goal), Role.goal, true),
    (TextEditingController(text: 'Action'), Role.action, true),
  ];

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: const Text('Demonstrate a skill'),
    content: SizedBox(
      width: 480,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        spacing: 8,
        children: [
          _field(_name, 'Skill name'),
          for (final (i, (c, role, value)) in _rows.indexed)
            Row(
              spacing: 8,
              children: [
                Expanded(child: _field(c, 'Predicate')),
                DropdownButton<Role>(
                  value: role,
                  items: [
                    for (final r in Role.values)
                      DropdownMenuItem(value: r, child: Text(r.name)),
                  ],
                  onChanged: (r) => setState(() => _rows[i] = (c, r!, value)),
                ),
                Switch(
                  value: value,
                  onChanged: (v) => setState(() => _rows[i] = (c, role, v)),
                ),
              ],
            ),
          TextButton.icon(
            onPressed: () => setState(
              () => _rows.add((TextEditingController(), Role.context, true)),
            ),
            icon: const Icon(Icons.add),
            label: const Text('Predicate'),
          ),
        ],
      ),
    ),
    actions: [
      TextButton(
        onPressed: () => Navigator.pop(context),
        child: const Text('Cancel'),
      ),
      FilledButton(
        onPressed: () => Navigator.pop(context, (
          _name.text.isEmpty ? 'skill-${widget.goal}' : _name.text,
          [
            for (final (c, role, value) in _rows)
              if (c.text.trim().isNotEmpty)
                PredicateDemo(
                  name: c.text.trim(),
                  role: role,
                  value: value ? 1 : 0,
                ),
          ],
        )),
        child: const Text('Sign & share'),
      ),
    ],
  );
}

/// What the Confirm card says about an action before the user approves it.
String confirmationNote(String action) {
  if (action == 'files.backup') {
    return 'Sigma will copy new and changed files. Your folders are only '
        'read, and you can undo the backup afterwards.';
  }
  if (action.startsWith('desktop.')) {
    return 'Sigma will use your mouse or keyboard. This cannot be undone.';
  }
  return 'This action cannot be undone.';
}

/// Parses one rule per line: `Action > Reverse` (undoable) or `!Action` (irreversible).
List<ActionRule> parseActionRules(String text) => [
  for (final line in text.split('\n').map((l) => l.trim()))
    if (line.startsWith('!'))
      ActionRule(action: line.substring(1).trim(), irreversible: true)
    else if (line.contains('>'))
      ActionRule(
        action: line.split('>')[0].trim(),
        reverse: line.split('>')[1].trim(),
        irreversible: false,
      ),
];

class RulesDialog extends StatefulWidget {
  const RulesDialog({super.key, required this.initial});
  final String initial;

  @override
  State<RulesDialog> createState() => _RulesDialogState();
}

class _RulesDialogState extends State<RulesDialog> {
  late final _text = TextEditingController(text: widget.initial);

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: const Text('Action rules'),
    content: TextField(
      controller: _text,
      minLines: 4,
      maxLines: 10,
      decoration: const InputDecoration(
        helperText:
            'One per line. ActionMountNAS > ActionUnmountNAS makes an '
            'action undoable; !ActionDeleteBackups always asks you first.',
        helperMaxLines: 3,
        border: OutlineInputBorder(),
      ),
    ),
    actions: [
      TextButton(
        onPressed: () => Navigator.pop(context),
        child: const Text('Cancel'),
      ),
      FilledButton(
        onPressed: () => Navigator.pop(context, _text.text),
        child: const Text('Save'),
      ),
    ],
  );
}
