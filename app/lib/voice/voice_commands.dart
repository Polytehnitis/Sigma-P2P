import '../avatar/avatar_mood.dart' show humanize;
import '../src/rust/api/agent.dart';

/// What spoken (or typed) language may do to the agent. There is deliberately no way to
/// confirm an action here: only the Confirm button holds the confirmation token.
abstract class VoiceActions {
  /// Pushes a goal and runs a cycle.
  Future<void> setGoal(String goal);

  /// Hard evidence (`certain`) or one cycle of soft evidence, then a cycle.
  Future<void> observe(
    String predicate,
    int value, {
    required double confidence,
  });
  Future<void> think();
  Future<void> feedback(double reward);
  Future<void> undo();
  Future<void> cancel();
  Future<void> teach();

  /// A sentence on what Sigma is doing and why.
  String explain();

  /// The answer to a general question from Sigma's built-in knowledge ("what is 47 plus
  /// 38?", "what is a fork?"), or null when it has none.
  Future<String?> answer(String question);

  /// Remembers a statement the user made ("Cuba is a hostile nation.", "When an American
  /// sells weapons to a hostile nation, that American is a criminal.") or forgets one
  /// ("forget that …"), and returns Sigma's reply. Null when it is not a statement.
  Future<String?> tell(String sentence);

  /// The action waiting for the user's confirmation, if any.
  String? get pendingAction;

  /// Whether there is an action to undo.
  bool get canUndo;

  /// Whether Sigma may use the mouse and keyboard (the user's switch).
  bool get desktopControl;

  /// Plain words for a desktop action (`desktop.double_click` -> "double-click").
  String actionWords(String action);

  /// What came of the last desktop or file action Sigma carried out, as it checked it
  /// (null when the last step ran none).
  ActionOutcome? get lastActionOutcome;
}

/// Whether an action worked, as Sigma checked it, and what it saw.
class ActionOutcome {
  const ActionOutcome({required this.ok, required this.message});
  final bool ok;
  final String message;
}

/// The answer to one utterance: what Sigma says, and readings to offer when it is unsure.
class VoiceReply {
  const VoiceReply(this.text, {this.suggestions = const []});
  final String text;

  /// "Did you mean…?" choices. Picking one should teach the phrase (see [teachPhrase]).
  final List<SpokenIntent> suggestions;
}

/// Spoken observations at or above this confidence become hard evidence; below it they are
/// perceived as uncertain evidence for one cycle.
const hardEvidenceConfidence = 0.7;

/// Plain-words description of an intent, for replies and suggestion chips.
String describeIntent(SpokenIntent i) {
  final p = humanize(i.predicate ?? '');
  return switch (i.kind) {
    IntentKind.setGoal => p,
    IntentKind.observe => i.value == 1 ? '$p is true' : '$p is not true',
    IntentKind.think => 'think about what to do next',
    IntentKind.feedback => i.value == 1 ? 'that was good' : 'that was bad',
    IntentKind.undo => 'undo the last action',
    IntentKind.cancel => 'cancel the waiting action',
    IntentKind.confirmRequested => 'approve the waiting action',
    IntentKind.teach => 'teach a skill',
    IntentKind.explain => 'say what I am doing',
  };
}

/// Turns interpretations into agent calls and a reply.
class VoiceCommands {
  VoiceCommands(this.actions, {this.stepPause = const Duration(seconds: 2)});
  final VoiceActions actions;

  /// How long to wait after opening something before the next command said in the same
  /// breath ("open Notepad and type hello"), so the window is there to type into.
  final Duration stepPause;

  /// After Sigma asked "What should I open?": the words to put before the answer.
  String? _followUp;

  /// Takes the words to put before this answer, if Sigma just asked what a command is about
  /// ("open" after "What should I open?"). Asked once: the next utterance clears it.
  String? takeFollowUp() {
    final f = _followUp;
    _followUp = null;
    return f;
  }

  /// Acts on one utterance. `said` is the text as heard or typed (the interpretation's
  /// normalized form drops the punctuation and possessives a question may need).
  ///
  /// Commands and taught phrases come first, so "what next?" still thinks. A question is then
  /// asked of Sigma's knowledge, and only then read as a guessed goal or observation. Only
  /// questions are asked: the knowledge also describes bare things, and "clean the desk"
  /// should be a goal, not "A desk is a kind of furniture". A statement that is not a
  /// command ("Cuba is a hostile nation.") is remembered.
  Future<VoiceReply> handle(Interpretation i, {String? said}) async {
    final intent = i.intent;
    // "Open": the command is clear but not what to open, so ask.
    if (intent == null && i.question != null) {
      _followUp = i.followUp;
      return VoiceReply(i.question!);
    }
    final direct =
        intent != null &&
        (i.route == InterpretationRoute.taught ||
            i.route == InterpretationRoute.fastPath);
    if (!direct) {
      final question = (said ?? i.normalized).trim();
      // A guessed goal is something to do: it is never remembered as a fact instead
      // ("turn off the lights" once became "Got it: Turn off the lights." and nothing ran).
      final request = intent?.kind == IntentKind.setGoal;
      // "When the NAS is mounted, back up." or "Obama became president in 2009." is a
      // statement to remember, even though it starts like (or has a number like) a question.
      final statement = !request && looksLikeStatement(question);
      if (statement) {
        final told = await actions.tell(question);
        if (told != null && told.isNotEmpty) return VoiceReply(told);
      }
      if (looksLikeQuestion(question)) {
        final answer = await actions.answer(question);
        if (answer != null && answer.isNotEmpty) return VoiceReply(answer);
      } else if (!statement && !request && question.isNotEmpty) {
        final told = await actions.tell(question);
        if (told != null && told.isNotEmpty) return VoiceReply(told);
      }
      if (intent == null) {
        if (smallTalk(i.normalized) case final reply?) return VoiceReply(reply);
      }
    }
    if (intent == null) {
      final options = [for (final a in i.alternatives) a.intent];
      return VoiceReply(
        i.normalized.isEmpty
            ? "I didn't catch that."
            : options.isEmpty
            ? "Sorry, I don't understand \"${i.normalized}\" yet."
            : 'Did you mean…?',
        suggestions: options,
      );
    }
    if (i.then.isEmpty) return run(intent, confidence: i.confidence);
    // "Open Notepad and type hello": each command in turn, and one reply for them all.
    final replies = <String>[];
    var previous = intent;
    for (final next in [intent, ...i.then]) {
      if (next != intent &&
          (previous.predicate ?? '').startsWith('desktop.open')) {
        await Future<void>.delayed(stepPause);
      }
      final reply = await run(next, confidence: i.confidence);
      replies.add(reply.text);
      previous = next;
      // Desktop control is off: say so once, and do not try the rest.
      if (reply.text.startsWith('To ')) break;
    }
    return VoiceReply(replies.join(' '));
  }

  /// Carries out one intent (also used when the user picks a suggestion).
  Future<VoiceReply> run(SpokenIntent intent, {double confidence = 1}) async {
    final p = intent.predicate ?? '';
    switch (intent.kind) {
      case IntentKind.setGoal when p.startsWith('desktop.'):
        // A desktop command the user gave in so many words: done at once, no Confirm tap.
        final words = actions.actionWords(p);
        if (!actions.desktopControl) {
          return VoiceReply(
            'To $words, first turn on "Let Sigma use my mouse and keyboard", '
            'then ask me again.',
          );
        }
        await actions.setGoal(p);
        // Not read from the user's own words (a guessed reading): it waits for the tap.
        if (actions.pendingAction == p) {
          return VoiceReply('To let me $words, tap Confirm.');
        }
        // Sigma checks what its actions did, and says so: a failure is never an "OK".
        final outcome = actions.lastActionOutcome;
        if (outcome != null && !outcome.ok) {
          final m = outcome.message;
          return VoiceReply(
            m.startsWith('I ') ? 'Sorry, $m.' : "Sorry, I couldn't $words: $m.",
          );
        }
        if (outcome != null && outcome.message != words) {
          return VoiceReply('Done: ${outcome.message}.');
        }
        // A plain click is where the pointer is.
        final here = p.contains('click') && !p.contains('(')
            ? ' where the mouse pointer is'
            : '';
        return VoiceReply('OK, I will $words$here.');
      case IntentKind.setGoal:
        await actions.setGoal(p);
        return VoiceReply('OK, I will ${humanize(p)}.');
      case IntentKind.observe:
        await actions.observe(p, intent.value, confidence: confidence);
        final sure = confidence >= hardEvidenceConfidence;
        return VoiceReply(
          sure
              ? 'Noted: ${describeIntent(intent)}.'
              : 'I think you said ${describeIntent(intent)}. I will keep that in mind.',
        );
      case IntentKind.think:
        await actions.think();
        return const VoiceReply('Let me think.');
      case IntentKind.feedback:
        final good = intent.value == 1;
        await actions.feedback(good ? 1 : -1);
        return VoiceReply(
          good ? "Thanks! I'll do that again." : "Sorry. I'll do that less.",
        );
      case IntentKind.undo:
        if (!actions.canUndo) {
          return const VoiceReply('There is nothing to undo.');
        }
        await actions.undo();
        return const VoiceReply('Undoing that.');
      case IntentKind.cancel:
        if (actions.pendingAction == null) {
          return const VoiceReply('There is nothing to cancel.');
        }
        await actions.cancel();
        return const VoiceReply('Cancelled. I will not do it.');
      case IntentKind.confirmRequested:
        // Never confirmed by voice: the token lives only behind the Confirm button.
        final pending = actions.pendingAction;
        return VoiceReply(
          pending == null
              ? 'Nothing is waiting for your approval.'
              : 'To let me ${humanize(pending)}, tap Confirm. '
                    'Actions that cannot be undone need your tap, not your voice.',
        );
      case IntentKind.teach:
        await actions.teach();
        return const VoiceReply('Show me how.');
      case IntentKind.explain:
        return VoiceReply(actions.explain());
    }
  }
}

/// Replies to greetings and questions about Sigma itself, which are not commands or
/// knowledge. Null for anything else.
String? smallTalk(String normalized) {
  final words = normalized
      .toLowerCase()
      .replaceAll(RegExp(r"[^a-z' ]"), ' ')
      .split(RegExp(r'\s+'))
      .where((w) => w.isNotEmpty && w != 'sigma')
      .join(' ');
  const greetings = {
    'hi',
    'hello',
    'hey',
    'hi there',
    'hello there',
    'hey there',
    'good morning',
    'good afternoon',
    'good evening',
  };
  if (greetings.contains(words)) {
    return 'Hello! Ask me something, like what is a fork, '
        'or tell me what to do.';
  }
  const identity = {
    'who are you',
    'what are you',
    'what is your name',
    'what your name',
    'your name',
  };
  if (identity.contains(words)) {
    return "I'm Sigma, your cognitive agent. I run on your own devices, "
        'learn skills, and answer what I know.';
  }
  return null;
}

const _questionWords = {
  'what', 'who', 'whom', 'whose', 'where', 'which', 'when', 'why', 'how', //
  'is', 'are', 'was', 'were', 'can', 'could', 'does', 'do', 'did', 'will', //
  'add', 'subtract', 'calculate', 'compute', 'tell', //
  'list', 'show', 'read', // "list my Documents folder", "read the folder names"
  'describe', // "describe the screen"
  'google',
  'search',
  'look',
  'define', // "google Marie Curie", "look up Ada Lovelace"
};

/// Whether `text` asks something (rather than tells Sigma to do something or that something
/// is so): it ends with a question mark, starts with a question word, or has a number in it
/// ("47 plus 38").
/// Whether an utterance reads as a statement to remember first: it ends with a full stop or
/// an exclamation mark, or it is a conditional ("when …, …", "if …, …").
bool looksLikeStatement(String text) {
  final t = text.trim().toLowerCase();
  if (t.isEmpty || t.endsWith('?')) return false;
  // "Write a Python function that reverses a string." asks for code, it tells nothing.
  if (_requestWords.contains(_firstWord(t))) return false;
  if (t.endsWith('.') || t.endsWith('!')) return true;
  return RegExp(r'^(when|whenever|if|once)\b').hasMatch(t) && t.contains(',');
}

bool looksLikeQuestion(String text) {
  final t = text.trim().toLowerCase();
  if (t.isEmpty) return false;
  if (t.endsWith('?') || RegExp(r'\d').hasMatch(t)) return true;
  final first = _firstWord(t);
  return _questionWords.contains(first) || _requestWords.contains(first);
}

/// The first word, past "sigma", "hey" and "please" (empty when there is none).
String _firstWord(String lower) {
  final words = lower
      .replaceAll(RegExp(r"[^a-z' ]"), ' ')
      .split(RegExp(r'\s+'))
      .where(
        (w) => w.isNotEmpty && w != 'sigma' && w != 'hey' && w != 'please',
      );
  return words.isEmpty ? '' : words.first;
}

/// Requests Sigma answers in the chat rather than does on the desktop: "write a Python
/// function that reverses a string" is code to show, not text to type ("write 'hello'",
/// quoted, is still typing: the command reader takes that first).
const _requestWords = {
  'write',
  'generate',
  'implement',
  'assess',
  'lint',
  'review',
  'profile',
  'benchmark',
};
