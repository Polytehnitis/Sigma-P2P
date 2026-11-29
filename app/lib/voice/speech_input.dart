import 'dart:async';
import 'dart:typed_data';

import 'package:record/record.dart';

import '../src/rust/api/speech.dart' as rust;
import 'endpointer.dart';
import 'speech_model.dart';

/// What the recognizer heard so far. `isFinal` marks the end of an utterance.
class Hearing {
  const Hearing(
    this.text, {
    this.isFinal = false,
    this.confidence = 0,
    this.recognizing = false,
    this.took,
  });
  final String text;
  final bool isFinal;

  /// The recognizer's confidence in a final `text`, in [0, 1].
  final double confidence;

  /// The user stopped speaking and the words are being worked out.
  final bool recognizing;

  /// How long the recognizer took to work out a final `text`.
  final Duration? took;
}

/// A source of spoken utterances. One `listen` call hears one utterance.
abstract class SpeechInput {
  /// Partial hearings, then one final hearing (empty text if nothing was understood).
  Stream<Hearing> listen();

  /// Ends the current utterance early; what was heard so far becomes final.
  Future<void> stop();

  void dispose();
}

/// Turns one utterance (16 kHz mono samples) into text with the recognizer's confidence.
typedef Transcriber = Future<({String text, double confidence})> Function(
  Float32List samples,
);

/// On-device recognition with whisper.cpp (in the Rust core, Parakeet or Whisper): the
/// microphone (16 kHz mono PCM) is recorded until the user stops speaking. While they speak,
/// what was heard so far is transcribed again and again, quickly, so the words show up as
/// they come; when they stop, the whole utterance is transcribed once more, carefully.
/// No audio or text leaves the device.
class OnDeviceSpeechInput implements SpeechInput {
  OnDeviceSpeechInput(
    this.model, {
    Future<void> Function(String modelPath)? load,
    Transcriber? transcribe,
    Transcriber? transcribePartial,
    AudioRecorder? recorder,
    this.partialEvery = const Duration(milliseconds: 400),
  }) : _load =
           load ??
           ((path) => rust.loadSpeechModel(
             modelPath: path,
             engine: model.spec.engine,
           )),
       _transcribe = transcribe ?? _rustTranscribe,
       _transcribePartial = transcribePartial ?? _rustTranscribePartial,
       _recorder = recorder ?? AudioRecorder();

  final SpeechModelStore model;
  final Future<void> Function(String modelPath) _load;
  final Transcriber _transcribe;
  final Transcriber _transcribePartial;
  final AudioRecorder _recorder;
  static const sampleRate = 16000;

  /// At most how often the words so far are worked out again, while the user speaks. A
  /// partial transcription never overlaps another, so a slow device just updates less often.
  final Duration partialEvery;

  bool _loaded = false;
  StreamController<Hearing>? _out;
  StreamSubscription<Uint8List>? _mic;
  Endpointer? _endpointer;
  final _audio = BytesBuilder(copy: false);

  /// A partial transcription is running.
  bool _partialRunning = false;

  /// Bytes of audio the last partial transcription was given.
  int _partialAt = 0;
  final _sincePartial = Stopwatch();

  /// The last partial words shown.
  String _partial = '';

  static Future<({String text, double confidence})> _rustTranscribe(
    Float32List samples,
  ) async {
    final h = await rust.transcribeSpeech(samples: samples);
    return (text: h.text, confidence: h.confidence);
  }

  static Future<({String text, double confidence})> _rustTranscribePartial(
    Float32List samples,
  ) async {
    final h = await rust.transcribePartialSpeech(samples: samples);
    return (text: h.text, confidence: h.confidence);
  }

  @override
  Stream<Hearing> listen() {
    final out = _out = StreamController<Hearing>();
    _start(out);
    return out.stream;
  }

  Future<void> _start(StreamController<Hearing> out) async {
    try {
      if (!model.installed) {
        throw const SpeechModelException('The speech model is not installed.');
      }
      if (!await _recorder.hasPermission()) {
        throw const SpeechModelException('Microphone access was denied.');
      }
      if (!_loaded) {
        await _load(model.file.path);
        _loaded = true;
      }
      _audio.clear();
      _partialAt = 0;
      _partial = '';
      _sincePartial
        ..reset()
        ..start();
      final endpointer = _endpointer = Endpointer(sampleRate: sampleRate);
      final pcm = await _recorder.startStream(
        const RecordConfig(
          encoder: AudioEncoder.pcm16bits,
          sampleRate: sampleRate,
          numChannels: 1,
          // Whisper is trained on clean speech; the platform's own cleanup helps it.
          noiseSuppress: true,
          echoCancel: true,
        ),
      );
      _mic = pcm.listen((bytes) {
        _audio.add(bytes);
        switch (endpointer.add(pcm16ToFloat(bytes))) {
          case Endpoint.listening:
            _maybePartial(out);
          case Endpoint.spoken || Endpoint.tooLong:
            stop();
          case Endpoint.nothing:
            _finish(transcribe: false);
        }
      }, onError: (Object e) => _finish(error: e));
    } catch (e) {
      _finish(error: e);
    }
  }

  /// Works out the words so far, if the user has started speaking, enough new audio came in
  /// and no partial transcription is running already.
  void _maybePartial(StreamController<Hearing> out) {
    if (_partialRunning || !(_endpointer?.heardSpeech ?? false)) return;
    if (_sincePartial.elapsed < partialEvery) return;
    // Under a fifth of a second of new audio would hardly change the words.
    if (_audio.length - _partialAt < sampleRate ~/ 5) return;
    _partialRunning = true;
    _partialAt = _audio.length;
    _sincePartial
      ..reset()
      ..start();
    final samples = pcm16ToFloat(_audio.toBytes());
    Future.sync(() => _transcribePartial(samples))
        .then((h) {
          final text = h.text.trim();
          // The utterance may have ended while this ran: then the final words are on their way.
          if (identical(_out, out) && !out.isClosed && text != _partial) {
            _partial = text;
            out.add(Hearing(text, confidence: h.confidence));
          }
        })
        // A failed look at the words so far is not worth stopping for; the final one counts.
        .catchError((Object _) {})
        .whenComplete(() => _partialRunning = false);
  }

  /// Ends the utterance now. Tapping stop while speaking still transcribes what was said.
  @override
  Future<void> stop() => _finish(
    // Or a second of audio: a quiet voice may never have crossed the loudness bar.
    transcribe:
        (_endpointer?.heardSpeech ?? false) || _audio.length >= 2 * sampleRate,
  );

  Future<void> _finish({Object? error, bool transcribe = false}) async {
    final out = _out;
    _out = null;
    _endpointer = null;
    await _mic?.cancel();
    _mic = null;
    if (await _recorder.isRecording()) await _recorder.stop();
    if (out == null || out.isClosed) return;
    try {
      if (error != null) throw error;
      var heard = (text: '', confidence: 0.0);
      final clock = Stopwatch()..start();
      if (transcribe) {
        out.add(Hearing(_partial, recognizing: true));
        heard = await _transcribe(pcm16ToFloat(_audio.takeBytes()));
      }
      out.add(
        Hearing(
          heard.text.trim(),
          isFinal: true,
          confidence: heard.confidence,
          took: transcribe ? clock.elapsed : null,
        ),
      );
    } catch (e) {
      out.addError(e);
    } finally {
      _audio.clear();
      await out.close();
    }
  }

  @override
  void dispose() {
    _finish();
    _recorder.dispose();
  }
}

/// Little-endian signed 16-bit PCM to floats in [-1, 1).
Float32List pcm16ToFloat(Uint8List bytes) {
  final data = ByteData.sublistView(bytes);
  final out = Float32List(bytes.length ~/ 2);
  for (var i = 0; i < out.length; i++) {
    out[i] = data.getInt16(i * 2, Endian.little) / 32768.0;
  }
  return out;
}
