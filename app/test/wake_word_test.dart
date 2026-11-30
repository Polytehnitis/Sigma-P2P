import 'package:app/voice/wake_word.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  const wake = WakeWord();

  test('the command after the wake word', () {
    expect(wake.command('Sigma, back up my files.'), 'back up my files.');
    expect(wake.command('Hey Sigma back up my files'), 'back up my files');
    expect(wake.command('OK, Sigma: who is a criminal?'), 'who is a criminal?');
    // Recognition slips.
    expect(wake.command('Sigmar, what next?'), 'what next?');
    expect(wake.command('Stigma, what next?'), 'what next?');
    expect(wake.command('sig ma what next'), 'what next');
  });

  test('the wake word alone, and no wake word', () {
    expect(wake.command('Sigma?'), '');
    expect(wake.command('Hey Sigma.'), '');
    expect(wake.command('back up my files'), isNull);
    expect(wake.command('I told Sigma about it'), isNull);
    expect(wake.command(''), isNull);
    expect(wake.command('hey'), isNull);
    expect(wake.command('sugar, what next'), isNull);
  });
}
