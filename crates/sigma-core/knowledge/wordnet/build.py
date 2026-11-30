#!/usr/bin/env python3
"""Builds wordnet.txt, the WordNet subset Sigma ships, from a WordNet 3.0 `dict` folder.

    python3 build.py /path/to/wordnet/dict > wordnet.txt

Kept: every synset with at least one sense tagged in SemCor (index.sense counts), and the
hypernyms of those synsets up to the top. That is the everyday vocabulary, about a quarter
of WordNet's synsets.

Output lines:
    s <pos><offset> <count> <lemma>:<sense>,... <hypernym>,...
    x <pos> <inflected form> <base form>      (morphological exceptions, *.exc)
pos is n, v, a or r (adjective satellites are folded into a). Lemmas keep WordNet's
underscores for spaces ("turn_on") and its capitals for names ("Cuba").
"""
import collections
import os
import sys

d = sys.argv[1]
POS = {'n': 'noun', 'v': 'verb', 'a': 'adj', 'r': 'adv'}
SS = {'1': 'n', '2': 'v', '3': 'a', '4': 'r', '5': 'a'}

synsets = {}
for p, f in POS.items():
    for line in open(os.path.join(d, 'data.' + f), encoding='latin1'):
        if line.startswith('  '):
            continue
        parts = line.split(' | ')[0].split()
        off, ss = parts[0], parts[2]
        ss = 'a' if ss == 's' else ss
        w = int(parts[3], 16)
        # Case is kept: "Cuba" and "American" are names.
        lemmas = [parts[4 + 2 * i] for i in range(w)]
        # Adjective markers such as "(a)" or "(p)".
        lemmas = [l.split('(')[0] for l in lemmas]
        i = 4 + 2 * w
        hypernyms = []
        for _ in range(int(parts[i])):
            sym, o, pp = parts[i + 1], parts[i + 2], parts[i + 3]
            i += 4
            if sym in ('@', '@i'):
                hypernyms.append(('a' if pp == 's' else pp) + o)
        synsets[ss + off] = (lemmas, hypernyms)

count = collections.Counter()
sense = {}
for line in open(os.path.join(d, 'index.sense')):
    key, off, num, c = line.split()
    lemma, rest = key.split('%')
    s = SS[rest[0]] + off
    count[s] += int(c)
    sense[(s, lemma)] = int(num)

keep = {s for s in synsets if count[s] > 0}
stack = list(keep)
while stack:
    for h in synsets[stack.pop()][1]:
        if h not in keep:
            keep.add(h)
            stack.append(h)

out = sys.stdout
words = set()
for s in sorted(keep):
    lemmas, hypernyms = synsets[s]
    seen = []
    for l in lemmas:
        if l not in seen:
            seen.append(l)
    words.update(l.lower() for l in seen)
    ls = ','.join(f'{l}:{sense.get((s, l.lower()), 99)}' for l in seen)
    hs = ','.join(h for h in hypernyms if h in keep)
    out.write(f's {s} {count[s]} {ls} {hs}\n')
for p, f in POS.items():
    for line in open(os.path.join(d, f + '.exc'), encoding='latin1'):
        parts = line.split()
        if len(parts) >= 2 and parts[1] in words:
            out.write(f'x {p} {parts[0]} {parts[1]}\n')
