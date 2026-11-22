

[Universal PropBank](https://github.com/UniversalPropositions/UP-1.0)
[Propbank Frames](https://github.com/propbank/propbank-frames)

note: tag is only attached to the head of word of the phrase. we can recover the full phrase spans by using HEAD

format: Cols 0–9: Standard Universal Dependencies columns, Col 10: predicate fram id, Col 11+: tags.

a single `.conllu` sentence often has more than 1 verbs, we need to flat into multiple tasks.

datapoint token ud format
```python
 'id': 6, # index in sentence
 'form': 'GoogleOS',
 'lemma': 'GoogleOS',
 'upos': 'PROPN', # universal part of speech
 'xpos': 'NNP', #L anguage-Specific POS
 'feats': {'Number': 'Sing'},
 'head': 4, # parent of this token (0 is root, only the verb's parent is 0)
 'deprel': 'obl',
 'deps': [('obl:into', 4)],
 'misc': {'SpaceAfter': 'No'}
```