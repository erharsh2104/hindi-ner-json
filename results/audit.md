# Naamapadam (hi): dataset card vs data

## Card / loader claims vs measured

| Claim | Measured | Verdict |
|---|---|---|
| hi train rows = 985,787 | 985,787 | MATCH |
| hi validation rows = 13,460 | 13,460 | MATCH |
| hi test rows = 437 | 867 | MISMATCH |
| `ner` holds integer ids (card example: `'ner': [0, 3, 0, 1, ...]`) | raw files hold ['str'] values, e.g. 'B-LOC' | MISMATCH |
| Fields are `words` / `ner` (card) | loader script renames them to `tokens` / `ner_tags` | MISMATCH (naming) |
| Card example ids under the loader's label order ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC']: ['O', 'B-ORG', 'O', 'B-PER', 'O', 'O', 'O', 'O', 'B-ORG', 'O', 'B-LOC', 'I-LOC', 'I-LOC', 'O', 'O', 'O', 'O'] | same sentence in data (row 15): ['O', 'B-LOC', 'O', 'B-PER', 'O', 'O', 'O', 'O', 'B-LOC', 'O', 'B-ORG', 'I-ORG', 'I-ORG', 'O', 'O', 'O', 'O'] | MISMATCH |
| Licence CC0 (card YAML + licence section) | loader script naamapadam.py sets _LICENSE = 'CC BY-NC 4.0' | MISMATCH |
| Usage: `load_dataset('ai4bharat/naamapadam')` | needs a config name ('hi'), and the repo is script-based (naamapadam.py), which `datasets>=4` refuses to run | MISMATCH (instructions out of date) |
| Data Splits table: '(to be updated, see paper for correct numbers)' | card itself flags its numbers as unreliable | NOTE |
| Manually labelled test set for '8 Indic languages' | same card's table lists test rows for all 11 languages | MISMATCH (internal) |

## Per-split statistics

| Metric | train | validation | test |
|---|---|---|---|
| rows | 985787 | 13460 | 867 |
| rows_len_mismatch | 0 | 0 | 0 |
| rows_empty | 0 | 0 | 3 |
| entities_per_row | 2.222 | 2.271 | 2.225 |
| rows_without_entities_pct | 9.57 | 9.56 | 13.96 |
| rows_with_invalid_bio | 3825 | 56 | 7 |
| rows_with_invalid_bio_pct | 0.388 | 0.416 | 0.807 |
| rows_latin_heavy | 799 | 8 | 1 |
| rows_not_nfc | 908 | 24 | 0 |
| rows_with_zero_width_chars | 0 | 0 | 0 |
| tokens_with_whitespace | 0 | 0 | 2 |
| empty_tokens | 0 | 0 | 0 |
| tokens_per_row | {"mean": 22.35, "median": 20, "p5": 6, "p95": 48, "min": 1, "max": 100} | {"mean": 22.61, "median": 20, "p5": 6, "p95": 48, "min": 1, "max": 100} | {"mean": 23.02, "median": 21, "p5": 5, "p95": 49, "min": 1, "max": 93} |
| entities | {"PER": 768300, "ORG": 690196, "LOC": 731591} | {"ORG": 9786, "PER": 10568, "LOC": 10213} | {"ORG": 525, "PER": 790, "LOC": 614} |
| entity_share | {"PER": 0.351, "ORG": 0.315, "LOC": 0.334} | {"PER": 0.346, "ORG": 0.32, "LOC": 0.334} | {"PER": 0.41, "ORG": 0.272, "LOC": 0.318} |
| mean_entity_len_tokens | {"PER": 1.93, "ORG": 2.19, "LOC": 1.28} | {"PER": 1.93, "ORG": 2.17, "LOC": 1.27} | {"PER": 1.94, "ORG": 1.97, "LOC": 1.32} |
| distinct_surface_forms | {"PER": 181090, "ORG": 182477, "LOC": 96737} | {"PER": 6713, "ORG": 6125, "LOC": 3532} | {"PER": 700, "ORG": 402, "LOC": 370} |

## Most frequent entity strings

- **train PER**: मोदी (12328), नरेंद्र मोदी (8897), नरेन्द्र मोदी (4938), राहुल गांधी (4192), अमित शाह (4117), प्रणब मुखर्जी (3626), राजनाथ सिंह (2921), विराट कोहली (2335), श्री नरेन्द्र मोदी (2241), सिंह (2011)
- **train ORG**: कांग्रेस (19631), भाजपा (15675), बीजेपी (5132), सीबीआई (4032), सुप्रीम कोर्ट (3258), भारत सरकार (3219), केंद्र (2759), मंत्रालय (2718), सेना (2383), लोकसभा (2320)
- **train LOC**: भारत (75170), दिल्ली (15871), पाकिस्तान (13779), चीन (7838), महाराष्ट्र (7791), अमेरिका (7297), उत्तर प्रदेश (7264), मुंबई (7195), कश्मीर (7186), पंजाब (6694)
- **test PER**: मोदी (8), अमित शाह (7), राहुल गांधी (7), प्रणब मुखर्जी (6), मनमोहन सिंह (4), सिंह (4), धोनी (4), लाल बहादुर सिंह (4), अहमद पटेल (3), शाहरुख खान (3)
- **test ORG**: भाजपा (28), कांग्रेस (24), सुप्रीम कोर्ट (13), बीजेपी (12), लोकसभा (4), भारत सरकार (4), इनेलो (4), पंजाब सरकार (3), सीबीआई (3), भारतीय सेना (3)
- **test LOC**: भारत (47), दिल्ली (18), पंजाब (10), अमेरिका (9), पाकिस्तान (9), हरियाणा (8), बिहार (7), गुजरात (6), महाराष्ट्र (6), जम्मू (6)
