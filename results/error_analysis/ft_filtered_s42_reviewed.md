# Error analysis of the main fine-tuned model (ft_filtered_s42), read by hand

Sample: 40 of the 388 test sentences that contain at least one error, drawn at random (seed 0) by
`python src/error_analysis.py --system ft_filtered_s42 --n 40`. The full sentences, gold and predictions are in
[ft_filtered_s42_sample.md](ft_filtered_s42_sample.md). Each sentence was read and every disagreement with gold was
given one verdict and one kind. A merged or split span counts once even when the scorer counts it as an FP plus an FN.

**69 disagreements in 40 sentences: 50 model errors (72%), 5 gold errors (7%), 14 debatable (20%).**

## Model errors (50)

| Kind | n | Test rows (gold -> prediction) | What would fix it |
|---|---:|---|---|
| Non-entity tagged as an entity (generic noun, title, date, work or award name) | 17 | 221 सहकारी अपील न्यायालयों, सिविल राजस्व न्यायालय -> ORG; 481 स्कूल -> LOC; 532 एक्सप्रेसवे, सूमो -> LOC; 624 आयकर अधिकारियों -> ORG; 646 रामलीला -> LOC; 602 युवा, प्रधानमंत्री x4 -> ORG; 723 भारत (from the award "भारत रत्न") -> LOC; 444 रेस (film "रेस 3") -> ORG; 483 नौ अप्रैल (a date) -> LOC; 695 गोरक्षा (from "गोरक्षा पीठ") -> PER; 793 पालिक (cut from "पालिका") -> ORG | Our spurious-entity rule only looks at single-token entities; extend it to multi-token spans with a span-level entity rate, and raise the share of entity-free sentences toward the test's 14% (train set: 11.4%). A post-filter for words that are almost never entities (प्रधानमंत्री, स्कूल, युवा) is a cheap stop-gap. |
| Span too short: part of the name dropped | 11 | 71 पूर्वी गोदावरी -> गोदावरी; 212 आंध्र कांग्रेस सेवादल -> आंध्र कांग्रेस and कांग्रेस सेवादल -> कांग्रेस (+1 extra fragment); 438 टी वेंकटरमन रेड्डी -> टी वेंकटरमन, टी विनायक रवि रेड्डी -> रेड्डी (+1 extra fragment); 447 रैन बसेरा LOC -> रैन ORG; 589 बीसी रॉय बच्चा अस्पताल -> बीसी रॉय बच्चा; 667 ... एयरोसिटी होटल -> ... एयरोसिटी; 809 लिटन दास -> लिटन | Long multi-part names (Telugu names with initials, institutions ending in अस्पताल / होटल / सेवादल) are rare in 15k rows; more data or targeted sampling of long spans. An encoder tagger (BIO per token) cannot drop the middle of a name; worth comparing. |
| Span too long: title or neighbouring entity pulled in | 6 | 695 करपात्री -> स्वामी करपात्री, दिग्विजय नाथ -> मंहत दिग्विजय नाथ, स्वरुपानंद -> शंकराचार्य स्वामी स्वरुपानंद; 154 देवरिया + श्रीपति मिश्रा -> एसपी देवरिया श्रीपति मिश्रा (one PER); 153 रवजोत सिंह + होशियारपुर -> रवजोत सिंह होशियारपुर (one LOC); 361 तकहर -> न नजदीकी तकहर प्रांत | Our title list (src/noise_rules.py) has civil and military titles but no religious ones (स्वामी, महंत, शंकराचार्य) and no एसपी; add them and re-run the cleaning. Adjacent PER + LOC merges need more examples of "name + place" sequences. |
| Copy error: entity text changed, so it is not in the sentence | 5 | 345 महारावल रतन सिंह -> राजन सिंह; 713 नागेश चंदन पांढरे -> नाेश चंदन पांढरे; 793 जलापूर्ति -> जलपूर्ति विभाग; 296 केन्द्र सरकार -> केंद्र सरकार (spelling normalised); 438 वी | Post-process: snap every predicted text that is not a substring of the sentence to the closest substring (edit distance), or constrain decoding to copy from the input. 56 of 2,029 predicted entities (2.8%) on the full test set are not in the sentence. |
| Repeated mention dropped | 4 | 149 2nd विधान परिषद; 837 2nd लोकसभा; 865 2nd BJP, 2nd ममता | Gold lists every mention. Post-process: repeat an entity as many times as its text occurs in the sentence (tune on validation, since a repeat can also be part of a longer entity). |
| Nested entity: the outer ORG replaced by the inner name | 3 | 594 नरेंद्र मोदी सरकार ORG -> नरेंद्र मोदी PER; 602 मोदी सरकार ORG -> मोदी PER; 483 जम्मू कश्मीर उच्च न्यायालय ORG -> जम्मू कश्मीर LOC + उच्च न्यायालय ORG | The test convention takes the outer span ("X सरकार", "X उच्च न्यायालय" = ORG). Check how train labels these and add a cleaning rule or examples. |
| Whole entity missed | 2 | 616 एकलव्य स्टेडियम (LOC), अर्बन एस्टेट (gold ORG; it is a locality) | More data / epochs. |
| Wrong type, right span | 1 | 514 राहुल भट्ठा (a brick kiln company named after a person) ORG -> PER | Context; more data. Type errors are rare overall: typed F1 0.755 vs type-agnostic 0.775. |
| Output cut at the 256-token limit (invalid JSON) | 1 | 755: a list of 10 athletes; the JSON is cut mid-item, so all 10 gold PER count as missed | All 4 invalid test outputs are this case (rows 85, 226, 491, 755: 16-20 items each when cut). Together they hold 44 gold entities, 10% of the model's 434 false negatives. Raise max_new_tokens to 512 and keep long examples in training (max_len 320 dropped 86 of 15k). Two of the four are stuck in a loop (row 85 "गुरदासपुर" x8, row 491 "कंस" x9); a repetition stop rule would help. |

## Gold errors (5): the model is right or closer than the gold

| Test row | Gold | Model | Note |
|---|---|---|---|
| 403 | एमएसपी = ORG | not tagged | MSP is a minimum support price, not an organisation |
| 514 | पानीपत not tagged | पानीपत LOC | Panipat is a district ("पानीपत के गांव न्यौल्था") |
| 562 | गंगा not tagged | गंगा LOC | the river Ganga ("गंगा स्नान") |
| 713 | जत not tagged | जत LOC | Jat taluka; this test sentence is Marathi, not Hindi |
| 730 | पार्थी not tagged | पार्थी PER | Parthi is the person who withdrew the money |

## Debatable (14): annotation convention, either reading is defensible

| Test row | Gold | Model | Why debatable |
|---|---|---|---|
| 296 (x2) | जम्मू - कश्मीर LOC | जम्मू LOC + कश्मीर LOC | hyphenated pair; gold keeps one span |
| 602 (x5) | (none) | कौशल विकास योजना, मेक इन इंडिया, स्टार्टअप इंडियन, युवा उद्यमी योजना, मुद्रा योजना = ORG | government schemes are not PER/ORG/LOC in the test labels, but the machine-made train labels often call them ORG (cleaning report, row 397905: स्किल इंडिया, डिजिटल इंडिया = ORG) |
| 545 | वेद व्यास कॉलेज मधेपुरा LOC | वेद व्यास कॉलेज ORG + मधेपुरा LOC | colleges are ORG in some test rows and LOC in others |
| 589 | आयुर्विज्ञान महाविद्यालय ORG | same text, LOC | same ORG/LOC ambiguity for institutions |
| 558 | डॉ . मनमोहन सिंह PER | मनमोहन सिंह PER | gold keeps the title, against its own majority convention (0.5% of test PER spans start with a title) |
| 307 | आइपीएल ORG + गवर्निंग काउंसिल ORG | आइपीएल की गवर्निंग काउंसिल ORG | "IPL's governing council" is one body |
| 113 | (none) | शॉटवेल ORG | a 3-word caption; Shotwell is a surname, if anything PER |
| 458 | (none) | बीबीओयू ORG | looks like a university abbreviation in an exam-timetable line |
| 661 | (none) | प्रदेश विश्वविद्यालय ORG | "the state university": a specific body, not a proper name |

## What this says

1. Most remaining errors are **span decisions**, not types: non-entities tagged (17), spans too short (11) or too long (6).
   The type-agnostic F1 (0.775) is only 2 points above the typed F1 (0.755).
2. About **a quarter of the "errors" in the sample are not clearly the model's fault** (5 gold errors + 14 debatable
   of 69). Even the human-labelled test set misses entities and is inconsistent for institutions and titles, so the
   reachable F1 is well below 1 and small differences between systems should be read with that in mind.
3. Two cheap, deterministic fixes target ~10% of the sample (copy errors, dropped repeats) and could be tuned on
   validation without retraining. The two biggest kinds (non-entities, short spans) need data changes.
