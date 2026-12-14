# Final benchmark

14 December 2026 · Reviewer revision `f439a23` · OpenAI API · CPU preprocessing

I froze the reviewer before testing. I ran a fresh review of every annotated cut with audio enabled. The directory contains 21 video files from five episodes. Nine files have no reference notes and were excluded. The reviewer received no strategist notes or earlier review outputs.

## Reference coverage

| Set | Direct recall | Including partials | Direct precision | Actionable precision | Mean cost | Mean time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three development examples | 18/64 (28.1%) | 23/64 (35.9%) | 18/75 (24.0%) | 64/75 (85.3%) | $0.187 | 177 s |
| Two held-out episodes | 3/40 (7.5%) | 9/40 (22.5%) | 3/83 (3.6%) | 50/83 (60.2%) | $0.146 | 156 s |
| Five primary cuts | 21/104 (20.2%) | 32/104 (30.8%) | 21/158 (13.3%) | 114/158 (72.2%) | $0.171 | 169 s |
| Seven alternate cuts | 6/39 (15.4%) | 10/39 (25.6%) | 6/223 (2.7%) | 160/223 (71.7%) | $0.178 | 177 s |
| All annotated cuts | 27/143 (18.9%) | 42/143 (29.4%) | 27/381 (7.1%) | 274/381 (71.9%) | $0.175 | 174 s |

**The reviewer caught 18 of 64 notes on the three examples (28.1%).** That is about eight percentage points above the brief’s reference figure on the development material. The result was uneven. *The Haunted Crew* (episode 01, v2) contributed 13 of the 18 matches. A useful catch was a reaction that lasted only 0.67 seconds before the edit cut to an insert.

**On the two held-out episodes it found 3 of 40 notes directly (7.5%).** Several notes requested specific creative decisions such as changing a line, an interruption or an actor’s intent. The reviewer often suggested a framing or pacing change instead. *The Villain's Therapist* (episode 01, v1) lasted about 210 seconds and used the simpler long-cut path. Its results included repeated notes about the same movement. This is a reason to test longer sequences separately, not evidence that duration alone caused the gap.

**Across the five primary cuts direct recall was 21/104 (20.2%).** This small test does not establish a consistent advantage on unseen episodes. The tool is most useful as an editor’s first pass. Extra suggestions can be worth inspecting without matching a strategist’s exact request.

The totals pool individual reference notes. Each episode has one primary cut. Alternate cuts share scenes and sometimes have only one note, so the 12-cut result describes coverage of the files, not 12 independent episodes. Foxelli’s approximate 20% benchmark was reported in the brief. Its implementation and scoring decisions were unavailable for a controlled comparison.

## Results by cut

I split the videos by episode. All versions of each episode stayed in the same group. *Bound to the Demon King* appears in both groups because I used episode 04 for development and held out episode 06. I scored each version against its own notes.

| ID | Series | Episode | Group | Primary cut | Other annotated cuts |
| --- | --- | --- | --- | --- | --- |
| A | Bound to the Demon King | 04 | Development | v1 | v2 |
| B | Everyone But Her | 12 | Development | v3 | v1, v2, v4 |
| C | The Haunted Crew | 01 | Development | v2 | — |
| D | Bound to the Demon King | 06 | Held out | v2 | v3, v4 |
| E | The Villain's Therapist | 01 | Held out | v1 | v2 |

| Cut | Role | Runtime | Direct / notes | Partial | Useful / returned | Other useful edits | Unsupported or duplicate | Median offset | Cost | Processing | Warnings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · v1 | Primary · dev | 155 s | 2/12 | 2 | 19/23 | 15 | 4 | 0.84 s | $0.1922 | 200 s | 0 |
| B · v3 | Primary · dev | 166 s | 3/14 | 2 | 22/26 | 17 | 4 | 0.25 s | $0.1917 | 168 s | 0 |
| C · v2 | Primary · dev | 87 s | 13/38 | 1 | 23/26 | 9 | 3 | 0.24 s | $0.1784 | 164 s | 0 |
| D · v2 | Primary · holdout | 156 s | 2/16 | 3 | 20/22 | 15 | 2 | 0.30 s | $0.1909 | 189 s | 0 |
| E · v1 | Primary · holdout | 210 s | 1/24 | 3 | 30/61 | 26 | 31 | 0.30 s | $0.1002 | 123 s | 0 |
| A · v2 | Alternate · dev | 157 s | 1/12 | 1 | 19/23 | 17 | 4 | 1.25 s | $0.1867 | 199 s | 0 |
| B · v1 | Alternate · dev | 165 s | 1/5 | 0 | 20/27 | 19 | 7 | 0.08 s | $0.1926 | 179 s | 0 |
| B · v2 | Alternate · dev | 166 s | 2/7 | 2 | 22/28 | 18 | 6 | 1.32 s | $0.1906 | 171 s | 1 |
| B · v4 | Alternate · dev | 169 s | 1/1 | 0 | 24/29 | 23 | 5 | 0.40 s | $0.1922 | 179 s | 0 |
| D · v3 | Alternate · holdout | 170 s | 0/3 | 0 | 24/27 | 24 | 3 | — | $0.1924 | 199 s | 2 |
| D · v4 | Alternate · holdout | 173 s | 0/1 | 0 | 23/30 | 23 | 7 | — | $0.1898 | 199 s | 0 |
| E · v2 | Alternate · holdout | 185 s | 1/10 | 1 | 28/59 | 26 | 31 | 0.91 s | $0.0998 | 113 s | 1 |

The 12 reviews cost an estimated **$2.097** in total. The highest estimate was $0.1926. Median processing time was 179 seconds. Timing covers local preparation through the final response, excluding browser upload and scoring. Up to three reviews overlapped, with local preparation serialized. Costs use configured API rates, measured usage and audio duration. Hosting is excluded.

All five primary reviews finished without warnings. Three alternate cuts used fallback behavior. B v2 lacked some whole-episode checks. D v3 retained sequence reviews after invalid whole-cut evidence and kept earlier suggestions where final checks failed. E v2 marked four suggestions as unchecked because frame checks were unavailable. I scored the returned results as shown, including these suggestions.

## Which issues matched?

Counts use the reference category. A match requires the same underlying problem, even if the reviewer used a different category name.

| Reference category | Development | Held out | All 12 cuts |
| --- | ---: | ---: | ---: |
| Audio | 3/10 (30.0%) | 0/5 (0.0%) | 3/21 (14.3%) |
| Character consistency | 0/1 (0.0%) | 0/1 (0.0%) | 0/3 (0.0%) |
| Continuity | 1/5 (20.0%) | 1/2 (50.0%) | 2/10 (20.0%) |
| Story | 13/42 (31.0%) | 2/30 (6.7%) | 20/98 (20.4%) |
| Visual defects | 1/6 (16.7%) | 0/2 (0.0%) | 2/11 (18.2%) |

## How I scored the reviews

- **Direct recall** counts the same editorial issue within ±3 seconds. Each finding and each reference can earn credit once. The median offset uses only direct matches.
- **Partial** means the reviewer identified a related problem with a different emphasis or remedy. The inclusive column adds those matches. It is a secondary measure.
- **Direct precision** divides direct matches by all findings. Additional useful edits earn no recall credit.
- **Actionable precision** is the estimated share of suggestions worth acting on, including independent edits the strategist did not list. Unsupported claims and duplicates count against it. It is a subjective assessment.
- I used an AI-assisted offline review of candidate matches, sampled frames and selected audio. The judgments were made with access to the references and have not been independently validated by a Foxelli strategist. The evaluator checks reference uniqueness, timing and output alignment. No reference text enters the inference pipeline.

## Priority filter

| Set | Direct recall | Useful / shown |
| --- | ---: | ---: |
| Three development examples | 5/64 (7.8%) | 20/24 (83.3%) |
| Two held-out episodes | 1/40 (2.5%) | 7/11 (63.6%) |
| Five primary cuts | 6/104 (5.8%) | 27/35 (77.1%) |
| Seven alternate cuts | 3/39 (7.7%) | 49/59 (83.1%) |
| All annotated cuts | 9/143 (6.3%) | 76/94 (80.9%) |

The app opens on All. Priority is a smaller visual shortlist. The timing, cost and headline metrics above cover the entire review.

See the [one-page write-up](approach-and-accuracy.pdf) and [evaluation instructions](evaluation.md). The source videos, private notes, per-finding judgments and raw provider usage stay outside version control.
