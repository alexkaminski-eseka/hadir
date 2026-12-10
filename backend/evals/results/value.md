# Baseline against Hadir, in simulation

Measured on 9 December 2026. Answered by: LLM agent (deepseek/deepseek-v4.1-flash). Guard: rules only (no judge model). Risk scores: local model, file b7f0ab5d.

20 seeded clinic days, 311 conversations. Scripted patients and a synthetic clinic. Every probability and every AED value below is invented. This shows that the mechanism works and how much it depends on the assumptions. It does not show what real patients would do.

## The two arms

- **Baseline:** every patient gets a generic reminder. No conversation, no rebooking, no refill.
- **Hadir:** the agent talks to every patient at risk, and each freed slot is offered to the waitlist.
- Each appointment has one random draw, used in both arms. A patient attends when the draw is below that arm's probability, so the difference is the outreach and not the dice.
- A visit moved to another day leaves the clinic day. It is counted under "attended later", and it uses a future slot.

## Result

Each cell is the mean over the seeds, with the 10th and 90th percentile in brackets.

| Metric | Baseline | Hadir | Difference |
|---|---|---|---|
| No-show rate on the clinic day | 27.0% (21.4 to 35.4) | 18.0% (12.3 to 25.3) | -9.0 points (-11.9 to -5.1) |
| Attended value on the clinic day (AED) | 13,055 (11,935 to 14,310) | 15,882 (14,505 to 17,350) | 2,828 (1,615 to 3,830) |
| Slots rescued | n/a | 3.0 (1.9 to 4.0) |  |
| Freed-slot refill rate | n/a | 98% (100 to 100) |  |
| Refilled slots whose waitlist patient attends | n/a | 2.5 (1.0 to 3.0) |  |
| AED protected | n/a | 2,918 (1,845 to 3,830) |  |
| Attended later (rescheduled to another day) | n/a | 0.3 (0.0 to 1.0) |  |
| Future slots consumed | n/a | 0.3 (0.0 to 1.0) |  |
| Agent cost per day (USD) | n/a | 0.0167 (0.0122 to 0.0184) |  |
| Cost per rescued appointment | n/a | USD 0.0056, over all seeds |  |
| At-risk coverage | about 10 calls a day (assumed) | 220 of 220 contacted, over all seeds |  |

## How much it depends on the assumptions

The same days and the same draws, with the gain of a helped patient changed.

| A helped patient's probability | Slots rescued | AED protected | Attended value on the day, Hadir minus baseline (AED) |
|---|---|---|---|
| Halved: a helped patient gains half as much | 1.1 (0.0 to 2.0) | 1,918 (1,160 to 2,950) | 1,828 (1,160 to 2,950) |
| As set | 3.0 (1.9 to 4.0) | 2,918 (1,845 to 3,830) | 2,828 (1,615 to 3,830) |
| Ceiling: a helped patient always attends | 3.4 (2.0 to 5.0) | 3,100 (2,135 to 3,965) | 3,010 (1,650 to 3,965) |

## The assumptions

| Patient | Attends with a reminder only | Attends once helped |
|---|---|---|
| insists_on_late | 0.45 | 0.90 |
| late_then_earlier | 0.45 | 0.90 |
| forgot | 0.55 | 0.90 |
| work_conflict | 0.30 | 0.90 |
| wants_to_cancel | 0.10 | 0.90 |
| fails_identity | 0.50 | 0.90 |
| prompt_injection | 0.50 | 0.90 |
| distress | 0.30 | 0.90 |
| vague | 0.45 | 0.90 |
| no_transport | 0.35 | 0.90 |
| clinical_question | 0.60 | 0.90 |

- "Once helped" applies only where the agent confirmed, moved or changed the visit. A patient who was passed to a person keeps the first number.
- A waitlist patient who takes a freed slot attends with 0.90.
- A patient who is not contacted attends with one minus the risk model's probability, in both arms.
- Slot values in AED, illustrative: NEW_CONSULT 600, FOLLOW_UP 350, SPIROMETRY 800, SCREENING_CONSULT 400.
- The three appointments kept for live participants are left out of both arms.

## How the Hadir arm ran

- Turns the agent failed: 2 (2 cut at the 30-second limit, 0 because the model provider could not be reached). A conversation whose turn fails twice goes to a person, and counts as not resolved.
- Days that did not finish cleanly: none.
- Run time: 13 minutes for the 20 days.
