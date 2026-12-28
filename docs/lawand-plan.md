# Lawand's plan: Tuesday 29 December to Friday 1 January

**Goal:** a live demo for Monday 4 January that works on someone the AI has never seen.

Run every command in the VS Code terminal, from the main project folder.

**Where we are:** trained on one of us and tested on the other, the AI gets about 80% right. Its main mistake is mixing up **thumbs up** and **fist**.

## Tuesday: record better clips (about 45 minutes)

- [ ] Get the new programs: `.\.venv\Scripts\python sync.py`
- [ ] Try the live version: `.\.venv\Scripts\python model\live_gestures.py`
- [ ] Record again: `.\.venv\Scripts\python model\record_gestures.py`. Type `lawoooos_2` as the name.
- [ ] Do what the yellow text says each time (left hand, closer, slower and so on). Our first clips were too alike.
- [ ] Fist: tuck the thumb **in**. Thumbs up: stretch the thumb **right out**.
- [ ] Sync.

## Wednesday: add 3 new people (about 15 minutes each)

- [ ] Ask 3 adult friends or relatives. Tell them it saves points of their hands and body, not video, to our private GitHub, and that these can't be fully removed later. Only record people who say yes.
- [ ] Record them as `p3`, `p4` and `p5`. Don't use their real names.
- [ ] Sync after each person.

Do not record deaf signers or anyone under 18 with this program.

## Thursday: train and find mistakes (about 1 hour)

- [ ] Train: `.\.venv\Scripts\python model\train_gestures.py`
- [ ] Write down the score for each person and the gesture it gets wrong most.
- [ ] Target: at least 80% on **every** person.
- [ ] If one gesture is weak, record it with one more person, then train again.
- [ ] Sync, and send Shahy the full results.

## Friday: test it live (about 1 hour)

- [ ] Find someone who was **not** recorded. Run the live version and have them do each gesture 10 times.
- [ ] Fill in the table below.
- [ ] Try a dim room, a busy background and standing 2 metres away. Write down what breaks.
- [ ] Film the laptop screen for 30 seconds while it works, as a backup for Monday. Film only yourself.
- [ ] Send Shahy the table, the video and the problems.

| Gesture | Correct out of 10 | Confused with |
| --- | --- | --- |
| Wave | | |
| Thumbs up | | |
| Fist | | |
| Open palm | | |
| Pointing | | |
| Resting (should show nothing) | | |

## If there is time

- [ ] Check with Wireshark whether MediaPipe contacts Google while the program runs. This must be solved before we record any deaf signers.
