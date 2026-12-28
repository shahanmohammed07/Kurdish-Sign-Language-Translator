# Kurdish Sign Language Translator

A web app that recognises 25 everyday Kurdish Sign Language (KuSL) signs through a normal camera, shows them as Sorani text and speaks them aloud. All video stays on the device.

**Status:** planning. Version 1 is due on 24 April 2027.

## Team

- **Shahy:** AI model, deaf community partnership, recording sessions
- **Lawand:** security and privacy, recording tool, web app
- **Deaf advisers:** choose the signs and approve every label

## How it works

1. The camera gives live video, which is never saved.
2. MediaPipe finds hand and body points.
3. A small model reads the movement and picks one of 25 signs.
4. The app shows Sorani text and plays a recorded voice.

## Folders

| Folder | What goes in it | Lead |
| --- | --- | --- |
| `model/` | Python code to train and test the sign model | Shahy |
| `recorder/` | Tool for recording and encrypting sign clips | Lawand |
| `app/` | Web app | Lawand |
| `docs/` | Consent form, privacy risks, reports | Both |

## Practice gestures: how to run it

Open this folder in VS Code, choose **Terminal > New Terminal**, then run one line at a time:

```powershell
.\.venv\Scripts\python sync.py
.\.venv\Scripts\python model\record_gestures.py
.\.venv\Scripts\python sync.py
.\.venv\Scripts\python model\train_gestures.py
.\.venv\Scripts\python model\live_gestures.py
.\.venv\Scripts\python sync.py
```

`sync.py` gets the other person's work and sends yours.

## Rules

1. **Never upload videos, photos or hand-point data of signers.** They live only on the encrypted drive. The only exception is `data/test_gestures/`, which holds practice gestures by Shahy and Lawand.
2. Never upload passwords, keys or signed consent forms.
3. Work on your own branch, then ask the other person to review before merging into `main`.

`.gitignore` blocks common video, image and data files, but it is only a safety net. Check what you are uploading every time.

## Deadlines

| Date | Goal |
| --- | --- |
| 16 January | Advisers found, signs agreed |
| 30 January | 5-sign prototype and recording tool work |
| 27 February | Signers recorded |
| 20 March | Model trained and tested on new signers |
| 10 April | App works offline |
| 24 April | Tested with deaf users, demo ready |
