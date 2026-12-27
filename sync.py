"""Get the other person's work and send yours.

Run from the project folder:
    .\\.venv\\Scripts\\python sync.py

It only sends practice gestures and the trained practice model.
Other changed files are left alone.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEND = ["data/test_gestures", "model/gestures.pt"]


def git(*args, check=True):
    done = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
    if check and done.returncode:
        sys.exit(f"Git stopped at: git {' '.join(args)}\n{done.stderr.strip() or done.stdout.strip()}")
    return done.stdout.strip()


def clip_count():
    folder = ROOT / "data" / "test_gestures"
    people = sorted(p for p in folder.glob("*") if p.is_dir()) if folder.exists() else []
    return {p.name: len(list(p.rglob("*.npz"))) for p in people}


def main():
    # Git needs a name for each change. The address below is not a real mailbox.
    if not git("config", "user.email", check=False):
        name = input("Your GitHub username: ").strip()
        if not name:
            sys.exit("Please type your GitHub username.")
        git("config", "user.name", name)
        git("config", "user.email", f"{name}@users.noreply.github.com")

    before = clip_count()
    for path in SEND:
        if (ROOT / path).exists() or git("ls-files", "--", path):
            git("add", "-A", "--", path)
    # Only these paths go into the change, even if other files were already added
    waiting = git("diff", "--cached", "--name-only", "--", *SEND)
    if waiting:
        present = [p for p in SEND if git("diff", "--cached", "--name-only", "--", p)]
        git("commit", "-m", "Update practice gestures", "--", *present)

    # If both of you trained a model, the one being sent now is kept
    pull = subprocess.run(["git", "pull", "--rebase", "--autostash", "-X", "theirs"],
                          cwd=ROOT, text=True, capture_output=True)
    if pull.returncode:
        git("rebase", "--abort", check=False)
        sys.exit("Could not get the latest work. Nothing was lost.\n" + pull.stderr.strip())
    git("push")

    print("Synced." + (f" Sent {len(waiting.splitlines())} files." if waiting else " You had nothing new to send."))
    for person, count in clip_count().items():
        new = count - before.get(person, 0)
        print(f"  {person}: {count} clips" + (f" ({new} new for you)" if new > 0 else ""))


if __name__ == "__main__":
    main()
