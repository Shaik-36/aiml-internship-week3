# Working on this repository

## The loop

1. `git switch -c a-short-name`
2. Change one thing.
3. `python ml/train.py` then `cd backend && python -m pytest`
4. `git status`, then add the files you meant.
5. Commit with a message that says what and why.
6. Push, open a pull request, fill in the template honestly.

## What to commit, and what not to

`ml/model.joblib` is **not** committed. It is a build output. Anyone can
regenerate it with one command, and a binary blob in git makes every diff
unreadable.

`ml/metrics.json` **is** committed. That is the point: when your change moves
the score, the reviewer sees the before and after right there in the pull
request, instead of taking your word for it.

So the habit is: change something, retrain, commit the new metrics, and say
in the pull request what moved and why you think it moved.

## House style

* Four spaces, no tabs.
* A comment says why, not what.
* Anything with real logic goes in `ml/` where a test can reach it without
  starting a web server.
* A new route gets a test in the same pull request.
* Never report a number you have not run yourself.

## Before you ask for a review

* the tests pass
* `git diff origin/main` contains only what you intended
* no `.env`, no `model.joblib`, no key
* your pull request says how you checked your work, not just what you changed
