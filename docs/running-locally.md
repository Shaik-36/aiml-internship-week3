# Running it on your own machine

Python 3.11 or newer. Nothing else, and no accounts.

```
python3 --version
```

## 1. Get the code

```
git clone https://github.com/Shaik-36/aiml-internship-week3
cd aiml-internship-week3
```

## 2. Make a virtual environment

Not optional on most machines. Recent macOS and Ubuntu refuse to let pip
install into the system Python, with a message about an
`externally-managed-environment`. A virtual environment is what that error
is asking for.

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Your prompt should now start with `(.venv)`. If PowerShell refuses with
something about execution policies, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first. That
applies to that one window only.

## 3. Install

```
pip install -r requirements.txt
```

About 100 MB, mostly scikit-learn and pandas. A minute or two the first time.

## 4. Train the model

```
python ml/train.py
```

Roughly five seconds. It writes `ml/model.joblib` and `ml/metrics.json`.

`model.joblib` is deliberately in `.gitignore`. It is a build output, not
source: anyone can rebuild it from the script, and a binary file in git makes
every pull request unreadable. `metrics.json` **is** committed, so when your
change moves the score, the reviewer sees it in the diff.

## 5. Measure it

```
python ml/evaluate.py
python ml/evaluate.py --threshold 0.3
```

## 6. Serve it

```
cd backend
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for an interactive page where you can send a
customer and get a prediction without writing any code.

Use `localhost`, not `127.0.0.1`. Browsers treat them as different origins
and mixing them wastes an hour on a problem that is not real.

## 7. Run the tests

In another terminal, with the environment activated:

```
cd backend
python -m pytest
```

Seventeen tests. They all pass before you change anything. If they do not,
something is wrong with the setup rather than with your work.

Some of them check the model and not just the code. One asserts that a
customer on a two year contract is predicted less likely to churn than one
paying month to month. If that ever fails, the model has been wired up
wrongly even though every line of code runs.
