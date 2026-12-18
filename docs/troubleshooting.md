# When it does not work

| What you see | What it usually is | What to do |
|---|---|---|
| `externally-managed-environment` | pip refusing to touch the system Python | Make a virtual environment. See running-locally step 2. |
| `python3: command not found` | Windows calls it `python` | Use `python`. If neither works, install from python.org and tick "Add to PATH". |
| `ModuleNotFoundError: No module named 'ml'` | Running from the wrong folder | Run `python ml/train.py` from the top of the repository, not from inside `ml/`. |
| `ModuleNotFoundError: No module named 'app'` | Same, other direction | `cd backend` before starting uvicorn. |
| `No model at ml/model.joblib` | You have not trained yet | `python ml/train.py`. The API starts without a model and tells you so, rather than crashing. |
| Tests skipped rather than passing | No model on disk | Same fix. The skip is deliberate: a missing model means you have not trained, not that the code is broken. |
| `could not convert string to float: ' '` | You loaded the csv without cleaning it | Use `clean(load())` from `ml/data.py`. That error is step 3 of the twelve, and it is in the brief on purpose. |
| Accuracy around 73 percent and it feels wrong | It is not wrong, it is the point | 73.5 percent is what you get for predicting "No" every time. Look at recall instead. |
| Your accuracy differs from the README | A different `random_state`, or no `stratify` | Both are set in `train.py`. If you changed them, your numbers will move and that is expected. |
| `predict` returns 422 | A field is missing or has a value the model never saw | The error body names the field. That is validation doing its job. |
| Model predicts the same thing for everyone | Often `class_weight` removed, on data that is 73 percent one class | Put it back, or move the threshold. |
| First `pip install` takes ages | scikit-learn and pandas are large | Normal. About 100 MB, once. |

## Getting unstuck properly

Three things, and almost anyone can help you in a minute:

1. The exact error, all of it, as text rather than a photo.
2. What you ran, and from which folder.
3. What you expected instead.

Paste the whole traceback, not the last line. The last line says what broke.
The lines above say where.
