"""Builds the Option A notebook. Run: python notebook/build_notebook.py"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

REPO = "https://github.com/Shaik-36/aiml-internship-week3"

cells = [
new_markdown_cell(f"""# Week 3, Option A: build a machine learning model, start to finish

Seven thousand telecom customers. For each one you know what they pay, what
they subscribe to, how long they have been around, and whether they left.

By the end of this notebook you will have cleaned the data, trained a model
that predicts who leaves, and worked out why its accuracy score is lying to
you.

Nothing is installed on your computer. Nothing costs money. No Kaggle
account, no API key, no card.

**Run the cells in order, top to bottom.** If something breaks, the error is
part of the assignment. Keep it rather than clearing it.

Repository: {REPO}"""),

new_markdown_cell("## Step 1 and 2. Define the problem, and get the data\n\n"
"The problem: given what we know about a customer today, will they leave?\n\n"
"Before any code, one question that decides everything later. **Which mistake "
"is worse?** Telling someone they are about to leave when they were perfectly "
"happy, or missing someone who walks out of the door. Write your answer down "
"now, before you see any numbers. You will be asked about it again at the end."),
new_code_cell(f"!git clone --quiet {REPO} churn\n"
"%cd churn\n"
"!ls"),

new_code_cell("!pip install -q scikit-learn pandas\n"
"import pandas as pd, sklearn, sys\n"
"sys.path.insert(0, '.')\n"
"print('pandas      ', pd.__version__)\n"
"print('scikit-learn', sklearn.__version__)\n"
"\n"
"# Note we are not using the pinned versions in requirements.txt. Those pins\n"
"# exist so everyone on a laptop gets identical versions. Forcing them here\n"
"# would make Colab swap out packages it already has and then ask you to\n"
"# restart. Same code, different machine, different rules."),

new_markdown_cell("## Step 3. Look at it before you touch it\n\n"
"The single most common mistake in machine learning is training a model on "
"data you have not looked at."),
new_code_cell("df = pd.read_csv('data/telco-churn.csv')\n"
"print('rows and columns:', df.shape)\n"
"df.head()"),

new_code_cell("# How many actually churned?\n"
"counts = df['Churn'].value_counts()\n"
"print(counts)\n"
"print()\n"
"rate = (df['Churn'] == 'Yes').mean()\n"
"print(f'churn rate: {rate:.1%}')\n"
"print(f'so predicting \"No\" for everyone would be right {1 - rate:.1%} of the time')\n"
"print()\n"
"print('Remember that second number. It is the one your model has to beat,')\n"
"print('and it is much higher than people expect.')"),

new_markdown_cell("## Something is wrong with this data\n\n"
"`TotalCharges` is money. Money is a number. Run the cell below and watch it "
"fail."),
new_code_cell("print('TotalCharges is stored as:', df['TotalCharges'].dtype)\n"
"try:\n"
"    df['TotalCharges'].astype(float)\n"
"except ValueError as e:\n"
"    print('converting it to a number fails:')\n"
"    print('   ', e)"),

new_markdown_cell("**Do not fix that yet.** First find out what is actually in "
"there. A fix you apply before you understand the problem is a guess."),
new_code_cell("blank = df['TotalCharges'].astype(str).str.strip() == ''\n"
"print('rows with a blank TotalCharges:', blank.sum(), 'out of', len(df))\n"
"print()\n"
"print('what is their tenure, in months?')\n"
"print('   ', sorted(df.loc[blank, 'tenure'].unique()))\n"
"print()\n"
"df.loc[blank, ['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].head()"),

new_markdown_cell("""Every one of them has a tenure of **0**. They signed up and
have not been billed yet. The value is not corrupt, it is genuinely absent,
and it is absent for a reason that makes sense.

That changes the fix:

* **Drop the rows?** You would throw away eleven real customers.
* **Fill with the average?** You would invent money that nobody paid.
* **Fill with 0?** That is what actually happened.

Asking what a missing value *means*, rather than how to make the error go
away, is the whole of data cleaning."""),
new_code_cell("from ml.data import clean, load, split_xy\n"
"\n"
"df = clean(load())\n"
"print('TotalCharges is now:', df['TotalCharges'].dtype)\n"
"print('rows still here:', len(df))\n"
"print()\n"
"print('open ml/data.py in the file browser on the left and read the clean()')\n"
"print('function. It is eight lines and the comment explains the decision.')"),

new_markdown_cell("## Steps 6, 7 and 8. Split, choose, train"),
new_code_cell("from sklearn.model_selection import train_test_split\n"
"\n"
"x, y = split_xy(df)\n"
"print('features:', x.shape[1], ' rows:', x.shape[0])\n"
"\n"
"x_train, x_test, y_train, y_test = train_test_split(\n"
"    x, y, test_size=0.2, random_state=42, stratify=y)\n"
"\n"
"print(f'training on {len(y_train)} customers, testing on {len(y_test)}')\n"
"print(f'churn rate in training: {y_train.mean():.1%}')\n"
"print(f'churn rate in testing:  {y_test.mean():.1%}')\n"
"print()\n"
"print('Those two rates match because of stratify=y. Without it the split is')\n"
"print('random and the two halves can drift apart, and then your score is')\n"
"print('partly measuring which rows happened to land where.')"),

new_code_cell("from ml.train import build_pipeline\n"
"\n"
"model = build_pipeline('logistic')\n"
"model.fit(x_train, y_train)\n"
"print('trained')"),

new_markdown_cell("## Step 9. Evaluate, and the trap\n\n"
"Here is the number everybody asks for first."),
new_code_cell("from sklearn.metrics import accuracy_score\n"
"\n"
"predicted = model.predict(x_test)\n"
"accuracy = accuracy_score(y_test, predicted)\n"
"naive = (y_test == 0).mean()\n"
"\n"
"print(f'model accuracy:            {accuracy:.1%}')\n"
"print(f'predicting No for everyone: {naive:.1%}')\n"
"print()\n"
"print(f'difference: {accuracy - naive:+.1%}')"),

new_markdown_cell("""Sit with that for a moment.

A model that has learned nothing at all, that says "No" to every single
customer, scores within a point or so of yours. On accuracy alone, you have
built something close to worthless.

You have not. The next cell shows why."""),
new_code_cell("from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score\n"
"\n"
"probability = model.predict_proba(x_test)[:, 1]\n"
"tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()\n"
"\n"
"print(f'precision  {precision_score(y_test, predicted):.1%}   of those we flagged, this many really left')\n"
"print(f'recall     {recall_score(y_test, predicted):.1%}   of those who really left, we caught this many')\n"
"print(f'roc auc    {roc_auc_score(y_test, probability):.3f}')\n"
"print()\n"
"print(f'caught {tp} churners')\n"
"print(f'missed {fn}')\n"
"print(f'false alarms {fp}')\n"
"print(f'correctly left alone {tn}')\n"
"print()\n"
"print('The useless \"always No\" model would catch 0 and miss all', tp + fn, 'of them.')\n"
"print('That is the difference accuracy could not see.')"),

new_markdown_cell("""## Your task

Two things, and the second matters more.

**One. Try to improve it.** Change something and measure the result. Use an
AI assistant if you like. Some ideas, though your own is better:

* Try the random forest instead: `build_pipeline('forest')`
* Remove `class_weight="balanced"` from `ml/train.py` and see what recall does
* Drop a column you think is useless and see whether anything changes

**Two. Report it honestly.** For whatever you tried, give the before and the
after for accuracy, precision and recall, and say whether you think the
change is real or noise. The test set is 1,409 customers, so one percent is
about fourteen people.

A change that did not help, reported clearly, is worth more than a number
that went up for reasons you cannot explain."""),
new_code_cell("# Your experiment goes here. Copy the evaluation code from above so you\n"
"# are comparing the same numbers.\n"
"\n"
"from ml.train import build_pipeline\n"
"\n"
"experiment = build_pipeline('forest')   # change this\n"
"experiment.fit(x_train, y_train)\n"
"\n"
"p = experiment.predict(x_test)\n"
"print(f'accuracy   {accuracy_score(y_test, p):.1%}   (was {accuracy:.1%})')\n"
"print(f'precision  {precision_score(y_test, p):.1%}')\n"
"print(f'recall     {recall_score(y_test, p):.1%}')\n"
"tn2, fp2, fn2, tp2 = confusion_matrix(y_test, p).ravel()\n"
"print(f'caught {tp2}, missed {fn2}   (was caught {tp}, missed {fn})')"),

new_markdown_cell("""## Back to the question from the start

You wrote down which mistake was worse before you saw any numbers. Look at
it again now.

If missing a leaving customer is the expensive one, which of your two models
do you want? Be careful: it may not be the one with the better accuracy, and
on this dataset it probably is not.

That question is the entire job. The model produces numbers. Deciding what to
do about them needs someone who knows what being wrong costs."""),

new_markdown_cell(f"""## What to hand in

**1. This notebook**, saved with its output showing. File, then Download,
then Download .ipynb.

**2. A pull request.** Create a file called `experiments/your-first-name.md`
in the repository with your before and after numbers and a short paragraph on
what you tried. Open a pull request with it. The template will ask you for the
numbers, which is the point.

If you have never opened a pull request, that is fine and it is half the
reason this task exists. The repository has a guide, and asking in the group
is expected rather than a failure.

**3. A short write up** covering:

1. What you changed, and the before and after numbers.
2. Whether you think that difference is real. Say why.
3. Which mistake you decided was worse, and whether the numbers changed your
   mind.
4. One thing in this notebook you could not yet explain to someone else.

Point 4 is worth as much as the rest.

Repository: {REPO}"""),
]

nb = new_notebook(cells=cells)
nb.metadata.kernelspec = {"name": "python3", "display_name": "Python 3"}
nb.metadata.colab = {"provenance": [], "toc_visible": True}
nbf.validator.normalize(nb)
nbf.write(nb, "notebook/Week3_OptionA_Churn_Model.ipynb")
print("wrote notebook with", len(cells), "cells")
