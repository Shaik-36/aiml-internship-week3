# The 12 steps, and where each one lives

The session covered twelve steps for building a model. Here is where each one
actually happens in this project, so the theory has somewhere to land.

| | Step | Where it is | Which option |
|---|---|---|---|
| 1 | Define the problem | Decide what churn means and what a wrong answer costs | A |
| 2 | Collect data | `data/telco-churn.csv`, already gathered | A |
| 3 | Clean and preprocess | `ml/data.py`, the `clean` function | A |
| 4 | Explore the data | The notebook, and your own poking about | A |
| 5 | Feature selection | `split_xy` and `feature_names` in `ml/data.py` | B |
| 6 | Split into train and test | `train_test_split` in `ml/train.py` | B |
| 7 | Choose an algorithm | `build_pipeline`, logistic or forest | B |
| 8 | Train the model | `python ml/train.py` | B |
| 9 | Evaluate | `ml/evaluate.py` | B and D |
| 10 | Tune the settings | `python ml/train.py --tune` | C |
| 11 | Deploy | `backend/app/main.py`, the predict route | C |
| 12 | Monitor and maintain | What D is about | D |

Most courses stop after step 9. Steps 10 to 12 are where the job actually is,
and they are the reason this project has an API in it at all.

## Step 3 is more interesting than it sounds

`TotalCharges` arrives as text, not a number. Try this and watch it fail:

```python
df["TotalCharges"].astype(float)
# ValueError: could not convert string to float: ' '
```

Eleven of the 7,043 rows hold a single space. The lazy fixes are to drop
those rows, or to fill them with the average.

Before you do either, ask who those eleven customers are:

```python
df[df["TotalCharges"].str.strip() == ""]["tenure"].unique()
# array([0])
```

Every one of them has a tenure of 0. They signed up and have not been billed
yet. There is no total because nothing has been charged.

So dropping them throws away real customers, and filling them with the
average invents money nobody paid. The right answer is 0, and you only get
there by asking what the missing value *means* rather than how to make the
error go away.

That question is the whole of step 3.

## Step 6 has a trap too

```python
train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
```

`stratify=y` keeps the same share of churners in both halves. Leave it out
and the split is random, so your test set might be 23 percent churners while
your training set is 28 percent. Your score then partly measures which rows
happened to land where.

`random_state=42` makes the split the same every time you run it. Without it
your accuracy changes on every run and you cannot tell whether your change
helped or whether you got a friendlier split.
