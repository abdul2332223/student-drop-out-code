# %% [markdown]
# # CMP6202 Coursework: Predicting Student Dropout
#
# In this notebook I try to predict if a student will **drop out**, **still be enrolled** or **graduate**.
# This is a classification problem with 3 classes.
#
# **Dataset:** Predict Students' Dropout and Academic Success (UCI Machine Learning Repository, id 697).
# Made by Realinho et al. (2022). Licence: CC BY 4.0.
#
# **How to run:** put `data.csv` inside a folder called `data` next to this notebook, then run all cells.
# I set a random seed (42) so the results come out the same every time.
#
# **AI use:** I used Claude (Anthropic) to help me write and debug some of this code.
# I ran every cell myself and checked the outputs.
#
# **Steps in this notebook**
# 1. Load the data
# 2. Check the data for problems
# 3. Split into training and test sets
# 4. Explore the data (EDA)
# 5. Create new features and prepare the data
# 6. Train and tune the models
# 7. Test the best model
# 8. Early warning test (can we predict earlier?)
# 9. Which features matter most

# %%
# ---------- Step 1: import libraries ----------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, roc_auc_score
from sklearn.inspection import permutation_importance

# random seed so results are the same every time
SEED = 42

# folders to save my charts and tables
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

# show all columns when printing tables
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# the order and colours I use for the 3 classes in every chart
CLASSES = ["Dropout", "Enrolled", "Graduate"]
COLOURS = ["#c0392b", "#e1a32b", "#2c7fb8"]

# %%
# ---------- Load the data ----------
# the file uses ; instead of , to separate columns
df = pd.read_csv("data/data.csv", sep=";")

# one column name has a hidden tab at the end, so I remove extra spaces from all names
df.columns = df.columns.str.strip()

# the original file spells Nationality wrong, so I fix it
df = df.rename(columns={"Nacionality": "Nationality"})

print("Rows and columns:", df.shape)
df.head()

# %% [markdown]
# ## Step 2: Check the data for problems

# %%
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print()
print("How many students in each class:")
print(df["Target"].value_counts())
print()
print("As a percentage:")
print((df["Target"].value_counts(normalize=True) * 100).round(1))

# %%
# Some columns are numbers but they are really categories (codes).
# For example Course = 9254 is just a code for a course, not an amount.
# I will one hot encode these later so the model does not think 9254 is "bigger" than 33.
category_columns = ["Marital status", "Application mode", "Course", "Previous qualification",
                    "Nationality", "Mother's qualification", "Father's qualification",
                    "Mother's occupation", "Father's occupation"]

print("Number of different codes in each category column:")
print(df[category_columns].nunique())

# %%
# Problem: some students have a grade of 0 for a semester.
# On this grading scale (0 to 20) a 0 here usually means the student had no exams marked,
# so it is "no grade" and not a real score of zero.
for sem in ["1st", "2nd"]:
    grade_col = "Curricular units " + sem + " sem (grade)"
    approved_col = "Curricular units " + sem + " sem (approved)"

    zero_rows = df[df[grade_col] == 0]
    print(sem, "semester: students with grade 0 =", len(zero_rows),
          "(" + str(round(len(zero_rows) / len(df) * 100, 1)) + "%)")
    print("   how many of them passed 0 units:", (zero_rows[approved_col] == 0).sum())
    print("   their outcomes:", zero_rows["Target"].value_counts().to_dict())

# %%
# Quick sense checks on a few columns
print("Age range:", df["Age at enrollment"].min(), "to", df["Age at enrollment"].max())
print("Admission grade range:", df["Admission grade"].min(), "to", df["Admission grade"].max())
wrong = df["Curricular units 1st sem (approved)"] > df["Curricular units 1st sem (enrolled)"]
print("Students who passed more units than they took:", wrong.sum())

# %% [markdown]
# ## Step 3: Split into training and test sets
# I split the data **before** exploring it, so the test set stays unseen.
# I use a stratified split so each set has the same mix of the 3 classes.
# 80% training, 20% testing.

# %%
X = df.drop(columns="Target")
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

print("Training rows:", len(X_train))
print("Test rows:", len(X_test))
print()
print("Class % in training set:")
print((y_train.value_counts(normalize=True) * 100).round(1))
print("Class % in test set:")
print((y_test.value_counts(normalize=True) * 100).round(1))

# I only use the training data for exploring
train = X_train.copy()
train["Target"] = y_train

# %% [markdown]
# ## Step 4: Explore the data (EDA)
# Questions I want to answer:
# 1. How unbalanced are the classes?
# 2. Do grades and passed units show a clear difference between the 3 outcomes?
# 3. Are money problems (debt, unpaid fees, no scholarship) linked to dropping out?
# 4. Do age and admission grade differ between the outcomes?
# 5. Which columns are strongly linked to each other?

# %%
# Question 1: class balance
counts = train["Target"].value_counts()[CLASSES]

plt.figure(figsize=(6, 4))
plt.bar(CLASSES, counts, color=COLOURS)
for i in range(3):
    percent = round(counts.iloc[i] / len(train) * 100)
    plt.text(i, counts.iloc[i] + 20, str(counts.iloc[i]) + " (" + str(percent) + "%)", ha="center")
plt.title("Number of students in each class (training set)")
plt.xlabel("Outcome")
plt.ylabel("Number of students")
plt.tight_layout()
plt.savefig("figures/01_target_distribution.png", dpi=150)
plt.show()

print("Graduate is", round(counts["Graduate"] / counts["Enrolled"], 2), "times bigger than Enrolled")

# %%
# Question 2: passed units and grades for each outcome
cols_to_plot = ["Curricular units 1st sem (approved)",
                "Curricular units 2nd sem (approved)",
                "Curricular units 2nd sem (grade)"]
titles = ["Units passed in semester 1", "Units passed in semester 2", "Average grade in semester 2"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for i in range(3):
    sns.boxplot(data=train, x="Target", y=cols_to_plot[i], order=CLASSES,
                hue="Target", palette=dict(zip(CLASSES, COLOURS)), legend=False, ax=axes[i])
    axes[i].set_title(titles[i])
    axes[i].set_xlabel("Outcome")
    axes[i].set_ylabel(titles[i])
plt.tight_layout()
plt.savefig("figures/02_academic_progress_boxplots.png", dpi=150)
plt.show()

print("Median values for each outcome:")
print(train.groupby("Target")[cols_to_plot].median())

# %%
# Question 3: money factors. For each group I show the % of each outcome.
money_cols = ["Debtor", "Tuition fees up to date", "Scholarship holder"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for i in range(3):
    col = money_cols[i]
    table = pd.crosstab(train[col], train["Target"], normalize="index") * 100
    table = table[CLASSES]
    table.index = ["No", "Yes"]
    table.plot(kind="bar", stacked=True, color=COLOURS, ax=axes[i], legend=False, rot=0)
    axes[i].set_title(col)
    axes[i].set_xlabel("")
    axes[i].set_ylabel("% of students")
axes[2].legend(title="Outcome", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("figures/03_financial_factors.png", dpi=150)
plt.show()

# %%
# Chi square test: is each yes/no column linked to the outcome?
# I also work out Cramer's V, which shows how strong the link is (0 = none, 1 = perfect).
yes_no_cols = ["Debtor", "Tuition fees up to date", "Scholarship holder", "Gender", "Displaced",
               "Daytime/evening attendance", "International", "Educational special needs"]

results = []
for col in yes_no_cols:
    table = pd.crosstab(train[col], train["Target"])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * 2))     # 2 = smaller table size minus 1
    dropout_rate = pd.crosstab(train[col], train["Target"], normalize="index")["Dropout"] * 100
    results.append([col, round(chi2, 1), p, round(cramers_v, 3),
                    round(dropout_rate[0], 1), round(dropout_rate[1], 1)])

chi_table = pd.DataFrame(results, columns=["feature", "chi2", "p_value", "cramers_v",
                                           "dropout % when 0", "dropout % when 1"])
chi_table = chi_table.sort_values("cramers_v", ascending=False)
chi_table.to_csv("results/eda_chi_square.csv", index=False)
chi_table

# %%
# Question 4: age and admission grade
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for i in range(3):
    ages = train[train["Target"] == CLASSES[i]]["Age at enrollment"]
    sns.kdeplot(ages, ax=axes[0], label=CLASSES[i], color=COLOURS[i], fill=True, alpha=0.25, clip=(17, 70))
axes[0].set_title("Age at enrolment by outcome")
axes[0].set_xlabel("Age (years)")
axes[0].legend(title="Outcome")

sns.boxplot(data=train, x="Target", y="Admission grade", order=CLASSES,
            hue="Target", palette=dict(zip(CLASSES, COLOURS)), legend=False, ax=axes[1])
axes[1].set_title("Admission grade by outcome (out of 200)")
axes[1].set_xlabel("Outcome")

plt.tight_layout()
plt.savefig("figures/04_enrolment_characteristics.png", dpi=150)
plt.show()

# %%
# Kruskal Wallis test: do the 3 outcome groups have different values?
# I use this instead of ANOVA because most columns are not normally distributed.
number_cols = ["Age at enrollment", "Admission grade", "Previous qualification (grade)", "Application order",
               "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
               "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
               "Unemployment rate", "Inflation rate", "GDP"]

results = []
for col in number_cols:
    dropout_values = train[train["Target"] == "Dropout"][col]
    enrolled_values = train[train["Target"] == "Enrolled"][col]
    graduate_values = train[train["Target"] == "Graduate"][col]
    h, p = stats.kruskal(dropout_values, enrolled_values, graduate_values)
    results.append([col, round(h, 1), p, dropout_values.median(), enrolled_values.median(), graduate_values.median()])

kw_table = pd.DataFrame(results, columns=["feature", "H", "p_value",
                                          "median Dropout", "median Enrolled", "median Graduate"])
kw_table = kw_table.sort_values("H", ascending=False)
kw_table.to_csv("results/eda_kruskal.csv", index=False)
kw_table

# %%
# Question 5: correlation heatmap of the number columns (not the category codes)
plain_number_cols = []
for col in X_train.columns:
    if col not in category_columns:
        plain_number_cols.append(col)

corr = train[plain_number_cols].corr(method="spearman")

plt.figure(figsize=(13, 11))
hide_top_half = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=hide_top_half, cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True,
            cbar_kws={"shrink": 0.6, "label": "Spearman correlation"})
plt.title("Correlation between number columns (training set)")
plt.tight_layout()
plt.savefig("figures/05_correlation_heatmap.png", dpi=150)
plt.show()

# list the most correlated pairs
pairs = []
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        pairs.append([corr.columns[i], corr.columns[j], round(corr.iloc[i, j], 3)])
pairs = pd.DataFrame(pairs, columns=["column 1", "column 2", "correlation"])
pairs["size"] = pairs["correlation"].abs()
print(pairs.sort_values("size", ascending=False).head(8).to_string(index=False))

# %%
# Outcome mix for each course
course_table = pd.crosstab(train["Course"], train["Target"], normalize="index") * 100
course_table = course_table[CLASSES].sort_values("Dropout")
course_sizes = train["Course"].value_counts()

ax = course_table.plot(kind="barh", stacked=True, color=COLOURS, figsize=(9, 5))
labels = []
for c in course_table.index:
    labels.append(str(c) + " (n=" + str(course_sizes[c]) + ")")
ax.set_yticklabels(labels)
ax.set_xlabel("% of students")
ax.set_ylabel("Course code")
ax.set_title("Outcome mix for each course (training set)")
ax.legend(title="Outcome", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("figures/06_outcome_by_course.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 5: Create new features and prepare the data
# What I learned from the EDA and what I do about it:
# * A grade of 0 means "no grade", so I change it to missing and add a yes/no column "no grade".
#   The missing grade is filled with the median later, inside the pipeline (so it only learns from training data).
# * Students take different numbers of units, so I add a **pass rate** (passed / enrolled) for each semester.
# * I add the **change** from semester 1 to semester 2 (units passed and grade).
# * Category codes are one hot encoded. Codes with fewer than 20 students are grouped together as "other".
# * Number columns are scaled (needed for Logistic Regression).
#
# The new features only use values from the same row, so it is safe to make them before the pipeline.

# %%
def add_features(data):
    data = data.copy()
    for sem in ["1st", "2nd"]:
        grade_col = "Curricular units " + sem + " sem (grade)"
        enrolled_col = "Curricular units " + sem + " sem (enrolled)"
        approved_col = "Curricular units " + sem + " sem (approved)"

        # only do this if the columns are in the data (the early warning test removes some)
        if grade_col in data.columns:
            data[sem + "_sem_no_grade"] = (data[grade_col] == 0).astype(int)
            data[grade_col] = data[grade_col].replace(0, np.nan)

            # pass rate, set to 0 if the student took no units (to avoid dividing by 0)
            pass_rate = data[approved_col] / data[enrolled_col]
            data[sem + "_sem_pass_rate"] = pass_rate.fillna(0)

    if "Curricular units 2nd sem (grade)" in data.columns:
        data["change_in_units_passed"] = data["Curricular units 2nd sem (approved)"] - data["Curricular units 1st sem (approved)"]
        data["change_in_grade"] = data["Curricular units 2nd sem (grade)"] - data["Curricular units 1st sem (grade)"]
    return data

X_train_new = add_features(X_train)
X_test_new = add_features(X_test)
print("Columns before:", X_train.shape[1], " after:", X_train_new.shape[1])
print("Missing grades now (training set):", X_train_new.isnull().sum().sum())

# %%
# This function builds the full pipeline: fill missing -> scale -> one hot encode -> model
# Putting everything in one pipeline means cross validation never "sees" the validation fold
# when filling in missing values or scaling (this stops data leakage).
def build_pipeline(model, columns):
    cat_cols = []
    num_cols = []
    for col in columns:
        if col in category_columns:
            cat_cols.append(col)
        else:
            num_cols.append(col)

    number_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    category_steps = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)

    prepare = ColumnTransformer([
        ("numbers", number_steps, num_cols),
        ("categories", category_steps, cat_cols)
    ])

    return Pipeline([("prepare", prepare), ("model", model)])

all_columns = list(X_train_new.columns)
test_pipe = build_pipeline(DummyClassifier(), all_columns)
test_pipe.fit(X_train_new, y_train)
print("Number of columns the model sees after one hot encoding:",
      test_pipe.named_steps["prepare"].transform(X_train_new).shape[1])

# %% [markdown]
# ## Step 6: Train and tune the models
# **Main metric: macro F1.** It gives each class the same weight, so a model cannot get a good score
# by ignoring the small Enrolled class. Accuracy alone could hide that.
# I also report balanced accuracy, normal accuracy and ROC AUC.
#
# Models I try:
# * **Dummy** (always guesses Graduate): the score to beat
# * **Logistic Regression**: simple and easy to explain
# * **Random Forest**: many decision trees that vote
# * **Histogram Gradient Boosting**: trees built one after another, each fixing the last one's mistakes
#
# For tuning I use RandomizedSearchCV with 30 random settings and 5 fold stratified cross validation,
# on the training set only. I also test class_weight = "balanced", which gives the small classes more weight.

# %%
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# Dummy model score
dummy = build_pipeline(DummyClassifier(strategy="most_frequent"), all_columns)
dummy_scores = cross_val_score(dummy, X_train_new, y_train, cv=folds, scoring="f1_macro")
print("Dummy model CV macro F1:", round(dummy_scores.mean(), 3))

# %%
# The models and the settings I want to try for each one
models = {
    "Logistic Regression": LogisticRegression(max_iter=3000, random_state=SEED),
    "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
}

settings = {
    "Logistic Regression": {
        "model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
        "model__class_weight": [None, "balanced"],
    },
    "Random Forest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [None, 8, 12, 16, 24],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", 0.3, 0.5],
        "model__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "Hist Gradient Boosting": {
        "model__learning_rate": [0.02, 0.05, 0.1, 0.2],
        "model__max_iter": [150, 300, 500],
        "model__max_leaf_nodes": [7, 15, 31],
        "model__min_samples_leaf": [10, 20, 40],
        "model__l2_regularization": [0.0, 0.1, 1.0],
        "model__class_weight": [None, "balanced"],
    },
}

# %%
# First, each model with its default settings (so I can see if tuning helps)
cv_results = [["Dummy", "default", dummy_scores.mean(), dummy_scores.std()]]

for name in models:
    pipe = build_pipeline(models[name], all_columns)
    scores = cross_val_score(pipe, X_train_new, y_train, cv=folds, scoring="f1_macro", n_jobs=-1)
    cv_results.append([name, "default", scores.mean(), scores.std()])
    print(name, "default CV macro F1:", round(scores.mean(), 3))

# %%
# Now tune each model
searches = {}
for name in models:
    pipe = build_pipeline(models[name], all_columns)
    search = RandomizedSearchCV(pipe, settings[name], n_iter=30, scoring="f1_macro",
                                cv=folds, random_state=SEED, n_jobs=-1)
    search.fit(X_train_new, y_train)
    searches[name] = search

    sd = search.cv_results_["std_test_score"][search.best_index_]
    cv_results.append([name, "tuned", search.best_score_, sd])
    print(name, "tuned CV macro F1:", round(search.best_score_, 3))
    print("   best settings:", search.best_params_)

cv_table = pd.DataFrame(cv_results, columns=["model", "version", "cv_macro_f1", "sd"])
cv_table.to_csv("results/cv_results.csv", index=False)
cv_table.round(3)

# %%
# Did class_weight="balanced" help? I compare the best score with and without it.
results = []
for name in searches:
    all_tries = pd.DataFrame(searches[name].cv_results_)
    # a try "used weights" if class_weight was "balanced" or "balanced_subsample"
    weight_used = all_tries["param_model__class_weight"].isin(["balanced", "balanced_subsample"])
    best_with = all_tries[weight_used]["mean_test_score"].max()
    best_without = all_tries[~weight_used]["mean_test_score"].max()
    results.append([name, round(best_without, 3), round(best_with, 3)])

weight_table = pd.DataFrame(results, columns=["model", "best without weights", "best with balanced weights"])
weight_table.to_csv("results/class_weight_effect.csv", index=False)
weight_table

# %%
# Chart comparing the models
labels = []
for i in range(len(cv_table)):
    labels.append(cv_table["model"][i] + " (" + cv_table["version"][i] + ")")

bar_colours = []
for v, m in zip(cv_table["version"], cv_table["model"]):
    if m == "Dummy":
        bar_colours.append("#999999")
    elif v == "default":
        bar_colours.append("#9ecae1")
    else:
        bar_colours.append("#2c7fb8")

plt.figure(figsize=(9, 4.2))
plt.barh(labels, cv_table["cv_macro_f1"], xerr=cv_table["sd"], color=bar_colours, capsize=3)
for i in range(len(cv_table)):
    plt.text(cv_table["cv_macro_f1"][i] + 0.015, i, str(round(cv_table["cv_macro_f1"][i], 3)), va="center")
plt.xlim(0, 1)
plt.gca().invert_yaxis()
plt.xlabel("Average macro F1 over 5 folds (error bar = 1 standard deviation)")
plt.title("Model comparison with cross validation (training data)")
plt.tight_layout()
plt.savefig("figures/07_cv_model_comparison.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 7: Test the models on the test set
# The test set has not been used for anything up to now. Each tuned model is tested once.
# I pick the final model using the cross validation score, not the test score, so the test stays fair.

# %%
def get_scores(model, X_data, y_data):
    predictions = model.predict(X_data)
    probabilities = model.predict_proba(X_data)
    f1_each = f1_score(y_data, predictions, average=None, labels=CLASSES)
    return {
        "accuracy": accuracy_score(y_data, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_data, predictions),
        "macro_f1": f1_score(y_data, predictions, average="macro"),
        "f1_Dropout": f1_each[0],
        "f1_Enrolled": f1_each[1],
        "f1_Graduate": f1_each[2],
        "roc_auc": roc_auc_score(y_data, probabilities, multi_class="ovr"),
    }

dummy.fit(X_train_new, y_train)
test_results = {"Dummy": get_scores(dummy, X_test_new, y_test)}
for name in searches:
    test_results[name] = get_scores(searches[name].best_estimator_, X_test_new, y_test)

test_table = pd.DataFrame(test_results).T
test_table.to_csv("results/test_results.csv")
test_table.round(3)

# %%
# pick the model with the best cross validation score
best_name = None
best_cv = 0
for name in searches:
    if searches[name].best_score_ > best_cv:
        best_cv = searches[name].best_score_
        best_name = name
best_model = searches[best_name].best_estimator_
print("Final model (chosen by CV score):", best_name)

predictions = best_model.predict(X_test_new)
print(classification_report(y_test, predictions, digits=3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=CLASSES, cmap="Blues",
                                        ax=axes[0], colorbar=False)
axes[0].set_title(best_name + ": number of students")
axes[0].grid(False)
ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=CLASSES, normalize="true",
                                        values_format=".2f", cmap="Blues", ax=axes[1], colorbar=False)
axes[1].set_title("Share of each true class (recall)")
axes[1].grid(False)
plt.tight_layout()
plt.savefig("figures/08_confusion_matrix.png", dpi=150)
plt.show()

# %%
# Overfitting check: compare scores on training data, cross validation and test data
rows = []
for name in searches:
    model = searches[name].best_estimator_
    train_f1 = f1_score(y_train, model.predict(X_train_new), average="macro")
    rows.append([name, round(train_f1, 3), round(searches[name].best_score_, 3),
                 round(test_results[name]["macro_f1"], 3)])
gap_table = pd.DataFrame(rows, columns=["model", "train macro F1", "CV macro F1", "test macro F1"])
gap_table.to_csv("results/generalisation_gap.csv", index=False)
gap_table

# %% [markdown]
# ## Step 8: Early warning test
# The full model uses results from both semesters, so it can only be used at the end of year 1.
# A university would want to help students **earlier**. So I train the best model type 3 times:
# * A: only data known when the student joins
# * B: A plus semester 1 results
# * C: A plus both semesters (the full model)

# %%
sem1_cols = []
sem2_cols = []
join_cols = []
for col in X.columns:
    if "1st sem" in col:
        sem1_cols.append(col)
    elif "2nd sem" in col:
        sem2_cols.append(col)
    else:
        join_cols.append(col)

stages = {
    "A: at enrolment": join_cols,
    "B: after semester 1": join_cols + sem1_cols,
    "C: after semester 2": join_cols + sem1_cols + sem2_cols,
}

stage_results = {}
stage_models = {}
for stage in stages:
    X_train_stage = add_features(X_train[stages[stage]])
    X_test_stage = add_features(X_test[stages[stage]])

    pipe = build_pipeline(models[best_name], list(X_train_stage.columns))
    search = RandomizedSearchCV(pipe, settings[best_name], n_iter=20, scoring="f1_macro",
                                cv=folds, random_state=SEED, n_jobs=-1)
    search.fit(X_train_stage, y_train)

    stage_models[stage] = (search.best_estimator_, X_test_stage)
    scores = get_scores(search.best_estimator_, X_test_stage, y_test)
    scores["cv_macro_f1"] = search.best_score_
    scores["columns used"] = len(stages[stage])
    stage_results[stage] = scores

stage_table = pd.DataFrame(stage_results).T
stage_table.to_csv("results/early_warning_stages.csv")
print(stage_table[["columns used", "cv_macro_f1", "macro_f1", "f1_Dropout", "f1_Enrolled",
                   "f1_Graduate", "roc_auc"]].astype(float).round(3))

# %%
metric_names = ["macro_f1", "f1_Dropout", "f1_Enrolled", "f1_Graduate"]
metric_labels = ["Macro F1", "F1 Dropout", "F1 Enrolled", "F1 Graduate"]
bar_cols = ["#444444"] + COLOURS
x = np.arange(len(stage_table))

plt.figure(figsize=(8, 4.2))
for i in range(4):
    plt.bar(x + (i - 1.5) * 0.2, stage_table[metric_names[i]].astype(float), 0.2,
            label=metric_labels[i], color=bar_cols[i])
plt.xticks(x, stage_table.index)
plt.ylim(0, 1)
plt.ylabel("Test set score")
plt.title("Early warning: how scores change as more data is available")
plt.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
plt.tight_layout()
plt.savefig("figures/09_early_warning_stages.png", dpi=150)
plt.show()

# %% [markdown]
# ## Step 9: Which features matter most?
# I use permutation importance: shuffle one column and see how much the test macro F1 drops.
# A big drop means the model relies on that column.

# %%
def plot_importance(model, X_data, y_data, title, file_name):
    result = permutation_importance(model, X_data, y_data, scoring="f1_macro",
                                    n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_data.columns,
                        "importance": result.importances_mean,
                        "sd": result.importances_std})
    imp = imp.sort_values("importance", ascending=False)

    top = imp.head(12).iloc[::-1]     # top 12, reversed so the biggest is at the top of the chart
    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"], top["importance"], xerr=top["sd"], color="#2c7fb8", capsize=2)
    plt.xlabel("Drop in test macro F1 when the column is shuffled")
    plt.title(title)
    plt.tight_layout()
    plt.savefig("figures/" + file_name + ".png", dpi=150)
    plt.show()
    return imp

imp_full = plot_importance(best_model, X_test_new, y_test,
                           "Most important features: full model", "10_perm_importance_full")
imp_full.to_csv("results/perm_importance_full.csv", index=False)
print(imp_full.head(12).round(4).to_string(index=False))

# %%
model_A, X_test_A = stage_models["A: at enrolment"]
imp_A = plot_importance(model_A, X_test_A, y_test,
                        "Most important features: enrolment only model", "11_perm_importance_enrolment")
imp_A.to_csv("results/perm_importance_enrolment.csv", index=False)
print(imp_A.head(10).round(4).to_string(index=False))

# %%
print("Finished. Charts are in the figures folder and tables are in the results folder.")
