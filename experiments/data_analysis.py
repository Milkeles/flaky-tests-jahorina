"""
Statistical tests performed on the models' predictions for the test flakiness.

Author: Hristo Hristov
"""
import pandas as pd
import numpy as np
from icecream import ic
from scipy import stats
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

# ic writes to stderr by default, which mixes up the order with the prints.
ic.configureOutput(outputFunction=print)

# NOTE: I apologize to anybody who might be reading this for the lenghty comments, statistics is not my strong suite.
#       I needed to write down my reasoning, so that I don't get confused.

### TEST 1 ###
# Given a set of correct answers (flaky_dataset's labels), for H1 and H2, we try to measure
# how closely the models' answers resemble the real ones. We do not care about the individual models
# only whether they can overall reliably determine those things. Looking at the models individually, can however,
# be useful to make more observations and will be done later on. There are two groups - control labels and predicted labels.
# The data we observe is the labels - the correct ones, and the LLMs' answers. They're both for the same code.
# Therefore, the data is paired. We're also trying to determine reliability (the hypothesis has a direction), therefore, the test must be one-tailed.
# For this test, we're gonna measure merely whether the boolean flaky or not flaky is correct - which is a binary classification,
# thus we use binomial distribution to measure hypothesized probability of success.
# CONCLUSION: One-sided binomial test
# NOTE: Combine with Matthew's correlation coefficient (MCC), which would measure how well they classify.

# What reliable means in this case is hard to establish. Previous studies (Bernt 2026) show that LLMs without code under test (CUT)
# perform no better than randomly guessing (coin flip) - 50%. Thus, our measure of reliability has to be at least 50%.
# The goal is to establish a way for static flaky test detection, cheaper than repeated execution.
# There are several studies covering the issue of repeated execution:
# - Google reruns failing tests at least 10 times against the same code and if any passes, it's determined as flaky. (Luo et al., 2014)
# - Microsoft does it once by default (Lam et al., 2020).
# - 86% of the investigated flaky tests could not reproduce their flakiness locally, even after 100 executions (Lam et al., 2019)
# - (F. Leinen et. al. 2024) report the cost of a single repeated execution is $0.002 and of manual investigation - $5.67.
# A good measure of reliability would be how correct the models are, relative to 10 repeated executions (with shuffling) at detecting those flaky tests.
# As per the re-run protocol, that percentage is 37.2%. Ten shuffled reruns caught 61 of 90 IDoFT Python tests and 2 of 34
# Java tests (data/reruns/). Only tests whose 10 runs all gave a result count, so projects that would not build are left out.
# For the other 43 Python tests, the authors' 200-run results give the expected share 1 - p^10 - (1-p)^10 = 70.6%, where p is
# each test's failure rate. Together that is 68.6% for Python and 5.9% for Java. The two languages count equally, so the
# baseline holds for both rather than mostly for Python; weighting them by their flaky tests in the dataset (150 and 106)
# would give 42.6%.
# Reruns can only catch flaky tests, so this is a share of flaky tests, not an accuracy. A stable test cannot both pass and
# fail, so reruns are right on all 256 stable tests, and with half the dataset stable the accuracy is (0.372 + 1) / 2 = 0.686.

DATASET = "../data/dataset/flaky_dataset.jsonl"
MODEL_ANSWERS = "../data/outputs.csv"

BASELINE = 0.686
ALPHA = 0.05

real_labels = {}
predicted_labels = {}

data = pd.read_json(DATASET, lines=True)
predictions = pd.read_csv(MODEL_ANSWERS)

for _, row in data.iterrows():
    real_labels[row['id']] = row['is_flaky'] == True

for _, row in predictions.iterrows():
    test_id = row['id']
    answer = row['answer'].split('\n')[0].strip() == "FLAKY: yes"

    predicted_labels.setdefault(test_id, []).append(answer)

y_true = []
y_pred = []
correct = []

for test_id, answers in predicted_labels.items():
    for answer in answers:
        y_true.append(real_labels[test_id])
        y_pred.append(answer)
        correct.append(answer == real_labels[test_id])

accuracy = np.mean(correct)
mcc = matthews_corrcoef(y_true, y_pred)

predictions['flaky'] = predictions['answer'].str.split('\n').str[0].str.strip() == "FLAKY: yes"
predictions['real'] = predictions['id'].map(real_labels)
predictions['correct'] = predictions['flaky'] == predictions['real']

# What each MCC tells us. MCC goes from -1 (always wrong) through 0 (answers unrelated to the real labels) to 1 (always right).
# It uses all four counts - flaky tests caught, flaky tests missed, false alarms on stable tests and stable tests
# left alone. Half our tests are flaky, so always answering "yes" (or always "no") gets 50% accuracy and MCC 0.
# MCC is not a percentage: 0.47 means the answers clearly follow the real labels, but with many mistakes left.
# - mcc: all 5,120 answers counted together. How well the models as a group tell flaky tests from stable ones.
#   It is computed from the combined counts, which is not the same as averaging the five models' MCCs.
# - mcc_zero_shot and mcc_sequence: the same, split by strategy. If they're about equal, the sequence doesn't help
#   on average. But that combines five models, so one model gaining and another losing would cancel out.
#   That's why TEST 3 splits them again per model.
# The script gives no uncertainty for the MCCs; the bootstrap above is for accuracy.
zero_shot = predictions[predictions['strategy'] == 'zero-shot']
sequence = predictions[predictions['strategy'] == 'sequence']
mcc_zero_shot = matthews_corrcoef(zero_shot['real'], zero_shot['flaky'])
mcc_sequence = matthews_corrcoef(sequence['real'], sequence['flaky'])
majority_baseline = max(np.mean(y_true), 1 - np.mean(y_true))

# H0: p <= BASELINE
# H1: p > BASELINE
# NOTE: Predictions for the same test are potentially dependent,
# therefore the resulting p-value may be misleading.

binomial_result = stats.binomtest(
    k=sum(correct),
    n=len(correct),
    p=BASELINE,
    alternative="greater"
)

# The bootstrap shows how uncertain the score is. We can't collect new data, so we pretend to:
# draw a dataset of the same size from our own data at random (the same item may be drawn twice),
# compute the score, and repeat 10,000 times. The lower bound is the score 95% of these draws stay above;
# if even that beats the baseline, the result is not luck of the sample.
# We draw whole repositories, not single answers or tests. The 10 answers for a test (5 models x 2 strategies)
# look at the same code, and tests from the same repository tend to be right or wrong together.
# E.g. if a model gets both tests of project A right and both of project B wrong, that is 2 pieces of
# evidence (A and B), not 4; drawing projects keeps each project's tests together. The score stays the same,
# only the lower bound gets lower, since the data holds less independent evidence than its size suggests.

repositories = dict(zip(data['id'], data['cluster']))


def repository_bootstrap(correct_by_test):
    """One-sided lower bound of the share of correct answers, resampling repositories.
    correct_by_test maps a test id to the list of its answers' correctness."""
    hits, counts = {}, {}
    for test_id, results in correct_by_test.items():
        repository = repositories[test_id]
        hits[repository] = hits.get(repository, 0) + sum(results)
        counts[repository] = counts.get(repository, 0) + len(results)

    names = list(hits)
    result = stats.bootstrap(
        (np.array([hits[name] for name in names]), np.array([counts[name] for name in names])),
        lambda h, n: h.sum() / n.sum(),
        paired=True,
        vectorized=False,
        n_resamples=10_000,
        confidence_level=1 - ALPHA,
        alternative="greater",
        method="percentile",
        random_state=42
    )
    return result.confidence_interval.low


correct_by_test = {
    test_id: [answer == real_labels[test_id] for answer in answers]
    for test_id, answers in predicted_labels.items()
}

lower_bound = repository_bootstrap(correct_by_test)

print("--- TEST 1: H1, flaky or not ---")
ic(len(real_labels), len(predicted_labels), len(set(repositories.values())), len(correct), sum(correct), accuracy, mcc, mcc_zero_shot, mcc_sequence, majority_baseline, binomial_result.statistic, binomial_result.pvalue, lower_bound)

if lower_bound > BASELINE:
    print("Reject H0 🥳")
else:
    print("Fail to reject H0")

### TEST 2 ###
# H2 asks for more than H1: the model has to say whether the test is flaky and, if it is, also name its cause.
# An answer counts as correct when
# - the test is flaky, the model says FLAKY: yes and its CAUSE is the recorded category, or
# - the test is not flaky and the model says FLAKY: no.
# The 33 flaky tests whose cause is unknown (IDoFT publishes none for them) cannot be checked, so they are left out.
# Each answer is again either right or wrong, so the same one-sided binomial test applies, and the same
# repository bootstrap deals with several models answering the same test.
# CONCLUSION: One-sided binomial test, as in TEST 1.
# NOTE: Combine with Cohen's kappa, which measures how well the predicted causes ("none" for FLAKY: no) agree
#       with the recorded ones beyond the agreement expected by chance; it is to the categories what MCC is to the yes/no.

# Because reruns cannot identify a cause, H2 is tested against a no-information baseline: the accuracy of
# always giving the most common correct answer, the best anyone can do without reading the code.
# Here that answer is FLAKY: no. Of the 479 checked tests (256 non-flaky + 223 flaky with a known cause)
# it is right for the 256 non-flaky ones: 256 / 479 = 53.4%. Cohen's kappa is reported next to it
# as a chance-corrected measure of cause agreement.

real_causes = {}
predicted_causes = {}

for _, row in data.iterrows():
    real_causes[row['id']] = row['category']

for _, row in predictions.iterrows():
    lines = row['answer'].split('\n')
    flaky = lines[0].strip() == "FLAKY: yes"
    cause = lines[1].removeprefix("CAUSE:").strip().lower() if len(lines) > 1 else ""

    predicted_causes.setdefault(row['id'], []).append((flaky, cause))

correct_h2 = []
correct_by_test_h2 = {}

for test_id, answers in predicted_causes.items():
    if real_causes[test_id] == "unknown":
        continue

    if real_labels[test_id]:
        results = [flaky and cause == real_causes[test_id] for flaky, cause in answers]
    else:
        results = [not flaky for flaky, _ in answers]

    correct_h2.extend(results)
    correct_by_test_h2[test_id] = results

checked_causes = pd.Series([cause for cause in real_causes.values() if cause != "unknown"])
guess_baseline_h2 = checked_causes.value_counts(normalize=True).iloc[0]

# H0: p <= guess_baseline_h2
# H1: p > guess_baseline_h2
# NOTE: as in TEST 1, answers for the same test or repository are dependent, so the repository bootstrap is the safer check.

binomial_result_h2 = stats.binomtest(
    k=sum(correct_h2),
    n=len(correct_h2),
    p=guess_baseline_h2,
    alternative="greater"
)

lower_bound_h2 = repository_bootstrap(correct_by_test_h2)

cause_true = []
cause_pred = []

for test_id, answers in predicted_causes.items():
    if real_causes[test_id] == "unknown":
        continue
    for flaky, cause in answers:
        cause_true.append(real_causes[test_id])
        cause_pred.append(cause if flaky else "none")

kappa = cohen_kappa_score(cause_true, cause_pred)

print("\n--- TEST 2: H2, flaky or not and the cause ---")
ic(len(correct_by_test_h2), len(correct_h2), sum(correct_h2), np.mean(correct_h2), guess_baseline_h2, binomial_result_h2.pvalue, lower_bound_h2, kappa)

if lower_bound_h2 > guess_baseline_h2:
    print("H2: Reject H0 🥳")
else:
    print("H2: Fail to reject H0")
### TEST 3 ###
# Here we look at the models individually and compare the two prompting strategies - zero-shot and the prompt sequence.
# The question is whether the sequence changes how often a model is right compared to zero-shot.
# The groups are the zero-shot answers and the sequence answers. Both come from the same model, for the same 512 tests,
# so every test has one answer from each strategy. Therefore, the data is paired.
# Each answer is either right or wrong, so the data is nominal (binary), not a score we could average and compare.
# We don't know in advance whether the sequence helps or hurts (it could also confuse the model), therefore the test is two-tailed.
# The tests where both strategies are right, or both wrong, say nothing about which one is better.
# Only the tests where one strategy is right and the other wrong do, so the test compares those two counts.
# A chi-square test would treat the two groups as independent, which they aren't.
# CONCLUSION: McNemar's test, exact version, since some models only disagree with themselves on about 40 tests.
# NOTE: Combine with MCC for each strategy, to show how well each model classifies, not only how often it is right.# NOTE: There are five models, so five tests. With five tries, one could come out significant purely by luck,
#       so the p-values are Holm-adjusted.
# NOTE: A p-value above 0.05 doesn't prove the strategies are equally good, only that we can't tell them apart.
#       McNemar also treats tests as independent, while tests from the same repository may not be.

print("\n--- TEST 3: per model, zero-shot vs sequence ---")

results = []
for model, answers in predictions.groupby('model'):
    zero_shot = answers[answers['strategy'] == 'zero-shot'].set_index('id')
    sequence = answers[answers['strategy'] == 'sequence'].set_index('id').loc[zero_shot.index]

    z, s = zero_shot['correct'], sequence['correct']
    only_zero_shot = (z & ~s).sum()
    only_sequence = (~z & s).sum()
    table = [[(z & s).sum(), only_zero_shot], [only_sequence, (~z & ~s).sum()]]

    results.append({
        'model': model,
        'mcc zero-shot': matthews_corrcoef(zero_shot['real'], zero_shot['flaky']),
        'mcc sequence': matthews_corrcoef(sequence['real'], sequence['flaky']),
        'acc zero-shot': z.mean(),
        'acc sequence': s.mean(),
        'only zero-shot right': only_zero_shot,
        'only sequence right': only_sequence,
        'p': mcnemar(table, exact=True).pvalue,
    })

results = pd.DataFrame(results)
results['p holm'] = multipletests(results['p'], method='holm')[1]
print(results.round(3).to_string(index=False))
