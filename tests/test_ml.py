import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_unknown_raises():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

def test_scaler_fits_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, s = ml_utils.split_and_scale(X, y)
    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3
    assert abs(a.mean(axis=0)).max() < 1e-6

def test_threshold_custom_value():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]
def test_confusion_counts():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)
def test_precision_recall_values():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)


def test_precision_recall_no_zero_division():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)
def test_f1_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0
def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_clean_customers_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_prep_main_prints_summary(capsys):
    assert prep.main(["data/customers.csv"]) == 0
    out = capsys.readouterr().out
    assert "Raw rows: 621" in out
    assert "Clean rows: 600" in out


def test_split_data_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert len(X_train) == 450
    assert len(X_test) == 150
    assert y_test.sum() == 40


def test_group_report_small_example():
    report = train.group_report(
        [1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert report.loc["A", "customers"] == 2
    assert report.loc["A", "predicted_churn_pct"] == 50.0
    assert report.loc["B", "recall"] == 0.667


def test_ticket_model_accuracy():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    assert len(X_test) == 60
    assert metrics["accuracy"] == 0.967


def test_tickets_main_without_text_returns_1(capsys):
    assert tickets.main([]) == 1
    assert "Usage" in capsys.readouterr().err