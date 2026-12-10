"""The training script, run on a small made-up file shaped like the public dataset.

This checks the pipeline (cleaning, leakage-free prior features, the label
gotcha, the JSON it writes). It says nothing about real model quality.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from hadir.risk.adapters.local_lr import DEFAULT_MODEL_PATH, LocalLogisticScorer  # noqa: E402
from hadir.risk.domain import AppointmentFeatures  # noqa: E402
from hadir.shared.clock import FakeClock  # noqa: E402
from tests.builders import NOW  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[3] / "data" / "train_risk_model.py"


@pytest.fixture(scope="module")
def trainer():
    spec = importlib.util.spec_from_file_location("train_risk_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def made_up_file(path: Path, rows: int = 4000) -> Path:
    """Rows in the dataset's own column names, with a planted effect of lead time."""
    rng = np.random.default_rng(7)
    appointment = pd.Timestamp("2016-05-02") + pd.to_timedelta(rng.integers(0, 40, rows), unit="D")
    lead = rng.integers(0, 60, rows)
    missed = rng.random(rows) < (0.08 + 0.006 * lead)
    frame = pd.DataFrame(
        {
            "PatientId": rng.integers(1, 900, rows).astype(float),
            "AppointmentID": np.arange(5_000_000, 5_000_000 + rows),
            "Gender": rng.choice(["F", "M"], rows),
            "ScheduledDay": (appointment - pd.to_timedelta(lead, unit="D")).strftime(
                "%Y-%m-%dT08:30:00Z"
            ),
            "AppointmentDay": appointment.strftime("%Y-%m-%dT00:00:00Z"),
            "Age": rng.integers(0, 95, rows),
            "Neighbourhood": "X",
            "Scholarship": 0,
            "Hipertension": 0,
            "Diabetes": 0,
            "Alcoholism": 0,
            "Handcap": 0,
            "SMS_received": (lead > 3).astype(int),
            "No-show": np.where(missed, "Yes", "No"),
        }
    )
    frame.loc[0, "ScheduledDay"] = "2016-06-30T08:30:00Z"  # booked after the visit: must be dropped
    frame.loc[1, "Age"] = -1  # invalid age: must be dropped
    frame.to_csv(path, index=False)
    return path


MIRROR_HEADER = """\
% A made-up file in the layout of the dataset's OpenML mirror.
%
@RELATION Medical-Appointment-No-Shows

@ATTRIBUTE PatientId REAL
@ATTRIBUTE AppointmentID INTEGER
@ATTRIBUTE Gender STRING
@ATTRIBUTE ScheduledDay STRING
@ATTRIBUTE AppointmentDay STRING
@ATTRIBUTE Age INTEGER
@ATTRIBUTE Neighbourhood STRING
@ATTRIBUTE Scholarship INTEGER
@ATTRIBUTE Hipertension INTEGER
@ATTRIBUTE Diabetes INTEGER
@ATTRIBUTE Alcoholism INTEGER
@ATTRIBUTE Handcap INTEGER
@ATTRIBUTE SMS_received INTEGER
@ATTRIBUTE No-show STRING

@DATA
"""


def in_the_mirrors_layout(csv_path: Path, arff_path: Path) -> Path:
    """The same rows as the mirror stores them: a header, no column names, text in quotes."""
    rows = pd.read_csv(csv_path, dtype=str)
    rows["Neighbourhood"] = "'NORTH SIDE'"
    body = rows.to_csv(index=False, header=False, quoting=csv.QUOTE_NONE, lineterminator="\n")
    arff_path.write_text(MIRROR_HEADER + body, encoding="utf-8")
    return arff_path


def test_the_label_is_read_the_right_way_round(trainer, tmp_path):
    frame = trainer.load(made_up_file(tmp_path / "raw.csv"))
    raw = pd.read_csv(tmp_path / "raw.csv")
    assert frame["no_show"].sum() == (raw["No-show"] == "Yes").sum()


def test_cleaning_drops_impossible_rows_and_prior_features_do_not_leak(trainer, tmp_path):
    data = trainer.build_features(trainer.load(made_up_file(tmp_path / "raw.csv")))

    assert len(data) == 3998
    assert (data["lead_time_days"] >= 0).all() and data["age"].between(0, 110).all()

    # A patient's first visit has no history, whatever happened at that visit.
    first_visits = data[data["prior_appointments"] == 0]
    assert (first_visits["prior_no_show_rate"] == 0).all()
    assert (first_visits["first_visit"] == 1).all()

    # For one patient, recompute the history by hand from earlier rows only.
    patient = data["patient_id"].value_counts().index[0]
    visits = data[data["patient_id"] == patient].reset_index(drop=True)
    for position in range(len(visits)):
        earlier = visits.iloc[:position]
        expected = earlier["no_show"].mean() if position else 0.0
        assert visits.loc[position, "prior_appointments"] == position
        assert visits.loc[position, "prior_no_show_rate"] == pytest.approx(expected)


def test_training_writes_a_model_the_app_can_load(trainer, tmp_path):
    out = tmp_path / "risk_lr.json"

    result = trainer.train(made_up_file(tmp_path / "raw.csv"), out)

    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["placeholder"] is False
    assert set(document["numeric"]) == set(trainer.NUMERIC)
    assert document["numeric"]["lead_time_days"]["coef"] > 0  # the planted effect was found
    assert document["holdout"]["auc"] > 0.6
    assert "sms_received" not in json.dumps(document["numeric"])
    assert set(result["sms_check"]) == {"0", "1"}

    scorer = LocalLogisticScorer.from_file(FakeClock(NOW), out)
    short, long_ = scorer.score(
        [
            AppointmentFeatures("a", 40, 1, 2, 3, 0.0),
            AppointmentFeatures("b", 40, 55, 2, 3, 0.0),
        ]
    )
    assert not scorer.is_placeholder
    assert long_.probability > short.probability


def test_the_mirrors_file_trains_the_same_model_and_says_where_it_came_from(trainer, tmp_path):
    csv_path = made_up_file(tmp_path / "raw.csv")
    arff_path = in_the_mirrors_layout(csv_path, tmp_path / "raw.arff")

    trainer.train(csv_path, tmp_path / "from_csv.json")
    trainer.train(arff_path, tmp_path / "from_arff.json")

    from_csv = json.loads((tmp_path / "from_csv.json").read_text(encoding="utf-8"))
    from_arff = json.loads((tmp_path / "from_arff.json").read_text(encoding="utf-8"))
    assert from_arff.pop("source") == trainer.SOURCES["mirror"]
    assert from_csv.pop("source") == trainer.SOURCES["csv"]
    assert "read from its OpenML mirror" in trainer.SOURCES["mirror"]
    assert "mirror" not in trainer.SOURCES["csv"]
    assert from_arff == from_csv

    # The same bytes on every machine: no Windows line endings.
    assert b"\r" not in (tmp_path / "from_arff.json").read_bytes()


def test_the_apps_model_file_has_a_source_line_the_trainer_writes(trainer):
    """A trained file in the repo is one `make train` writes, not one edited by hand."""
    document = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    assert document["placeholder"] or document["source"] in trainer.SOURCES.values()


def test_the_comparison_uses_the_same_holdout_and_saves_nothing(trainer, tmp_path):
    raw = made_up_file(tmp_path / "raw.csv")
    plain, compared = tmp_path / "plain.json", tmp_path / "compared.json"

    without = trainer.train(raw, plain)
    result = trainer.train(raw, compared, with_comparison=True)

    assert "comparison" not in without
    comparison = result["comparison"]
    saved = json.loads(compared.read_text(encoding="utf-8"))["holdout"]
    assert comparison["rows_holdout"] == saved["rows_holdout"]
    assert 0 < comparison["rows_booked_ahead"] < comparison["rows_holdout"]
    assert list(comparison["models"]) == [
        "logistic_regression",
        "logistic_regression_with_same_day_flag",
        "gradient_boosting",
    ]
    # The first row is the saved kind of model, scored on the same appointments.
    assert comparison["models"]["logistic_regression"]["auc"] == saved["auc"]
    assert comparison["models"]["logistic_regression"]["brier"] == saved["brier"]
    for scores in comparison["models"].values():
        assert 0.5 < scores["auc"] < 1  # the planted effect of lead time was found
        assert 0.5 < scores["auc_booked_ahead"] < 1
        assert 0 < scores["brier"] < 0.25 and 0 < scores["brier_booked_ahead"] < 0.25

    # Comparison only: the model file is the same, and no other file appears.
    assert compared.read_bytes() == plain.read_bytes()
    written = sorted(item.name for item in tmp_path.iterdir())
    assert written == ["compared.json", "plain.json", "raw.csv"]
