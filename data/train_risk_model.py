"""Train the local risk model from the public no-show dataset.

Input:  the public "Medical Appointment No Shows" dataset. Download it by hand
        into data/raw/ and never commit it. Either copy works:

        * Medical-Appointment-No-Shows.arff from the dataset's OpenML mirror,
          https://www.openml.org/d/43439. No account is needed:
          https://www.openml.org/data/v1/download/22102264/Medical-Appointment-No-Shows.arff
        * KaggleV2-May-2016.csv from Kaggle,
          https://www.kaggle.com/datasets/joniarroba/noshowappointments

Output: data/models/risk_lr.json, a logistic regression stored as plain JSON.
        Its "source" line says which copy was read.

    python data/train_risk_model.py --data data/raw/Medical-Appointment-No-Shows.arff

Things this script is careful about:

* In this dataset ``No-show = Yes`` means the patient did NOT attend.
* Prior-visit features are computed in time order per patient, so a row never
  sees its own outcome or a later one. Earlier appointments on the same day count
  as prior, which is a small approximation.
* Gender, neighbourhood, the welfare-programme flag and the health-condition
  flags are left out on purpose (fairness and data minimisation).
* ``SMS_received`` is left out. The report prints why: check it before using it.
* The reported AUC comes from the most recent 20% of appointments, which the
  model did not see. The saved model is then refitted on everything.
* ``--compare`` also measures two other models on the same appointments: the
  logistic regression with one more column (booked on the day of the visit) and
  gradient boosting. Neither is saved. Each score is given twice: for every
  appointment, and for those booked at least a day ahead, which are the only
  ones a clinic can still reach before the visit.

The model shows the mechanism. It is trained on public data from Brazil, not on
a UAE pulmonology clinic.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

NUMERIC = ["age", "lead_time_days", "prior_appointments", "prior_no_show_rate", "first_visit"]
WEEKDAYS = [0, 1, 2, 3, 4, 5]  # Monday to Saturday
HOLDOUT_SHARE = 0.2
DEFAULT_OUT = Path(__file__).resolve().parent / "models" / "risk_lr.json"

DATASET = (
    "the public 'Medical Appointment No Shows' dataset "
    "(https://www.kaggle.com/datasets/joniarroba/noshowappointments)"
)
MIRROR = "https://www.openml.org/d/43439"
NOT_CLINICAL = "Demonstration only: not a UAE or pulmonology model."
# What the model file says about its data, by the copy that was read.
SOURCES = {
    "mirror": (
        f"Trained on {DATASET}, read from its OpenML mirror ({MIRROR}). OpenML lists the "
        "dataset's licence as CC BY-NC-SA 4.0, and this file is shared under the same licence. "
        f"{NOT_CLINICAL}"
    ),
    "csv": (
        f"Trained on {DATASET}, read from a CSV file. OpenML lists the dataset's licence as "
        f"CC BY-NC-SA 4.0 ({MIRROR}): check it before reuse. {NOT_CLINICAL}"
    ),
}


def is_mirror_file(path: Path) -> bool:
    return path.suffix.lower() == ".arff"


def read_arff(path: Path) -> pd.DataFrame:
    """The mirror's file: a header that names the columns, then rows with text in single quotes."""
    names: list[str] = []
    header_lines = 0
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            header_lines += 1
            words = line.split()
            keyword = words[0].lower() if words else ""
            if keyword == "@attribute":
                names.append(words[1].strip("'\""))
            elif keyword == "@data":
                break
    return pd.read_csv(path, skiprows=header_lines, header=None, names=names, quotechar="'")


def load(path: Path) -> pd.DataFrame:
    raw = read_arff(path) if is_mirror_file(path) else pd.read_csv(path)
    frame = pd.DataFrame(
        {
            "patient_id": raw["PatientId"].astype("int64"),
            "appointment_id": raw["AppointmentID"].astype("int64"),
            "scheduled": pd.to_datetime(raw["ScheduledDay"], utc=True).dt.tz_localize(None),
            "appointment": pd.to_datetime(raw["AppointmentDay"], utc=True).dt.tz_localize(None),
            "age": raw["Age"].astype("int64"),
            "sms_received": raw["SMS_received"].astype("int64"),
            "no_show": (raw["No-show"].astype(str).str.strip().str.lower() == "yes").astype("int64"),
        }
    )
    return frame


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    data["lead_time_days"] = (
        data["appointment"].dt.normalize() - data["scheduled"].dt.normalize()
    ).dt.days
    data = data[(data["lead_time_days"] >= 0) & data["age"].between(0, 110)]
    data = data.sort_values(["patient_id", "appointment", "appointment_id"]).reset_index(drop=True)

    by_patient = data.groupby("patient_id")
    data["prior_appointments"] = by_patient.cumcount()
    prior_no_shows = by_patient["no_show"].cumsum() - data["no_show"]
    data["prior_no_show_rate"] = np.where(
        data["prior_appointments"] > 0,
        prior_no_shows / data["prior_appointments"].clip(lower=1),
        0.0,
    )
    data["first_visit"] = (data["prior_appointments"] == 0).astype("int64")
    data["weekday"] = data["appointment"].dt.day_of_week
    return data


def design_matrix(data: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    numeric = scaler.transform(data[NUMERIC].to_numpy(dtype=float))
    weekday = np.column_stack([(data["weekday"] == day).to_numpy(dtype=float) for day in WEEKDAYS])
    return np.hstack([numeric, weekday])


def fit(data: pd.DataFrame) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(data[NUMERIC].to_numpy(dtype=float))
    model = LogisticRegression(max_iter=1000)
    model.fit(design_matrix(data, scaler), data["no_show"].to_numpy())
    return scaler, model


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The earlier appointments, to fit on, and the most recent ones, to score."""
    ordered = data.sort_values(["appointment", "appointment_id"])
    cut = int(len(ordered) * (1 - HOLDOUT_SHARE))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def evaluate(data: pd.DataFrame) -> dict:
    """Fit on the earlier appointments and score the most recent ones."""
    train, holdout = split(data)
    scaler, model = fit(train)
    predicted = model.predict_proba(design_matrix(holdout, scaler))[:, 1]
    actual = holdout["no_show"].to_numpy()

    bands = pd.qcut(predicted, 5, duplicates="drop")
    calibration = (
        pd.DataFrame({"band": bands, "predicted": predicted, "observed": actual})
        .groupby("band", observed=True)
        .mean()
        .round(3)
    )
    return {
        "rows_train": int(len(train)),
        "rows_holdout": int(len(holdout)),
        "base_rate": round(float(actual.mean()), 4),
        "auc": round(float(roc_auc_score(actual, predicted)), 4),
        "brier": round(float(brier_score_loss(actual, predicted)), 4),
        "calibration": [
            {"predicted": float(row.predicted), "observed": float(row.observed)}
            for row in calibration.itertuples()
        ],
    }


def compare_models(data: pd.DataFrame) -> dict:
    """Score two other models on the same holdout. Comparison only: neither is saved.

    A same-day booking is almost always attended, so telling it apart from the
    rest lifts the AUC without helping outreach. The scores are therefore also
    given for the appointments booked at least a day ahead.
    """
    train, holdout = split(data)
    scaler, model = fit(train)
    x_train, x_holdout = design_matrix(train, scaler), design_matrix(holdout, scaler)
    y_train, actual = train["no_show"].to_numpy(), holdout["no_show"].to_numpy()
    ahead = (holdout["lead_time_days"] >= 1).to_numpy()

    def with_same_day(frame: pd.DataFrame, matrix: np.ndarray) -> np.ndarray:
        return np.column_stack([matrix, (frame["lead_time_days"] == 0).to_numpy(dtype=float)])

    flagged = LogisticRegression(max_iter=1000).fit(with_same_day(train, x_train), y_train)
    boosted = HistGradientBoostingClassifier(random_state=0).fit(x_train, y_train)
    predictions = {
        "logistic_regression": model.predict_proba(x_holdout)[:, 1],
        "logistic_regression_with_same_day_flag": flagged.predict_proba(
            with_same_day(holdout, x_holdout)
        )[:, 1],
        "gradient_boosting": boosted.predict_proba(x_holdout)[:, 1],
    }
    return {
        "rows_holdout": int(len(holdout)),
        "rows_booked_ahead": int(ahead.sum()),
        "models": {
            name: {
                "auc": round(float(roc_auc_score(actual, predicted)), 4),
                "brier": round(float(brier_score_loss(actual, predicted)), 4),
                "auc_booked_ahead": round(float(roc_auc_score(actual[ahead], predicted[ahead])), 4),
                "brier_booked_ahead": round(
                    float(brier_score_loss(actual[ahead], predicted[ahead])), 4
                ),
            }
            for name, predicted in predictions.items()
        },
    }


def sms_check(data: pd.DataFrame) -> dict:
    """Why ``sms_received`` is left out: see whether it is tangled up with lead time."""
    grouped = data.groupby("sms_received").agg(
        no_show_rate=("no_show", "mean"), mean_lead_days=("lead_time_days", "mean"), rows=("no_show", "size")
    )
    return {
        str(int(flag)): {
            "no_show_rate": round(float(row.no_show_rate), 4),
            "mean_lead_days": round(float(row.mean_lead_days), 2),
            "rows": int(row.rows),
        }
        for flag, row in grouped.iterrows()
    }


def to_json(
    scaler: StandardScaler, model: LogisticRegression, rows: int, metrics: dict, source: str
) -> dict:
    coefficients = model.coef_[0]
    numeric = {
        name: {
            "mean": round(float(scaler.mean_[i]), 6),
            "scale": round(float(scaler.scale_[i]), 6),
            "coef": round(float(coefficients[i]), 6),
        }
        for i, name in enumerate(NUMERIC)
    }
    weekday = {
        str(day): round(float(coefficients[len(NUMERIC) + i]), 6) for i, day in enumerate(WEEKDAYS)
    }
    return {
        "kind": "logistic_regression",
        "placeholder": False,
        "source": source,
        "trained_on": date.today().isoformat(),
        "rows": rows,
        "holdout": metrics,
        "numeric": numeric,
        "weekday": weekday,
        "intercept": round(float(model.intercept_[0]), 6),
    }


def train(data_path: Path, out_path: Path = DEFAULT_OUT, with_comparison: bool = False) -> dict:
    data = build_features(load(data_path))
    metrics = evaluate(data)
    scaler, model = fit(data)  # the saved model uses every row
    source = SOURCES["mirror" if is_mirror_file(data_path) else "csv"]
    document = to_json(scaler, model, len(data), metrics, source)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # The same bytes on every machine: Unix line endings, on Windows too.
    out_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    result = {"model": document, "sms_check": sms_check(data)}
    if with_comparison:
        result["comparison"] = compare_models(data)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="path to the dataset: the mirror's .arff file or Kaggle's .csv file",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="also score two other models on the same holdout (they are not saved)",
    )
    args = parser.parse_args()

    result = train(args.data, args.out, with_comparison=args.compare)
    model, holdout = result["model"], result["model"]["holdout"]
    print(f"Wrote {args.out}")
    print(f"Rows used: {model['rows']:,}")
    print(
        f"Holdout (most recent {HOLDOUT_SHARE:.0%}): AUC {holdout['auc']}, "
        f"Brier {holdout['brier']}, base rate {holdout['base_rate']}"
    )
    print("Calibration by fifth (predicted vs observed):")
    for band in holdout["calibration"]:
        print(f"  {band['predicted']:.3f}  {band['observed']:.3f}")
    print("Coefficients on standardised features:")
    for name, spec in model["numeric"].items():
        print(f"  {name:<22}{spec['coef']:+.3f}")
    print("SMS check (why sms_received is left out):")
    for flag, row in result["sms_check"].items():
        print(
            f"  sms_received={flag}: no-show rate {row['no_show_rate']}, "
            f"mean lead time {row['mean_lead_days']} days, {row['rows']:,} rows"
        )
    if "comparison" in result:
        comparison = result["comparison"]
        print(
            f"Comparison on the same holdout, nothing saved. {comparison['rows_booked_ahead']:,} "
            f"of {comparison['rows_holdout']:,} appointments were booked at least a day ahead."
        )
        print(f"  {'':<40}{'all':^16}{'booked ahead':^16}")
        print(f"  {'':<40}{'AUC':>8}{'Brier':>8}{'AUC':>8}{'Brier':>8}")
        for name, scores in comparison["models"].items():
            print(
                f"  {name:<40}{scores['auc']:>8.4f}{scores['brier']:>8.4f}"
                f"{scores['auc_booked_ahead']:>8.4f}{scores['brier_booked_ahead']:>8.4f}"
            )
    print("Record these numbers. Do not oversell them.")


if __name__ == "__main__":
    main()
