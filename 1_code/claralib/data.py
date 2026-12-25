"""Dataset loaders for the multi-agent clinical decision-support study.

All data are real, public clinical datasets distributed through the Rdatasets
collection (https://github.com/vincentarelbundock/Rdatasets). No synthetic
data are generated anywhere in this code base.

Each loader returns (X: DataFrame of numeric features, y: int array in {0,1},
groups: dict[str, list[str]] clinically-motivated feature groups used only for
documentation; the agents themselves use data-driven feature views).
"""
import numpy as np
import pandas as pd

from . import paths

BASE = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"
SOURCES = {
    "pima": [("MASS", "Pima.tr2"), ("MASS", "Pima.te")],
    "wdbc": [("OncoDataSets", "BreastCancerWI_df")],
    "heart": [("MLDataR", "heartdisease")],
    "biopsy": [("MASS", "biopsy")],
    "sylhet": [("MLDataR", "diabetes_data")],
    "thyroid": [("MLDataR", "thyroid_disease")],
    "stroke": [("MLDataR", "stroke_classification")],
    "pbc": [("survival", "pbc")],
    "rotterdam": [("survival", "rotterdam")],
    "icu": [("Stat2Data", "ICU")],
    # second confirmatory wave (fixed before any model was run on it)
    "cardiac": [("CardioDataSets", "cardiac_failure_df")],
    "birthwt": [("MASS", "birthwt")],
    "nodules": [("OncoDataSets", "LungNodulesDetected_df")],
    "prostate": [("medicaldata", "blood_storage")],
    "stranded": [("MLDataR", "long_stayers")],
    "melanoma": [("MASS", "Melanoma")],
    "lungca": [("survival", "cancer")],
    "ncbirths": [("Stat2Data", "NCbirths")],
}
DEV = ["pima", "wdbc", "heart", "biopsy"]
CONF = ["sylhet", "thyroid", "stroke", "pbc", "rotterdam", "icu"]
WAVE2 = ["cardiac", "birthwt", "nodules", "prostate", "stranded", "melanoma", "lungca", "ncbirths"]

ALL = DEV + CONF + WAVE2

# Every distinct source file, numbered in order of first use: 2_data/raw/<nn>_<package>_<item>.csv
FILES = []
for _name in ALL:
    for _src in SOURCES[_name]:
        if _src not in FILES:
            FILES.append(_src)


def raw_path(pkg, item):
    return paths.DATA_RAW / f"{FILES.index((pkg, item)) + 1:02d}_{pkg}_{item}.csv"


def _raw(pkg, item):
    paths.DATA_RAW.mkdir(parents=True, exist_ok=True)
    path = raw_path(pkg, item)
    if not path.exists():
        import requests
        r = requests.get(f"{BASE}/{pkg}/{item}.csv", timeout=120)
        r.raise_for_status()
        with open(path, "wb") as fh:
            fh.write(r.content)
    return pd.read_csv(path)


def _yn(s):
    return s.map({"Yes": 1, "No": 0, "Y": 1, "N": 0}).astype(float)


def load(name):
    if name == "pima":
        df = pd.concat([_raw(*s) for s in SOURCES[name]], ignore_index=True)
        y = (df["type"] == "Yes").astype(int).values
        X = df.drop(columns=["rownames", "type"]).astype(float)
    elif name == "wdbc":
        df = _raw(*SOURCES[name][0])
        y = df["diagnosis"].astype(int).values
        X = df.drop(columns=["rownames", "diagnosis"]).astype(float)
    elif name == "heart":
        df = _raw(*SOURCES[name][0])
        y = df["HeartDisease"].astype(int).values
        X = df.drop(columns=["rownames", "HeartDisease"]).copy()
        X["Sex"] = (X["Sex"] == "M").astype(float)
        X["Angina"] = _yn(X["Angina"])
        ecg = pd.get_dummies(X["RestingECG"], prefix="ECG").astype(float)
        X = pd.concat([X.drop(columns=["RestingECG"]), ecg], axis=1).astype(float)
        # zeros in these two columns encode "not recorded"
        for c in ["Cholesterol", "RestingBP"]:
            X.loc[X[c] == 0, c] = np.nan
    elif name == "biopsy":
        df = _raw(*SOURCES[name][0])
        y = (df["class"] == "malignant").astype(int).values
        X = df.drop(columns=["rownames", "ID", "class"]).astype(float)
    elif name == "sylhet":
        df = _raw(*SOURCES[name][0])
        y = (df["DiabeticClass"] == "Positive").astype(int).values
        X = df.drop(columns=["rownames", "DiabeticClass"]).copy()
        X["Gender"] = (X["Gender"] == "Male").astype(float)
        for c in X.columns:
            if c not in ("Age", "Gender"):
                X[c] = _yn(X[c])
        X = X.astype(float)
    elif name == "thyroid":
        df = _raw(*SOURCES[name][0])
        y = (df["ThryroidClass"] == "sick").astype(int).values
        X = df.drop(columns=["rownames", "ThryroidClass", "ref_src"]).astype(float)
    elif name == "stroke":
        df = _raw(*SOURCES[name][0])
        y = df["stroke"].astype(int).values
        X = df.drop(columns=["rownames", "pat_id", "stroke"]).copy()
        X["gender"] = (X["gender"] == "Male").astype(float)
        X = X.astype(float)
    elif name == "pbc":
        df = _raw(*SOURCES[name][0])
        # 4-year mortality; patients censored (alive or transplanted) before
        # 4 years have unknown outcome and are removed.
        h = 4 * 365.25
        died = (df["status"] == 2) & (df["time"] <= h)
        alive = df["time"] > h
        keep = died | alive
        df = df[keep].reset_index(drop=True)
        y = ((df["status"] == 2) & (df["time"] <= h)).astype(int).values
        X = df.drop(columns=["rownames", "id", "time", "status", "trt", "stage"]).copy()
        X["sex"] = (X["sex"] == "m").astype(float)
        X = X.astype(float)
    elif name == "rotterdam":
        df = _raw(*SOURCES[name][0])
        # 5-year recurrence; patients censored before 5 years are removed.
        h = 5 * 365.25
        ev = (df["recur"] == 1) & (df["rtime"] <= h)
        fu = df["rtime"] > h
        df = df[ev | fu].reset_index(drop=True)
        y = ((df["recur"] == 1) & (df["rtime"] <= h)).astype(int).values
        X = df.drop(columns=["rownames", "pid", "year", "rtime", "recur", "dtime", "death"]).copy()
        X["size"] = X["size"].map({"<=20": 0.0, "20-50": 1.0, ">50": 2.0})
        X = X.astype(float)
    elif name == "icu":
        df = _raw(*SOURCES[name][0])
        y = (1 - df["Survive"]).astype(int).values  # 1 = died in ICU
        X = df.drop(columns=["rownames", "ID", "Survive", "AgeGroup"]).astype(float)
    elif name == "cardiac":
        df = _raw(*SOURCES[name][0])
        y = df["DEATH_EVENT"].astype(int).values
        X = df.drop(columns=["rownames", "DEATH_EVENT", "time"]).astype(float)  # follow-up time is not a baseline measurement
    elif name == "birthwt":
        df = _raw(*SOURCES[name][0])
        y = df["low"].astype(int).values
        X = df.drop(columns=["rownames", "low", "bwt"]).astype(float)  # birth weight defines the outcome
    elif name == "nodules":
        df = _raw(*SOURCES[name][0])
        y = df["malignant"].astype(int).values
        X = df.drop(columns=["rownames", "malignant"]).copy()
        X["sex"] = (X["sex"] == "M").astype(float)
        X["spiculate"] = (X["spiculate"] == "Yes").astype(float)
        X = pd.concat([X.drop(columns=["location", "smoke.status"]),
                       pd.get_dummies(X["location"], prefix="loc").astype(float),
                       pd.get_dummies(X["smoke.status"], prefix="smk").astype(float)], axis=1).astype(float)
    elif name == "prostate":
        df = _raw(*SOURCES[name][0])
        y = df["Recurrence"].astype(int).values
        X = df.drop(columns=["rownames", "Recurrence", "Censor", "TimeToRecurrence", "AnyAdjTherapy", "AdjRadTherapy"]).astype(float)  # post-operative treatment is excluded
    elif name == "stranded":
        df = _raw(*SOURCES[name][0])
        y = (df["stranded.label"] == "Stranded").astype(int).values
        X = df.drop(columns=["rownames", "stranded.label", "admit_date"]).copy()
        fr = pd.get_dummies(X["frailty_index"], prefix="frail").astype(float)
        X = pd.concat([X.drop(columns=["frailty_index"]), fr], axis=1).astype(float)
    elif name == "melanoma":
        df = _raw(*SOURCES[name][0])
        keep = df["status"].isin([1, 2])  # death from melanoma vs alive; deaths from other causes have no melanoma outcome
        df = df[keep].reset_index(drop=True)
        y = (df["status"] == 1).astype(int).values
        X = df.drop(columns=["rownames", "status", "time"]).astype(float)
    elif name == "lungca":
        df = _raw(*SOURCES[name][0])
        h = 365.25  # one-year mortality; patients censored before one year are removed
        died = (df["status"] == 2) & (df["time"] <= h)
        alive = df["time"] > h
        df = df[died | alive].reset_index(drop=True)
        y = ((df["status"] == 2) & (df["time"] <= h)).astype(int).values
        X = df.drop(columns=["rownames", "inst", "time", "status"]).astype(float)
    elif name == "ncbirths":
        df = _raw(*SOURCES[name][0])
        y = df["Low"].astype(int).values
        X = df.drop(columns=["rownames", "ID", "Low", "Premie", "BirthWeightOz", "BirthWeightGm", "HispMom", "MomRace"]).copy()
        X = X.astype(float)
    else:
        raise KeyError(name)
    X = X.loc[:, X.notna().any()]
    return X.reset_index(drop=True), np.asarray(y)


def summary():
    rows = []
    for n in ALL:
        X, y = load(n)
        rows.append(dict(dataset=n, role="development" if n in DEV else ("confirmatory" if n in CONF else "wave 2"),
                         n=len(y), p=X.shape[1], prevalence=round(float(y.mean()), 4),
                         missing_pct=round(100 * float(X.isna().mean().mean()), 2)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(summary().to_string(index=False))
