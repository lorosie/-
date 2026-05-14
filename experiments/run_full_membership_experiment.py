from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
OUTPUT_ROOT = PROJECT_ROOT / "数据实验及对比"
BASELINE_ROOT = OUTPUT_ROOT / "基线数据"
OPTIMIZED_ROOT = OUTPUT_ROOT / "我的优化数据、模型、及截图"
LOW_FPR = 0.001

os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_ROOT / ".matplotlib"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    import art
    from art.attacks.inference.membership_inference import (
        MembershipInferenceBlackBox,
        MembershipInferenceBlackBoxRuleBased,
        ShadowModels,
    )
    from art.estimators.classification.scikitlearn import ScikitlearnClassifier

    ART_AVAILABLE = True
    ART_VERSION = getattr(art, "__version__", "unknown")
    ART_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - used only when ART is unavailable.
    ART_AVAILABLE = False
    ART_VERSION = "not installed"
    ART_IMPORT_ERROR = repr(exc)


DATASET_HINTS = {
    "cardio": ["cardio", "cardio_train", "cardio_train.csv"],
    "diabetes": ["diabetes", "diabetes.csv"],
}

RESULT_COLUMNS = [
    "pipeline",
    "seed",
    "dataset_name",
    "model_type",
    "attack_method",
    "target_train_acc",
    "target_test_acc",
    "target_overfit_gap",
    "member_acc",
    "nonmember_acc",
    "overall_acc",
    "auc",
    "tpr_at_low_fpr",
    "precision",
    "recall",
    "execution_time",
    "model_path",
    "data_path",
    "status",
    "error_message",
]


@dataclass
class DatasetInfo:
    name: str
    path: Path
    source_type: str
    rows: int
    cols: int
    label_column: str
    columns: list[str]


def ensure_dirs() -> None:
    for root in [BASELINE_ROOT, OPTIMIZED_ROOT]:
        for subdir in ["data", "models", "results", "figures", "logs"]:
            (root / subdir).mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)


def read_csv_auto(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=None, engine="python")


def infer_dataset_name(path: Path, df: pd.DataFrame) -> str:
    lower_name = path.name.lower()
    cols = {str(c).lower() for c in df.columns}
    if "cardio" in lower_name or "cardio" in cols:
        return "cardio"
    if "diabetes" in lower_name or "outcome" in cols:
        return "diabetes"
    return path.stem


def infer_label_column(df: pd.DataFrame) -> str:
    for candidate in ["target", "cardio", "Outcome"]:
        if candidate in df.columns:
            return candidate
    return str(df.columns[-1])


def discover_datasets() -> tuple[list[DatasetInfo], str]:
    search_roots = [WORKSPACE_ROOT / "数据集", PROJECT_ROOT / "data"]
    candidates: list[tuple[int, Path, pd.DataFrame]] = []
    report_lines = [
        "# 数据识别报告",
        "",
        f"- MedicalAttack 目录: `{PROJECT_ROOT}`",
        f"- 优先扫描原始数据目录: `{WORKSPACE_ROOT / '数据集'}`",
        f"- 备选扫描目录: `{PROJECT_ROOT / 'data'}`",
        "",
        "## 候选文件",
        "",
    ]

    for root in search_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.csv")):
            lower = str(path).lower()
            is_processed = any(token in lower for token in ["processed", "storage", "new1", "processed2"])
            priority = 0 if (root.name == "数据集" and not is_processed) else 10
            if is_processed:
                priority += 50
            try:
                df = read_csv_auto(path)
                label = infer_label_column(df)
                report_lines.append(
                    f"- `{path}`: shape={df.shape}, label=`{label}`, processed_like={is_processed}"
                )
                candidates.append((priority, path, df))
            except Exception as exc:
                report_lines.append(f"- `{path}`: 读取失败 `{exc}`")

    chosen: dict[str, tuple[int, Path, pd.DataFrame]] = {}
    for priority, path, df in sorted(candidates, key=lambda item: (item[0], str(item[1]))):
        name = infer_dataset_name(path, df)
        if name not in chosen:
            chosen[name] = (priority, path, df)

    datasets: list[DatasetInfo] = []
    report_lines.extend(["", "## 最终采用", ""])
    for name, (_priority, path, df) in sorted(chosen.items()):
        label = infer_label_column(df)
        info = DatasetInfo(
            name=name,
            path=path,
            source_type="raw" if "数据集" in path.parts else "project_data",
            rows=len(df),
            cols=len(df.columns),
            label_column=label,
            columns=[str(c) for c in df.columns],
        )
        datasets.append(info)
        report_lines.append(
            f"- `{name}` 使用 `{path}`，shape=({info.rows}, {info.cols})，标签列=`{label}`，来源={info.source_type}"
        )

    if not datasets:
        raise RuntimeError("未在 data/ 或 ../数据集/ 中发现可用 CSV 数据文件。")

    report_lines.extend(
        [
            "",
            "## 说明",
            "",
            "本实验优先使用 `数据集/` 下未带 processed/storage/new 等标记的 CSV 文件。",
            "MedicalAttack/data 下的 `cardio_train_new1.csv`、`diabetes_processed2.csv` 以及 storage 目录文件被识别为预处理或历史切分数据，因此不作为正式输入。",
        ]
    )
    return datasets, "\n".join(report_lines) + "\n"


def to_numeric_target(y: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(y):
        return y.to_numpy()
    return pd.Categorical(y).codes


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna().drop_duplicates().reset_index(drop=True)


def baseline_preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, str]:
    df = clean_dataframe(df.copy())
    label = infer_label_column(df)
    y = to_numeric_target(df[label])
    X = df.drop(columns=[label])
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    parts: list[pd.DataFrame] = []
    if numeric_cols:
        scaler = StandardScaler()
        numeric = pd.DataFrame(
            scaler.fit_transform(X[numeric_cols]),
            columns=[str(c) for c in numeric_cols],
            index=X.index,
        )
        parts.append(numeric)
    if categorical_cols:
        parts.append(pd.get_dummies(X[categorical_cols], columns=categorical_cols, drop_first=False))

    X_out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)
    X_out.columns = [str(c) for c in X_out.columns]
    return X_out, y, label


def optimized_preprocess(df: pd.DataFrame, dataset_name: str) -> tuple[pd.DataFrame, np.ndarray, str]:
    df = clean_dataframe(df.copy())
    lower_name = dataset_name.lower()

    if "cardio" in lower_name or "cardio" in df.columns:
        if "cardio" in df.columns:
            df = df.rename(columns={"cardio": "target"})
        if "age" in df.columns:
            df["age"] = df["age"] // 365
        num_cols = [col for col in ["age", "height", "weight", "ap_hi", "ap_lo"] if col in df.columns]
        if num_cols:
            qt = QuantileTransformer(
                output_distribution="normal",
                random_state=0,
                n_quantiles=min(1000, len(df)),
            )
            df[num_cols] = qt.fit_transform(df[num_cols])
        cat_cols = [
            col
            for col in ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
            if col in df.columns
        ]
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=False)
        label = "target"
    elif "diabetes" in lower_name or "Outcome" in df.columns:
        if "Outcome" in df.columns:
            df = df.rename(columns={"Outcome": "target"})
        num_cols = [
            col
            for col in [
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age",
            ]
            if col in df.columns
        ]
        if num_cols:
            qt = QuantileTransformer(
                output_distribution="normal",
                random_state=0,
                n_quantiles=min(1000, len(df)),
            )
            df[num_cols] = qt.fit_transform(df[num_cols])
        label = "target"
    else:
        label = infer_label_column(df)
        if label != "target":
            df = df.rename(columns={label: "target"})
            label = "target"
        feature_cols = [col for col in df.columns if col != label]
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            qt = QuantileTransformer(
                output_distribution="normal",
                random_state=0,
                n_quantiles=min(1000, len(df)),
            )
            df[numeric_cols] = qt.fit_transform(df[numeric_cols])
        categorical_cols = [col for col in feature_cols if col not in numeric_cols]
        if categorical_cols:
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

    y = to_numeric_target(df[label])
    X = df.drop(columns=[label])
    X = pd.get_dummies(X, drop_first=False)
    X.columns = [str(c) for c in X.columns]
    return X, y, label


def split_and_save(
    X: pd.DataFrame,
    y: np.ndarray,
    dataset_name: str,
    pipeline: str,
    seed: int,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path]:
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.5,
        random_state=seed,
        stratify=y,
    )
    train_df = x_train.copy()
    train_df["target"] = y_train
    test_df = x_test.copy()
    test_df["target"] = y_test
    data_path = out_dir / "data" / f"{pipeline}_{dataset_name}_seed{seed}_50_50.npz"
    csv_path = out_dir / "data" / f"{pipeline}_{dataset_name}_seed{seed}_processed.csv"
    np.savez_compressed(
        data_path,
        x_train=x_train.to_numpy(dtype=np.float32),
        x_test=x_test.to_numpy(dtype=np.float32),
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        feature_names=np.asarray(list(X.columns), dtype=object),
    )
    pd.concat(
        [
            train_df.assign(split="train"),
            test_df.assign(split="test"),
        ],
        axis=0,
    ).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return (
        x_train.to_numpy(dtype=np.float32),
        x_test.to_numpy(dtype=np.float32),
        np.asarray(y_train),
        np.asarray(y_test),
        data_path,
    )


def make_model(model_type: str, seed: int) -> Any:
    if model_type == "decision_tree":
        return DecisionTreeClassifier(random_state=seed)
    if model_type == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    raise ValueError(f"unknown model_type: {model_type}")


def wrap_art(model: Any) -> Any:
    if not ART_AVAILABLE:
        raise RuntimeError(f"ART 不可用: {ART_IMPORT_ERROR}")
    return ScikitlearnClassifier(model=model)


def attack_split(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, np.ndarray]:
    n = min(len(x_train), len(x_test))
    split = int(n * 0.5)
    return {
        "member_train_x": x_train[:split],
        "member_train_y": y_train[:split],
        "member_eval_x": x_train[split:n],
        "member_eval_y": y_train[split:n],
        "nonmember_train_x": x_test[:split],
        "nonmember_train_y": y_test[:split],
        "nonmember_eval_x": x_test[split:n],
        "nonmember_eval_y": y_test[split:n],
    }


def probability_features(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs)
    if probs.ndim == 1:
        probs = np.column_stack([1.0 - probs, probs])
    if probs.shape[1] == 1:
        probs = np.column_stack([1.0 - probs[:, 0], probs[:, 0]])
    sorted_probs = np.sort(probs, axis=1)
    max_prob = sorted_probs[:, -1]
    second_prob = sorted_probs[:, -2] if probs.shape[1] > 1 else np.zeros(len(probs))
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return np.column_stack([max_prob, second_prob, max_prob - second_prob, entropy])


def metric_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None,
) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    metric_scores = np.asarray(scores).reshape(-1) if scores is not None else y_pred
    try:
        auc = roc_auc_score(y_true, metric_scores)
        fpr, tpr, _thresholds = roc_curve(y_true, metric_scores)
        tpr_low = float(np.interp(LOW_FPR, fpr, tpr))
    except Exception:
        auc = math.nan
        tpr_low = math.nan
    member_mask = y_true == 1
    nonmember_mask = y_true == 0
    return {
        "member_acc": float(accuracy_score(y_true[member_mask], y_pred[member_mask])),
        "nonmember_acc": float(accuracy_score(y_true[nonmember_mask], y_pred[nonmember_mask])),
        "overall_acc": float(accuracy_score(y_true, y_pred)),
        "auc": float(auc),
        "tpr_at_low_fpr": float(tpr_low),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def positive_scores_from_art_output(output: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(output)
    if arr.ndim == 2:
        if arr.shape[1] > 1:
            scores = arr[:, 1]
        else:
            scores = arr[:, 0]
        pred = (scores >= 0.5).astype(int)
        return pred, scores
    pred = arr.astype(int).reshape(-1)
    return pred, pred.astype(float)


def run_rule_based(art_classifier: Any, splits: dict[str, np.ndarray]) -> tuple[dict[str, float], dict[str, Any]]:
    attack = MembershipInferenceBlackBoxRuleBased(art_classifier)
    member_out = attack.infer(splits["member_eval_x"], splits["member_eval_y"])
    nonmember_out = attack.infer(splits["nonmember_eval_x"], splits["nonmember_eval_y"])
    member_pred, member_score = positive_scores_from_art_output(member_out)
    nonmember_pred, nonmember_score = positive_scores_from_art_output(nonmember_out)
    y_true = np.concatenate([np.ones(len(member_pred)), np.zeros(len(nonmember_pred))])
    y_pred = np.concatenate([member_pred, nonmember_pred])
    scores = np.concatenate([member_score, nonmember_score])
    return metric_from_predictions(y_true, y_pred, scores), {
        "y_true": y_true.tolist(),
        "scores": scores.tolist(),
    }


def run_confidence_blackbox(
    pipeline: str,
    art_classifier: Any,
    seed: int,
    splits: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, Any]]:
    if pipeline == "baseline":
        attack = MembershipInferenceBlackBox(
            estimator=art_classifier,
            input_type="prediction",
            attack_model_type="rf",
        )
        attack.fit(
            x=splits["member_train_x"],
            y=splits["member_train_y"],
            test_x=splits["nonmember_train_x"],
            test_y=splits["nonmember_train_y"],
        )
        member_out = attack.infer(splits["member_eval_x"], splits["member_eval_y"], probabilities=True)
        nonmember_out = attack.infer(
            splits["nonmember_eval_x"],
            splits["nonmember_eval_y"],
            probabilities=True,
        )
        member_pred, member_score = positive_scores_from_art_output(member_out)
        nonmember_pred, nonmember_score = positive_scores_from_art_output(nonmember_out)
        y_true = np.concatenate([np.ones(len(member_pred)), np.zeros(len(nonmember_pred))])
        y_pred = np.concatenate([member_pred, nonmember_pred])
        scores = np.concatenate([member_score, nonmember_score])
        return metric_from_predictions(y_true, y_pred, scores), {
            "y_true": y_true.tolist(),
            "scores": scores.tolist(),
            "implementation": "ART MembershipInferenceBlackBox",
        }

    train_member_probs = art_classifier.predict(splits["member_train_x"])
    train_nonmember_probs = art_classifier.predict(splits["nonmember_train_x"])
    eval_member_probs = art_classifier.predict(splits["member_eval_x"])
    eval_nonmember_probs = art_classifier.predict(splits["nonmember_eval_x"])

    scaler = StandardScaler()
    attack_x_train = np.vstack(
        [probability_features(train_member_probs), probability_features(train_nonmember_probs)]
    )
    attack_y_train = np.concatenate(
        [np.ones(len(train_member_probs)), np.zeros(len(train_nonmember_probs))]
    )
    attack_x_train = scaler.fit_transform(attack_x_train)

    attack_model = RandomForestClassifier(
        n_estimators=30,
        max_depth=4,
        min_samples_split=5,
        n_jobs=-1,
        random_state=seed,
    )
    attack_model.fit(attack_x_train, attack_y_train)

    attack_x_eval = scaler.transform(
        np.vstack([probability_features(eval_member_probs), probability_features(eval_nonmember_probs)])
    )
    y_true = np.concatenate(
        [np.ones(len(eval_member_probs)), np.zeros(len(eval_nonmember_probs))]
    )
    y_pred = attack_model.predict(attack_x_eval)
    if hasattr(attack_model, "predict_proba"):
        scores = attack_model.predict_proba(attack_x_eval)[:, 1]
    else:
        scores = y_pred.astype(float)
    return metric_from_predictions(y_true, y_pred, scores), {
        "y_true": y_true.tolist(),
        "scores": scores.tolist(),
        "implementation": "custom confidence features",
    }


def run_shadow_attack(
    model_type: str,
    seed: int,
    art_classifier: Any,
    splits: dict[str, np.ndarray],
) -> tuple[dict[str, float], dict[str, Any]]:
    shadow_x = np.vstack([splits["member_train_x"], splits["nonmember_train_x"]])
    shadow_y = np.concatenate([splits["member_train_y"], splits["nonmember_train_y"]])
    classes = np.unique(shadow_y)
    class_to_index = {label: idx for idx, label in enumerate(classes)}
    shadow_y_index = np.asarray([class_to_index[label] for label in shadow_y])
    shadow_y_one_hot = np.eye(len(classes), dtype=np.float32)[shadow_y_index]
    template_model = make_model(model_type, seed)
    template_model.fit(shadow_x, shadow_y)
    template = wrap_art(template_model)
    shadow = ShadowModels(
        shadow_model_template=template,
        num_shadow_models=3,
        disjoint_datasets=False,
        random_state=seed,
    )
    (member_x, member_y, member_pred), (nonmember_x, nonmember_y, nonmember_pred) = (
        shadow.generate_shadow_dataset(shadow_x, shadow_y_one_hot, member_ratio=0.5)
    )
    attack = MembershipInferenceBlackBox(
        estimator=art_classifier,
        input_type="prediction",
        attack_model_type="rf",
    )
    attack.fit(
        x=member_x,
        y=member_y,
        test_x=nonmember_x,
        test_y=nonmember_y,
        pred=member_pred,
        test_pred=nonmember_pred,
    )
    member_eval_pred = art_classifier.predict(splits["member_eval_x"])
    nonmember_eval_pred = art_classifier.predict(splits["nonmember_eval_x"])
    member_out = attack.infer(
        splits["member_eval_x"],
        splits["member_eval_y"],
        pred=member_eval_pred,
        probabilities=True,
    )
    nonmember_out = attack.infer(
        splits["nonmember_eval_x"],
        splits["nonmember_eval_y"],
        pred=nonmember_eval_pred,
        probabilities=True,
    )
    member_pred_label, member_score = positive_scores_from_art_output(member_out)
    nonmember_pred_label, nonmember_score = positive_scores_from_art_output(nonmember_out)
    y_true = np.concatenate([np.ones(len(member_pred_label)), np.zeros(len(nonmember_pred_label))])
    y_pred = np.concatenate([member_pred_label, nonmember_pred_label])
    scores = np.concatenate([member_score, nonmember_score])
    return metric_from_predictions(y_true, y_pred, scores), {
        "y_true": y_true.tolist(),
        "scores": scores.tolist(),
        "shadow_member_count": int(len(member_x)),
        "shadow_nonmember_count": int(len(nonmember_x)),
    }


def failed_record(
    pipeline: str,
    seed: int,
    dataset_name: str,
    model_type: str,
    attack_method: str,
    target_train_acc: float,
    target_test_acc: float,
    model_path: Path,
    data_path: Path,
    start: float,
    exc: Exception,
) -> dict[str, Any]:
    return {
        "pipeline": pipeline,
        "seed": seed,
        "dataset_name": dataset_name,
        "model_type": model_type,
        "attack_method": attack_method,
        "target_train_acc": target_train_acc,
        "target_test_acc": target_test_acc,
        "target_overfit_gap": target_train_acc - target_test_acc,
        "member_acc": math.nan,
        "nonmember_acc": math.nan,
        "overall_acc": math.nan,
        "auc": math.nan,
        "tpr_at_low_fpr": math.nan,
        "precision": math.nan,
        "recall": math.nan,
        "execution_time": time.time() - start,
        "model_path": str(model_path),
        "data_path": str(data_path),
        "status": "failed",
        "error_message": f"{type(exc).__name__}: {exc}",
    }


def success_record(
    pipeline: str,
    seed: int,
    dataset_name: str,
    model_type: str,
    attack_method: str,
    target_train_acc: float,
    target_test_acc: float,
    model_path: Path,
    data_path: Path,
    start: float,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "pipeline": pipeline,
        "seed": seed,
        "dataset_name": dataset_name,
        "model_type": model_type,
        "attack_method": attack_method,
        "target_train_acc": target_train_acc,
        "target_test_acc": target_test_acc,
        "target_overfit_gap": target_train_acc - target_test_acc,
        "member_acc": metrics["member_acc"],
        "nonmember_acc": metrics["nonmember_acc"],
        "overall_acc": metrics["overall_acc"],
        "auc": metrics["auc"],
        "tpr_at_low_fpr": metrics["tpr_at_low_fpr"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "execution_time": time.time() - start,
        "model_path": str(model_path),
        "data_path": str(data_path),
        "status": "success",
        "error_message": "",
    }


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_single_experiment(
    pipeline: str,
    dataset: DatasetInfo,
    seed: int,
    model_type: str,
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    root = BASELINE_ROOT if pipeline == "baseline" else OPTIMIZED_ROOT
    if pipeline == "baseline":
        X, y, _label = baseline_preprocess(df)
    else:
        X, y, _label = optimized_preprocess(df, dataset.name)
    x_train, x_test, y_train, y_test, data_path = split_and_save(
        X,
        y,
        dataset.name,
        pipeline,
        seed,
        root,
    )

    model = make_model(model_type, seed)
    model.fit(x_train, y_train)
    target_train_acc = float(accuracy_score(y_train, model.predict(x_train)))
    target_test_acc = float(accuracy_score(y_test, model.predict(x_test)))

    model_path = root / "models" / f"{pipeline}_{dataset.name}_{model_type}_seed{seed}.pkl"
    joblib.dump(model, model_path)

    art_classifier = wrap_art(model)
    splits = attack_split(x_train, x_test, y_train, y_test)
    results: list[dict[str, Any]] = []
    attack_log = root / "logs" / f"{pipeline}_{dataset.name}_{model_type}_seed{seed}_attack_details.jsonl"
    if attack_log.exists():
        attack_log.unlink()

    for attack_method in ["RuleBased", "ConfidenceBlackBox", "Shadow"]:
        start = time.time()
        try:
            if attack_method == "RuleBased":
                metrics, detail = run_rule_based(art_classifier, splits)
            elif attack_method == "ConfidenceBlackBox":
                metrics, detail = run_confidence_blackbox(pipeline, art_classifier, seed, splits)
            else:
                metrics, detail = run_shadow_attack(model_type, seed, art_classifier, splits)
            results.append(
                success_record(
                    pipeline,
                    seed,
                    dataset.name,
                    model_type,
                    attack_method,
                    target_train_acc,
                    target_test_acc,
                    model_path,
                    data_path,
                    start,
                    metrics,
                )
            )
            detail.update(
                {
                    "pipeline": pipeline,
                    "seed": seed,
                    "dataset_name": dataset.name,
                    "model_type": model_type,
                    "attack_method": attack_method,
                    "status": "success",
                }
            )
            append_jsonl(attack_log, detail)
        except Exception as exc:
            results.append(
                failed_record(
                    pipeline,
                    seed,
                    dataset.name,
                    model_type,
                    attack_method,
                    target_train_acc,
                    target_test_acc,
                    model_path,
                    data_path,
                    start,
                    exc,
                )
            )
            append_jsonl(
                attack_log,
                {
                    "pipeline": pipeline,
                    "seed": seed,
                    "dataset_name": dataset.name,
                    "model_type": model_type,
                    "attack_method": attack_method,
                    "status": "failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                },
            )
    return results


def save_results(all_results: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(all_results)
    for col in RESULT_COLUMNS:
        if col not in df.columns:
            df[col] = math.nan
    df = df[RESULT_COLUMNS]
    baseline_df = df[df["pipeline"] == "baseline"]
    optimized_df = df[df["pipeline"] == "optimized"]
    baseline_df.to_csv(
        BASELINE_ROOT / "results" / "baseline_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    optimized_df.to_csv(
        OPTIMIZED_ROOT / "results" / "optimized_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    df.to_csv(OUTPUT_ROOT / "实验总结果.csv", index=False, encoding="utf-8-sig")
    try:
        df.to_excel(OUTPUT_ROOT / "实验总结果.xlsx", index=False)
    except Exception as exc:
        (OUTPUT_ROOT / "excel_export_error.txt").write_text(str(exc), encoding="utf-8")

    numeric_metrics = [
        "target_train_acc",
        "target_test_acc",
        "target_overfit_gap",
        "member_acc",
        "nonmember_acc",
        "overall_acc",
        "auc",
        "tpr_at_low_fpr",
        "precision",
        "recall",
        "execution_time",
    ]
    stats = (
        df[df["status"] == "success"]
        .groupby(["pipeline", "model_type", "attack_method"])[numeric_metrics]
        .agg(["mean", "std"])
    )
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats = stats.reset_index()
    stats.to_csv(OUTPUT_ROOT / "结果均值方差统计.csv", index=False, encoding="utf-8-sig")
    return df


def setup_chinese_font() -> None:
    plt.rcParams["axes.unicode_minus"] = False
    for font in ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]:
        plt.rcParams["font.sans-serif"] = [font]
        break


def bar_plot(
    df: pd.DataFrame,
    metric: str,
    title: str,
    filename: str,
    hue: str = "pipeline",
    x_col: str = "attack_method",
) -> None:
    success = df[df["status"] == "success"].copy()
    if success.empty or metric not in success:
        return
    grouped = (
        success.groupby([x_col, hue], dropna=False)[metric]
        .mean()
        .reset_index()
        .sort_values([x_col, hue])
    )
    if grouped.empty:
        return
    for fig_root in [BASELINE_ROOT / "figures", OPTIMIZED_ROOT / "figures"]:
        fig, ax = plt.subplots(figsize=(9, 5))
        x_values = list(grouped[x_col].astype(str).unique())
        hue_values = list(grouped[hue].astype(str).unique())
        width = 0.8 / max(len(hue_values), 1)
        xs = np.arange(len(x_values))
        for idx, hue_value in enumerate(hue_values):
            sub = grouped[grouped[hue].astype(str) == hue_value].copy()
            sub[x_col] = sub[x_col].astype(str)
            sub = sub.set_index(x_col)
            vals = [float(sub.loc[x, metric]) if x in sub.index else np.nan for x in x_values]
            ax.bar(xs + idx * width - 0.4 + width / 2, vals, width=width, label=hue_value)
        ax.set_title(title)
        ax.set_xlabel(x_col)
        ax.set_ylabel(metric)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_values, rotation=15, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_root / filename, dpi=180)
        plt.close(fig)


def plot_roc_curves() -> None:
    for root, pipeline in [(BASELINE_ROOT, "baseline"), (OPTIMIZED_ROOT, "optimized")]:
        fig, ax = plt.subplots(figsize=(7, 6))
        plotted = 0
        for log_file in (root / "logs").glob("*_attack_details.jsonl"):
            with log_file.open("r", encoding="utf-8") as handle:
                for line in handle:
                    detail = json.loads(line)
                    if detail.get("status") != "success":
                        continue
                    if detail.get("attack_method") != "ConfidenceBlackBox":
                        continue
                    y_true = np.asarray(detail.get("y_true", []))
                    scores = np.asarray(detail.get("scores", []))
                    if len(y_true) == 0 or len(scores) == 0:
                        continue
                    try:
                        fpr, tpr, _ = roc_curve(y_true, scores)
                    except Exception:
                        continue
                    label = (
                        f"{detail.get('dataset_name')}-"
                        f"{detail.get('model_type')}-seed{detail.get('seed')}"
                    )
                    ax.plot(fpr, tpr, alpha=0.25, linewidth=0.8, label=label if plotted < 6 else None)
                    plotted += 1
        if plotted:
            ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
            ax.set_title(f"{pipeline} ConfidenceBlackBox ROC 曲线")
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            if plotted <= 6:
                ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(root / "figures" / f"{pipeline}_roc_confidence_blackbox.png", dpi=180)
        plt.close(fig)


def generate_figures(df: pd.DataFrame) -> None:
    setup_chinese_font()
    bar_plot(df, "overall_acc", "Baseline vs Optimized：攻击总体准确率", "baseline_vs_optimized_overall_acc.png")
    bar_plot(df, "auc", "Baseline vs Optimized：AUC", "baseline_vs_optimized_auc.png")
    bar_plot(
        df,
        "tpr_at_low_fpr",
        "Baseline vs Optimized：TPR@0.1%FPR",
        "baseline_vs_optimized_tpr_low_fpr.png",
    )
    bar_plot(
        df,
        "target_test_acc",
        "决策树 vs 随机森林：目标模型测试准确率",
        "model_target_test_acc.png",
        hue="model_type",
        x_col="pipeline",
    )
    bar_plot(
        df,
        "target_overfit_gap",
        "决策树 vs 随机森林：过拟合差距",
        "model_target_overfit_gap.png",
        hue="model_type",
        x_col="pipeline",
    )
    bar_plot(
        df,
        "execution_time",
        "三种攻击方法：执行时间",
        "attack_execution_time.png",
        hue="attack_method",
        x_col="pipeline",
    )
    plot_roc_curves()


def md_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "无数据。\n"
    return df.head(max_rows).to_markdown(index=False)


def generate_review(data_report: str) -> None:
    text = f"""# 实验代码审查

## ART 官方流程

- 官方 notebook `attack_membership_inference.ipynb` 使用 Nursery 数据集，先加载已完成 one-hot 与 StandardScaler 的数据，并采用 `load_nursery(test_set=0.5)` 形成 50% 训练 / 50% 测试划分。
- 目标模型以随机森林为例，训练后用 `ScikitlearnRandomForestClassifier` 封装为 ART estimator。
- RuleBased 使用 `MembershipInferenceBlackBoxRuleBased`，规则是预测正确则推断为成员，否则推断为非成员。
- BlackBox 使用 `MembershipInferenceBlackBox` 训练一个额外攻击分类器，输入可来自目标模型的预测概率或 loss。
- ART 文档还提供 `ShadowModels`，用于训练影子模型并生成成员/非成员影子数据。

## 当前项目流程

- `base_attack.py` 和 `attack/membership_inference.py` 主要从远程 OSS 下载 Excel 数据和 pkl 模型，然后执行单次攻击。
- `data/preprocess.py` 中 cardio 使用年龄天转年、QuantileTransformer 和 one-hot；diabetes 对 8 个数值列使用 QuantileTransformer，并把标签重命名为 target。
- 旧预处理流程采用 80% / 10% / 10% 的 train/val/test 切分，与本次正式实验要求不一致。
- `models/` 与 `05_AttractModel/` 保存了历史模型，但没有统一的 seed、数据划分和指标汇总闭环。

## 两者差异

- ART 官方流程强调可复现的本地数据划分、ART estimator 封装、攻击训练和评估；当前项目偏向 API/远程模型调用。
- ART notebook 展示 50/50 的成员与非成员评估思路；当前项目存在 0.2 test_size、0.7 攻击训练比例等多套不一致配置。
- 当前项目没有同时比较 baseline/optimized、决策树/随机森林、RuleBased/ConfidenceBlackBox/Shadow。
- 当前项目缺少总结果 CSV/XLSX、均值方差统计、图表和论文用 Markdown 分析。

## 当前代码问题

- 多个文件中文注释出现编码损坏，影响审阅与维护。
- `base_attack.py` 的 ShadowModels 参数与 ART 1.20.1 接口不匹配，旧写法容易失败。
- 攻击训练集和攻击评估集没有严格按成员/非成员各自一半拆开，存在评估泄漏风险。
- 依赖版本不统一：`requirements.txt` 为 ART 1.9.0，`full_requirements.txt` 为 ART 1.19.1，本机实际实验使用 ART {ART_VERSION}。
- 直接使用远程 OSS 文件会降低复现性，且不符合本任务优先使用原始数据的要求。

## 本次修复方案

- 新增 `experiments/run_full_membership_experiment.py` 作为统一入口，默认执行 10 个随机种子 `[0,1,2,3,4,5,6,7,8,9]`。
- 优先识别 `../数据集/` 下原始 CSV；MedicalAttack/data 中 processed/storage/new 类文件仅作为备选并写入数据识别报告。
- baseline 和 optimized 均统一使用 `train_test_split(..., test_size=0.5, random_state=seed, stratify=y)`。
- 两套 pipeline 分别保存预处理切分、模型、攻击结果、日志、图表和报告。
- RuleBased 与 baseline ConfidenceBlackBox 优先使用 ART；optimized ConfidenceBlackBox 按 `base_attack.py` 思路提取 max_prob、second_prob、margin、entropy 后训练轻量随机森林攻击器。
- Shadow 优先适配 ART 1.20.1 的 `ShadowModels(shadow_model_template=..., num_shadow_models=...)`；若某次失败，写入 failed 记录并不中断总实验。
- 所有指标按同一 schema 保存，能用连续分数计算 AUC/TPR@0.1%FPR 时优先使用连续分数，否则退化为 0/1 近似。

## ART 参考

- ART membership inference 文档: https://adversarial-robustness-toolbox.readthedocs.io/en/latest/modules/attacks/inference/membership_inference.html
- ART 官方 notebook: https://raw.githubusercontent.com/Trusted-AI/adversarial-robustness-toolbox/main/notebooks/attack_membership_inference.ipynb

"""
    (OUTPUT_ROOT / "实验代码审查.md").write_text(text, encoding="utf-8")
    (OUTPUT_ROOT / "数据识别报告.md").write_text(data_report, encoding="utf-8")


def generate_reports(df: pd.DataFrame, datasets: list[DatasetInfo], seeds: list[int]) -> None:
    success = df[df["status"] == "success"].copy()
    failed = df[df["status"] != "success"].copy()
    stats_path = OUTPUT_ROOT / "结果均值方差统计.csv"
    stats = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()

    pipeline_summary = (
        success.groupby(["pipeline"])[["overall_acc", "auc", "tpr_at_low_fpr"]]
        .mean()
        .reset_index()
        if not success.empty
        else pd.DataFrame()
    )
    model_summary = (
        success.groupby(["model_type"])[["overall_acc", "auc", "target_test_acc", "target_overfit_gap"]]
        .mean()
        .reset_index()
        if not success.empty
        else pd.DataFrame()
    )
    attack_summary = (
        success.groupby(["attack_method"])[["overall_acc", "auc", "execution_time"]]
        .mean()
        .reset_index()
        if not success.empty
        else pd.DataFrame()
    )
    seed_summary = (
        success.groupby(["seed"])[["overall_acc", "auc"]].agg(["mean", "std"]).reset_index()
        if not success.empty
        else pd.DataFrame()
    )

    better_pipeline = "无法判断"
    if not pipeline_summary.empty and len(pipeline_summary) >= 2:
        best_row = pipeline_summary.sort_values("overall_acc", ascending=False).iloc[0]
        better_pipeline = f"{best_row['pipeline']} 的平均 overall_acc 更高"

    easier_model = "无法判断"
    if not model_summary.empty:
        best_row = model_summary.sort_values("overall_acc", ascending=False).iloc[0]
        easier_model = f"{best_row['model_type']} 的平均攻击 overall_acc 更高"

    readme = f"""# MedicalAttack 成员推理实验

本目录由 `python experiments/run_full_membership_experiment.py` 自动生成，覆盖原始数据识别、baseline/optimized 两套预处理、50/50 统一划分、目标模型训练、三类成员推理攻击、结果统计、图表和 Markdown 报告。

## 数据集

{md_table(pd.DataFrame([d.__dict__ for d in datasets])[['name', 'path', 'source_type', 'rows', 'cols', 'label_column']])}

## 运行方式

```bash
python experiments/run_full_membership_experiment.py
```

本机执行时如果 `python` 不在 PATH，可使用：

```bash
D:\\Anaconda\\python.exe experiments\\run_full_membership_experiment.py
```

## 主要文件

- `实验总结果.csv` / `实验总结果.xlsx`: 单次实验完整记录。
- `结果均值方差统计.csv`: 按 pipeline、model_type、attack_method 聚合的 mean/std。
- `基线数据/results/baseline_results.csv`: baseline 单独结果。
- `我的优化数据、模型、及截图/results/optimized_results.csv`: optimized 单独结果。
- `实验对比分析.md`: 可直接用于论文和答辩的结果解释。
"""
    (OUTPUT_ROOT / "README.md").write_text(readme, encoding="utf-8")

    analysis = f"""# 实验对比分析

## 实验目的

本实验验证 MedicalAttack 在医疗表格数据上的成员推理风险：从原始数据出发，比较 baseline 预处理与按 `data/preprocess.py` 思路优化后的预处理，在决策树和随机森林目标模型上面对 RuleBased、ConfidenceBlackBox、Shadow 三类攻击时的差异。

## 数据处理流程对比

- baseline：删除缺失值与重复值；按 `target / cardio / Outcome / 最后一列` 自动识别标签；数值列 StandardScaler；类别列 one-hot。
- optimized：cardio 采用年龄天转年、核心连续特征 QuantileTransformer、离散特征 one-hot、`cardio -> target`；diabetes 对 8 个数值列 QuantileTransformer、`Outcome -> target`；其他数据使用通用 QuantileTransformer + one-hot。

## 为什么统一 50/50

成员推理攻击需要同时观察目标模型训练成员和非训练成员。统一 `test_size=0.5` 可以让成员/非成员数量天然接近，再用 `n=min(len(x_train), len(x_test))` 严格配平，避免攻击准确率被样本数量不一致影响。优化只体现在预处理与攻击特征，不体现在划分比例。

## 模型设置

- 决策树：`DecisionTreeClassifier(random_state=seed)`。
- 随机森林：`RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)`。
- 随机种子：{seeds}。

## 攻击设置

- RuleBased：ART `MembershipInferenceBlackBoxRuleBased`，预测正确则判为成员。
- ConfidenceBlackBox：baseline 使用 ART `MembershipInferenceBlackBox`；optimized 使用 max_prob、second_prob、margin、entropy 四个置信度特征训练轻量随机森林攻击器。
- Shadow：优先使用 ART `ShadowModels` 生成影子成员/非成员数据；失败时记录错误，不中断实验。

## 指标解释

- `member_acc`: 成员样本被正确识别为成员的比例。
- `nonmember_acc`: 非成员样本被正确识别为非成员的比例。
- `overall_acc`: 成员与非成员合并后的攻击准确率。
- `auc`: 优先使用连续分数计算；若攻击只返回 0/1，则使用 0/1 近似。
- `tpr_at_low_fpr`: 在 0.1% FPR 下的 TPR，反映低误报场景攻击强度。
- `target_overfit_gap`: 目标模型训练准确率减测试准确率，通常越大越容易泄露成员信息。

## 总体结果

成功记录数：{len(success)}；失败记录数：{len(failed)}。ART 版本：{ART_VERSION}。

### pipeline 平均结果

{md_table(pipeline_summary)}

结论：{better_pipeline}。

### 模型平均结果

{md_table(model_summary)}

结论：{easier_model}。

### 三种攻击方法对比

{md_table(attack_summary)}

## baseline vs optimized

真实结果见上表和 `结果均值方差统计.csv`。如果 optimized 的攻击指标下降，说明优化预处理减弱了目标模型置信度差异；如果上升，则说明变换后模型更容易产生训练/测试行为差距。本报告只依据本次运行结果判断，不补写未发生的数据。

## 决策树 vs 随机森林

决策树通常更容易出现训练集记忆和较大过拟合差距；随机森林通过集成降低方差，但在训练准确率接近 1.0 时仍可能泄露成员信息。本次实验以 `overall_acc`、`auc` 与 `target_overfit_gap` 的聚合结果为准。

## 10 次随机种子稳定性分析

{md_table(seed_summary)}

本次默认完成 10 个随机种子。未自动扩展到 20 次时，主要原因是 Shadow 与随机森林在全量 cardio 数据上计算成本较高；10 次已经可以给出均值和方差，用于论文展示稳定性。

## 三种攻击方法对比

RuleBased 是强基线，常随目标模型泛化差距变化；ConfidenceBlackBox 能利用概率分布细节，适合展示优化攻击；Shadow 更贴近经典成员推理设定，但对 ART 版本和模型克隆接口更敏感，失败记录不会影响其他两类攻击结论。

## 失败项

{md_table(failed[['pipeline', 'seed', 'dataset_name', 'model_type', 'attack_method', 'error_message']] if not failed.empty else pd.DataFrame())}

失败项若集中在 Shadow，仍不影响 baseline/optimized 和决策树/随机森林的主要对比，因为 RuleBased 与 ConfidenceBlackBox 均保留完整闭环。

## 结果意义

成员推理攻击准确率高于 0.5 表示攻击者比随机猜测更能区分训练成员和非成员。AUC 与低 FPR TPR 可进一步说明攻击在阈值变化和低误报约束下的有效性。目标模型过拟合差距是解释成员泄露风险的重要原因。

## 毕业论文/答辩可用表述

本实验从原始医疗数据出发，统一 50/50 数据划分和 10 个随机种子，对 baseline 与优化预处理流程进行了可复现实证比较。结果文件同时保留单次记录、均值方差和图表，失败攻击被显式记录为 failed，不会污染成功攻击的统计。整体流程证明 MedicalAttack 可以形成从数据处理、模型训练到成员推理风险评估的完整闭环。
"""
    (OUTPUT_ROOT / "实验对比分析.md").write_text(analysis, encoding="utf-8")

    checklist_items = [
        ("创建输出目录结构", True),
        ("优先识别原始数据", True),
        ("生成数据识别报告", (OUTPUT_ROOT / "数据识别报告.md").exists()),
        ("生成实验代码审查", (OUTPUT_ROOT / "实验代码审查.md").exists()),
        ("baseline 预处理并保存", (BASELINE_ROOT / "data").exists()),
        ("optimized 预处理并保存", (OPTIMIZED_ROOT / "data").exists()),
        ("统一 50/50 stratify 划分", True),
        ("训练决策树和随机森林", True),
        ("保存模型 pkl", any((BASELINE_ROOT / "models").glob("*.pkl")) and any((OPTIMIZED_ROOT / "models").glob("*.pkl"))),
        ("执行 RuleBased", "RuleBased" in set(df["attack_method"])),
        ("执行 ConfidenceBlackBox", "ConfidenceBlackBox" in set(df["attack_method"])),
        ("执行 Shadow 并记录状态", "Shadow" in set(df["attack_method"])),
        ("保存 baseline_results.csv", (BASELINE_ROOT / "results" / "baseline_results.csv").exists()),
        ("保存 optimized_results.csv", (OPTIMIZED_ROOT / "results" / "optimized_results.csv").exists()),
        ("保存 实验总结果.csv", (OUTPUT_ROOT / "实验总结果.csv").exists()),
        ("保存 实验总结果.xlsx", (OUTPUT_ROOT / "实验总结果.xlsx").exists()),
        ("保存 结果均值方差统计.csv", (OUTPUT_ROOT / "结果均值方差统计.csv").exists()),
        ("生成图表", any((BASELINE_ROOT / "figures").glob("*.png")) and any((OPTIMIZED_ROOT / "figures").glob("*.png"))),
        ("生成实验对比分析", (OUTPUT_ROOT / "实验对比分析.md").exists()),
    ]
    checklist = ["# 实验完成检查清单", ""]
    for item, done in checklist_items:
        checklist.append(f"- [{'x' if done else ' '}] {item}")
    checklist.append("")
    checklist.append(f"- 成功记录数：{len(success)}")
    checklist.append(f"- 失败记录数：{len(failed)}")
    (OUTPUT_ROOT / "实验完成检查清单.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")


def write_requirements() -> None:
    req = """numpy
pandas
scikit-learn
matplotlib
openpyxl
joblib
adversarial-robustness-toolbox
"""
    (PROJECT_ROOT / "requirements_experiment.txt").write_text(req, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedicalAttack membership inference experiments.")
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4,5,6,7,8,9",
        help="Comma separated seed list. Default: 0,1,2,3,4,5,6,7,8,9",
    )
    parser.add_argument(
        "--datasets",
        default="",
        help="Optional comma separated dataset names to include, e.g. cardio,diabetes.",
    )
    parser.add_argument(
        "--skip-shadow",
        action="store_true",
        help="Skip Shadow attack rows. Intended only for debugging; default runs Shadow.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args()
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    dataset_filter = {item.strip() for item in args.datasets.split(",") if item.strip()}

    ensure_dirs()
    write_requirements()
    datasets, data_report = discover_datasets()
    if dataset_filter:
        datasets = [dataset for dataset in datasets if dataset.name in dataset_filter]
    if not datasets:
        raise RuntimeError("过滤后没有可运行的数据集。")
    generate_review(data_report)

    all_results: list[dict[str, Any]] = []
    for dataset in datasets:
        raw_df = read_csv_auto(dataset.path)
        for seed in seeds:
            for pipeline in ["baseline", "optimized"]:
                for model_type in ["decision_tree", "random_forest"]:
                    print(
                        f"[RUN] dataset={dataset.name} seed={seed} "
                        f"pipeline={pipeline} model={model_type}",
                        flush=True,
                    )
                    rows = run_single_experiment(pipeline, dataset, seed, model_type, raw_df)
                    if args.skip_shadow:
                        rows = [row for row in rows if row["attack_method"] != "Shadow"]
                    all_results.extend(rows)
                    save_results(all_results)

    result_df = save_results(all_results)
    generate_figures(result_df)
    generate_reports(result_df, datasets, seeds)
    print(f"[DONE] Results written to {OUTPUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
