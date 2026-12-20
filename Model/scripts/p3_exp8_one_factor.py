"""실험 7에서 배치 크기 또는 드롭아웃 하나만 바꾸는 탐색. 기존 모델은 수정하지 않는다."""

import contextlib
import csv
import hashlib
import json
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import p3_train_mlp as train, experiment_log as log, dashboard_inference as inference
else:
    import p3_train_mlp as train
    import experiment_log as log
    import dashboard_inference as inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "runs" / inference.FINAL_ID
CONDITIONS = {
    "control": (16, 0.3),
    **{f"B{b:02d}": (b, 0.3) for b in (4, 8, 12, 24, 32, 48, 64)},
    **{f"D{d:02d}": (16, d / 100) for d in (0, 10, 20, 25, 35, 40, 50, 60)},
}
RULE = ("각 조건에서 검증 정확도가 최고인 첫 에폭을 저장한 뒤 전체 조건에 같은 9개 영상을 평가한다. "
        "영상 오분류가 있는 후보 중 검증 정확도가 높고, 동률일 때 검증 손실이 낮은 순으로 사례를 고른다. "
        "이 9개 영상은 사례 선택에 사용했으므로 독립적인 성능 평가가 아니다.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_baseline():
    # 현재 P3는 실험 8도 지원한다. 실험 7 재현 여부는 아래 설정과 control의 가중치로 확인한다.
    reference = read(BASE / "metrics.json")
    assert reference["name"] == "실험 7" and reference["id"] == BASE.name
    assert digest(BASE / "p2_create_dataset.py") == digest(Path(train.dataset.__file__))
    for name in ("labels.json", "validation.json", "training.json"):
        assert digest(BASE / name) == digest(train.DATA_DIR / name)
    assert digest(BASE / "best_mlp.pth") == inference.FINAL_SHA
    keys = ("learning_rate", "batch_size", "dropout", "epochs")
    defaults = (train.LEARNING_RATE, train.BATCH_SIZE, train.DROPOUT_RATE, train.EPOCHS)
    assert defaults == tuple(reference["settings"][k] for k in keys) == (0.0005, 16, 0.3, 30)


def fit(folder, code, batch, dropout):
    """실험 7의 main을 그대로 실행하되 저장 경로와 이번 조건만 별도 지정한다."""
    assert (batch != 16) + (dropout != 0.3) == int(code != "control")
    name = "실험 7 재현" if code == "control" else "실험 8 탐색 " + code
    model_name = f"MLP · 배치 {batch} · 드롭아웃 {dropout:g}"
    folder.mkdir()

    class StudyLog(log.ExperimentLog):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.runs = folder / "runs"
            self.info.update(condition=code, reference_id=BASE.name)
            self.files[Path(__file__).name] = Path(__file__).read_bytes()

    # ActionMLP의 기본 인자는 모듈을 불러올 때 정해지므로 실제 생성자에도 값을 전달한다.
    factory = partial(train.ActionMLP, dropout=dropout)
    args = ["p3_train_mlp.py", "--experiment", "7", "--name", name, "--model-name", model_name]
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", args))
        stack.enter_context(patch.object(log, "ExperimentLog", StudyLog))
        stack.enter_context(patch.object(train, "MODEL_DIR", folder))
        stack.enter_context(patch.object(train, "ActionMLP", factory))
        stack.enter_context(patch.object(train, "BATCH_SIZE", batch))
        stack.enter_context(patch.object(train, "DROPOUT_RATE", dropout))
        stack.enter_context(contextlib.redirect_stdout(stack.enter_context(
            (folder / "training.log").open("w", encoding="utf-8"))))
        train.main()
    run, = (folder / "runs").glob("*/metrics.json")
    m = read(run)
    ref = read(BASE / "metrics.json")
    settings = m["settings"]
    for k, v in ref["settings"].items():
        if k not in ("reference_run_id", "batch_size", "dropout", "architecture"):
            assert settings[k] == v, k
    assert settings["batch_size"] == batch and settings["dropout"] == dropout
    assert settings["architecture"] == ref["settings"]["architecture"].replace(
        "Dropout(p=0.3,", f"Dropout(p={dropout},")
    assert m["split_id"] == ref["split_id"] and len(m["history"]) == 30
    assert m["best"] == max(m["history"], key=lambda h: h["val_acc"])
    sha = digest(folder / "best_mlp.pth")
    assert sha == digest(run.parent / "best_mlp.pth")
    if code == "control":
        assert sha == inference.FINAL_SHA and m["best_epoch"] == ref["best_epoch"]
    row = dict(condition=code, batch_size=batch, dropout=dropout, learning_rate=settings["learning_rate"],
               best_epoch=m["best_epoch"], val_accuracy=m["best"]["val_acc"],
               val_loss=m["best"]["val_loss"], sha256=sha, run_id=m["id"])
    save(folder / "condition.json", row)
    print(f"{code} · epoch {row['best_epoch']} · val {row['val_accuracy']:.2%}", flush=True)
    return row


def test_inputs():
    mp4_dir = ROOT / "data/test_videos"
    items = []
    for video in sorted(mp4_dir.rglob("*.mp4")):
        rel = video.relative_to(mp4_dir)
        npz = ROOT / "data/test_keypoints" / rel.with_suffix(".npz")
        with np.load(npz, allow_pickle=False) as data:
            assert data["source"].item() == f"{video.name}|{video.stat().st_mtime_ns}|0|None"
        items.append((npz, rel.parts[0]))
    assert len(items) == 9
    return items


def evaluate(folder, row, items):
    model = train.ActionMLP(dropout=row["dropout"], sampling_seconds=train.dataset.SAMPLING_SECONDS)
    path = folder / "best_mlp.pth"
    assert digest(path) == row["sha256"]
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    labels = train.dataset.CLASS_LABELS
    classes = sorted(labels, key=labels.get)
    videos = []
    for npz, label in items:
        v = inference.evaluate_video(npz, model, classes)
        v.pop("points")
        videos.append(dict(name=npz.stem, actual=label, **v))
    whole = inference.summarize([(v["actual"], v["predicted"]) for v in videos], classes)
    windows = inference.summarize([(v["actual"], w["predicted"]) for v in videos
                                   for w in v["windows"]], classes)
    assert whole["total"] == 9 and windows["total"] == 27
    errors = [f"{v['name']} ({v['actual']} → {v['predicted']})" for v in videos
              if v["predicted"] != v["actual"]]
    row.update(video_correct=whole["correct"], window_correct=windows["correct"], errors=errors)
    save(folder / "predictions.json", dict(**row, classes=classes, video_summary=whole,
                                          window_summary=windows, videos=videos))
    print(row["condition"], whole["correct"], "/9", *errors, flush=True)


def main():
    check_baseline()
    original = digest(train.MODEL_DIR / "best_mlp.pth")
    study = ROOT / "results/exp8_one_factor" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    study.mkdir(parents=True)
    print(study, flush=True)
    save(study / "plan.json", dict(reference=BASE.name, learning_rate=0.0005, epochs=30,
        seed=42, optimizer="Adam", conditions_batch_dropout=CONDITIONS, selection_rule=RULE,
        torch_version=torch.__version__, threads=torch.get_num_threads(), python=sys.version))
    rows = [fit(study / c, c, *values) for c, values in CONDITIONS.items()]
    assert digest(train.MODEL_DIR / "best_mlp.pth") == original
    items = test_inputs()
    save(study / "test_inputs.json", {f.relative_to(ROOT).as_posix(): digest(f) for f, _ in items})
    for row in rows:
        evaluate(study / row["condition"], row, items)
    assert rows[0]["video_correct"] == 9 and rows[0]["window_correct"] == 27
    cases = [r for r in rows[1:] if r["errors"]]
    cases.sort(key=lambda r: (-r["val_accuracy"], r["val_loss"], r["condition"]))
    save(study / "summary.json", dict(selection_rule=RULE, selected=cases[0] if cases else None, results=rows))
    with (study / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["조건", "배치 크기", "드롭아웃", "학습률", "최적 에폭", "검증 정확도(%)",
                         "검증 손실", "영상 정답 수(9개)", "구간 정답 수(27개)", "오분류 영상", "실행 ID"])
        for r in rows:
            writer.writerow([r["condition"], r["batch_size"], r["dropout"], r["learning_rate"],
                             r["best_epoch"], round(100*r["val_accuracy"], 4), round(r["val_loss"], 7),
                             r["video_correct"], r["window_correct"], ", ".join(r["errors"]), r["run_id"]])
    print("오분류가 있는 조건 수", len(cases), "선정", cases[0] if cases else None)


if __name__ == "__main__":
    main()
