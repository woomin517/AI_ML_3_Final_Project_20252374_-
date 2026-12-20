"""P4와 VolleyLab이 같은 모델로 영상·구간·시점 단위의 예측을 계산한다."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import p2_create_dataset as dataset
    from .p3_train_mlp import ActionMLP, EXPERIMENT_7_ID, EXPERIMENT_8_BATCH_SIZE
else:
    import p2_create_dataset as dataset
    from p3_train_mlp import ActionMLP, EXPERIMENT_7_ID, EXPERIMENT_8_BATCH_SIZE


ROOT = Path(__file__).resolve().parents[1]
FINAL_ID = EXPERIMENT_7_ID
FINAL_SHA = "14ac12415fef70720f5ee467c0bfdd256f47a795412b610580ce885b1b568dcd"


def _checkpoint(experiment):
    """목록 표시 여부와 무관하게 실험 7 원본 또는 완료된 실험 8의 최신 실행을 찾는다."""
    if type(experiment) is not int or experiment not in (7, 8):
        raise ValueError("테스트할 실험은 7 또는 8로 선택하세요.")
    runs = ROOT / "results" / "runs"
    base = runs / FINAL_ID
    reference = json.loads((base / "metrics.json").read_text(encoding="utf-8"))
    if experiment == 7:
        return reference, FINAL_SHA, [base / "best_mlp.pth", ROOT / "checkpoints" / "best_mlp.pth"]

    expected = {**reference["settings"], "batch_size": EXPERIMENT_8_BATCH_SIZE,
                "reference_run_id": FINAL_ID}
    for path in sorted(runs.glob("*/metrics.json"), reverse=True):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            if (run.get("experiment_number") == 8 and run["id"] == path.parent.name
                    and run["settings"] == expected and run["labels"] == reference["labels"]
                    and run["split_id"] == reference["split_id"]
                    and len(run["history"]) == expected["epochs"]
                    and run["best_epoch"] == run["best"]["epoch"]):
                return run, run["checkpoint_sha256"], [path.parent / "best_mlp.pth"]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    raise ValueError("완료된 실험 8 기록이 없습니다. p3_train_mlp.py를 먼저 실행해 주세요.")


def load_model(experiment=8):
    report, digest, paths = _checkpoint(experiment)
    for path in paths:
        if path.is_file():
            data = path.read_bytes()
            if sha256(data).hexdigest() == digest:
                break
    else:
        raise ValueError(f"실험 {experiment} 모델의 가중치 파일이 없거나 변경됐습니다.")
    label_path = ROOT / "data" / "dataset" / "labels.json"
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    if labels != dataset.CLASS_LABELS or labels != report["labels"]:
        raise ValueError("모델과 데이터셋의 동작 라벨 순서가 다릅니다.")
    settings = report["settings"]
    if (settings["stride"], settings["sequence_length"]) != (dataset.STRIDE, dataset.SEQ_LENGTH):
        raise ValueError("모델과 데이터셋의 구간 간격 또는 입력 장수가 다릅니다.")
    model = ActionMLP(num_classes=len(labels), sampling_seconds=dataset.SAMPLING_SECONDS)
    model.load_state_dict(torch.load(BytesIO(data), map_location="cpu", weights_only=True))
    if model.sampling_seconds.item() != dataset.SAMPLING_SECONDS:
        raise ValueError("모델과 데이터셋의 관찰 시간이 다릅니다.")
    metadata = dict(experiment=f"실험 {experiment}", run_name=report["name"],
                    run_id=report["id"], best_epoch=report["best_epoch"],
                    checkpoint_sha256=digest, settings=settings, selection_note=report.get("selection_note"))
    return model.eval(), sorted(labels, key=labels.get), metadata


def _probabilities(motion, indices, model):
    # 긴 영상의 시점별 추론에서도 한 번에 복사하는 관절 좌표의 양을 제한한다.
    batches = []
    for start in range(0, len(indices), 256):
        x = motion[np.stack(indices[start:start + 256])].reshape(-1, dataset.SEQ_LENGTH, 99)
        batches.append(model(torch.as_tensor(x, dtype=torch.float32)).softmax(dim=1))
    probabilities = torch.cat(batches)
    if not torch.isfinite(probabilities).all():
        raise ValueError("영상의 예측 확률에 유효하지 않은 값이 있습니다.")
    return probabilities


def _timeline(motion, frames, fps, model):
    """해당 시점까지 관측한 좌표로만 예측한다. 영상·구간 점수에는 포함하지 않는다."""
    seconds = model.sampling_seconds.item()
    indices, points = [], []
    for i, frame in enumerate(frames):
        point = dict(frame=int(frame), first_frame=None, raw=None, mean=None)
        points.append(point)
        # (현재 - 2초, 현재] 구간에서 P2와 같은 방식으로 30장을 고른다.
        start = np.searchsorted(frames, frame - fps * seconds, side="right")
        if i + 1 - start >= dataset.SEQ_LENGTH:
            clip = frames[start:i + 1]
            indices.append(start + next(dataset.time_window_indices(clip, fps, seconds)))
            point["first_frame"] = int(frames[start])
    if not indices:
        return points
    predictions = iter(_probabilities(motion, indices, model).double().numpy())
    history = []
    for point in points:
        if point["first_frame"] is None:
            history.clear()
            continue
        frame, raw = point["frame"], next(predictions)
        history.append((frame, raw))
        history = [(t, p) for t, p in history if t > frame - 0.5 * fps]
        point.update(raw=raw.tolist(), mean=np.mean([p for _, p in history], axis=0).tolist())
    return points


def evaluate_video(path, model, classes):
    motion, frames, fps = dataset.load_raw_keypoints(path, with_timing=True)
    return evaluate_motion(motion, frames, fps, model, classes)


@torch.inference_mode()
def evaluate_motion(motion, frames, fps, model, classes):
    if motion.shape != (len(frames), 33, 3) or not np.isfinite(motion).all():
        raise ValueError("프레임마다 유효한 33개 관절 좌표가 필요합니다.")
    indices = list(dataset.time_window_indices(frames, fps, model.sampling_seconds.item()))
    if not indices:
        raise ValueError(f"관절을 검출한 프레임이 {dataset.SEQ_LENGTH}장 미만입니다.")
    probs = _probabilities(motion, indices, model)

    def prediction(values):
        return dict(predicted=classes[values.argmax().item()],
                    probabilities=dict(zip(classes, values.tolist())))

    windows = []
    for i, (idx, probabilities) in enumerate(zip(indices, probs), 1):
        sampled = frames[idx].astype(int).tolist()
        windows.append(dict(index=i, first_frame=sampled[0], last_frame=sampled[-1],
                            start_sec=sampled[0] / fps, end_sec=sampled[-1] / fps,
                            sampled_frames=sampled, **prediction(probabilities)))
    # P4와 동일하게 구간별 softmax 확률을 동작별로 평균한다.
    return dict(fps=fps, detected_frames=len(motion), windows=windows,
                points=_timeline(motion, frames, fps, model), **prediction(probs.mean(dim=0)))


def summarize(pairs, classes):
    if not pairs:
        return None
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, predicted in pairs:
        matrix[classes.index(actual), classes.index(predicted)] += 1
    correct, total = int(matrix.trace()), len(pairs)
    return dict(correct=correct, total=total, accuracy=correct / total, confusion_matrix=matrix.tolist())
