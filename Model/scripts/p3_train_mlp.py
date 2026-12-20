
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

if __package__:
    from . import p2_create_dataset as dataset
else:
    import p2_create_dataset as dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_7_ID = "20261220_204159_250509"
BATCH_SIZE = 16  # 실험 6·7
EXPERIMENT_8_BATCH_SIZE = 12
EPOCHS = 30
EXPERIMENT_6_LR = 0.001
LEARNING_RATE = 0.0005  # 실험 7은 실험 6에서 Adam 학습률만 절반으로 낮춘다.
DROPOUT_RATE = 0.3

# 실험 3: 학습 영상에서 실제 동작 없이 대기하거나 자리만 옮긴 범위를 직접 표시했다.
# (영상 이름, 원본 파일)별로 원본 프레임 번호를 0부터 세며 양 끝을 포함한다.
# 스윙·점프·착지·팔을 올리고 내리는 동작과 겹치는 구간은 남긴다.
PREPARATION_ONLY = {
    ("Spike_01", "1ScC315AuKo.mp4"): [
        (180, 239, "공을 들고 대기"),
        (405, 479, "착지를 마친 뒤 네트에서 물러남"),
    ],
    ("Spike_05", "81NJccN1nUY.mp4"): [(1500, 1559, "팔을 내린 채 대기")],
    ("Spike_09", "OMkOEMY70t0.mp4"): [(6240, 6269, "뒤로 자리 이동")],
    ("Toss_07", "JelzqjeO-Vg.mp4"): [(348, 377, "공을 허리 앞에 들고 대기")],
    ("Receive_05", "QLmDVM6JTEk.mp4"): [(135, 194, "손짓하며 자리로 복귀")],
    ("Receive_07", "h3wKYY-Wnyg.mp4"): [(2971, 3015, "팔을 내리고 걸어서 복귀")],
}


def select_training_windows(X, y, labels, training):
    """실험 3의 연속 30장 기준으로 제외할 시작점을 정한다. 관찰 범위를 늘려도 바꾸지 않는다."""
    if (training["sequence_length"] != 30 or training["stride"] != 15
            or X.shape != (len(y), 30, 99)
            or training["x_sha256"] != hashlib.sha256(X.tobytes()).hexdigest()):
        raise ValueError("학습 구간 정보가 맞지 않습니다. p2의 30프레임, 간격 15 설정을 확인하세요.")

    keep = np.ones(len(y), dtype=bool)
    excluded = []
    cursor = 0
    for video in training["videos"]:
        start, end = video["start"], video["end"]
        if (start != cursor or not start < end <= len(y)
                or not np.all(y[start:end] == labels[video["label"]])):
            raise ValueError("training.json의 영상 순서와 학습 라벨을 확인하세요.")
        cursor = end
        name = Path(video["path"]).stem
        ranges = PREPARATION_ONLY.get((name, video.get("source")))
        if not ranges:
            continue
        if len(video["frame_ranges"]) != end - start:
            raise ValueError(f"{name}의 원본 프레임과 학습 구간 수가 다릅니다.")
        for i, (first, last) in enumerate(video["frame_ranges"]):
            for left, right, reason in ranges:
                if left <= first and last <= right:
                    keep[start + i] = False
                    excluded.append({"video": name, "window": i + 1,
                                     "frames": [first, last], "reason": reason})
                    break

    if cursor != len(y) or not excluded or not keep.any():
        raise ValueError("실험 3의 학습 영상과 준비 구간 표시를 확인하세요.")
    selection = {
        "before": len(y), "after": int(keep.sum()), "excluded": excluded,
        "by_class": {
            name: {"before": int((y == label).sum()), "after": int(((y == label) & keep).sum())}
            for name, label in labels.items()
        },
    }
    return keep, selection


def resample_windows(X, manifest):
    """실험 6: 실험 4의 시작점을 유지하고 원본 시간 기준 최대 2초에서 30장을 뽑는다."""
    sampled = np.empty_like(X)
    cursor = 0
    for video in manifest["videos"]:
        start, end = video["start"], video["end"]
        path = ROOT / video["path"]
        motion, frames, fps = dataset.load_raw_keypoints(path, with_timing=True)
        # P2가 만든 30장 구간을 대조해 영상 순서와 시작점이 같은지 확인한다.
        original = np.asarray(dataset.create_sequences(motion), dtype=X.dtype)
        if start != cursor or not np.array_equal(original, X[start:end]):
            raise ValueError(f"{path.stem}의 원본 좌표와 P2의 구간이 일치하지 않습니다.")
        sampled[start:end] = dataset.create_timed_sequences(motion, frames, fps)
        cursor = end
    if cursor != len(X):
        raise ValueError("영상별 구간 수와 데이터셋 크기가 일치하지 않습니다.")
    return sampled


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3, dropout=DROPOUT_RATE,
                 normalize_heading=True, sampling_span=None, sampling_seconds=None):
        super().__init__()

        # 실험 2: 좌우 어깨와 골반의 MediaPipe 번호를 모델과 함께 저장한다.
        # 학습하는 가중치가 아니며, 이전 실험의 모델은 이 전처리를 사용하지 않는다.
        self.register_buffer("heading_landmarks",
                             torch.tensor([11, 12, 23, 24]) if normalize_heading else None)
        # 실험 4·5는 검출 프레임 수, 실험 6부터는 초 단위를 저장한다. 둘 다 학습 대상은 아니다.
        if sampling_span is not None and sampling_seconds is not None:
            raise ValueError("관찰 범위의 단위는 프레임 또는 초 중 하나만 지정하세요.")
        self.register_buffer("sampling_seconds",
                             torch.tensor(sampling_seconds) if sampling_seconds is not None else None)
        self.register_buffer("sampling_span",
                             torch.tensor(sampling_span) if sampling_span is not None else None)

        # 실험 1: 드롭아웃 추가(학습 중에만 각 은닉층의 ReLU 출력 일부를 무작위로 0으로 만든다.)
        # ReLU와 Dropout을 묶어 기존 체크포인트의 Linear 층 번호(1, 3, 5)를 유지한다.
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.Sequential(nn.ReLU(), nn.Dropout(p=dropout)),
            nn.Linear(128, 64),
            nn.Sequential(nn.ReLU(), nn.Dropout(p=dropout)),
            nn.Linear(64, num_classes)
        )

    def normalize_body_direction(self, x):
        """각 구간의 몸 방향을 수평으로 맞추고 구간 안에서 몸을 돌리는 움직임은 보존한다."""
        # p1에서 얻은 골반 중심의 월드 좌표. (배치, 30, 99) → (배치, 30, 33, 3)
        pose = x.reshape(x.shape[0], -1, 33, 3)
        left_shoulder, right_shoulder, left_hip, right_hip = (
            pose.index_select(2, self.heading_landmarks).unbind(dim=2)
        )

        # 오른쪽에서 왼쪽으로 향하는 두 벡터를 구간 전체에서 평균한다.
        shoulders = left_shoulder - right_shoulder
        hips = left_hip - right_hip
        side = ((shoulders + hips) / 2).mean(dim=1)
        dx, dz = side[:, 0], side[:, 2]
        angle = torch.atan2(dz, dx)
        # 방향을 정할 수 없는 구간은 원래 좌표를 유지한다.
        angle = torch.where(dx.square() + dz.square() > 1e-12, angle, 0.0)
        cos = angle.cos()[:, None, None]
        sin = angle.sin()[:, None, None]

        # 30프레임에 같은 각도를 적용해 좌우 축을 +X에 맞춘다. 높이(Y)는 유지한다.
        px, py, pz = pose.unbind(dim=-1)
        rotated = torch.stack((px * cos + pz * sin, py, pz * cos - px * sin), dim=-1)
        return rotated.reshape_as(x)

    def forward(self, x):
        if self.heading_landmarks is not None:
            x = self.normalize_body_direction(x)
        return self.network(x)


@torch.no_grad()
def align_initial_outputs(model, labels):
    """새 번호로 학습해도 각 동작의 무작위 초기값은 Baseline과 같게 맞춘다."""
    old_order = sorted(labels)  # Baseline에서는 폴더 이름순으로 번호를 부여했다.
    new_order = sorted(labels, key=labels.get)
    rows = [old_order.index(name) for name in new_order]
    output = model.network[-1]
    output.weight.copy_(output.weight[rows])
    output.bias.copy_(output.bias[rows])


def report_receive_views(experiment):
    """최적 에폭 선택이 끝난 뒤에만 Receive_01의 촬영 각도별 정답 수를 집계한다."""
    settings = experiment.info["settings"]
    if settings["sequence_length"] != 30 or settings["stride"] != 15:
        return
    for video in experiment.videos:
        if Path(video["path"]).stem != "Receive_01" or video["label"] != "Receive":
            continue
        start, end = video["start"], video["end"]
        if end - start != 43:
            return

        # 실험 3과 같은 시작점끼리 비교한다. 확장된 구간에는 다음 시점 장면이 섞일 수 있다.
        predicted = experiment.logits[start:end].argmax(dim=1)
        correct = predicted == experiment.info["labels"]["Receive"]
        views = {"사선": correct[:31], "화면 전환": correct[31:33], "정면": correct[33:]}
        summary = {}
        print(f"Receive_01 검증 결과 (실험 3 구간 시작점 기준, 최적 에폭 {experiment.best['epoch']})")
        for name, region in views.items():
            hits = int(region.sum())
            summary[name] = {"correct": hits, "total": len(region)}
            print(f"  {name}: {hits}/{len(region)} 구간 정답")
        experiment.info["receive_01_by_view"] = summary
        experiment.info["receive_01_view_basis"] = "experiment_3_window_starts"


def report_toss_windows(experiment):
    """최적 모델에서 두 실험 모두 틀렸던 Toss_08의 앞 5구간을 다시 확인한다."""
    for video in experiment.videos:
        if Path(video["path"]).stem != "Toss_08" or video["label"] != "Toss":
            continue
        logits = experiment.logits[video["start"]:video["end"]]
        predictions = logits.argmax(dim=1)
        correct = predictions == experiment.info["labels"]["Toss"]
        hits = int(correct[:5].sum())
        print(f"Toss_08 앞 5구간 정답 {hits}/5 | 전체 {int(correct.sum())}/{len(correct)}")
        experiment.info["toss_08_windows"] = {
            "first_five_correct": hits, "predictions": predictions.tolist(),
            "probabilities": logits.softmax(dim=1).tolist(),
        }


def find_reference(experiment, *, batch_comparison):
    """실험 8은 원본 실험 7과, 학습률 비교는 동일한 조건의 실험 6과 대조한다."""
    expected = experiment.info["settings"].copy()
    files = ("training.json", "validation.json")
    if batch_comparison:
        expected["batch_size"] = BATCH_SIZE
        paths = [experiment.runs / EXPERIMENT_7_ID / "metrics.json"]
        files += ("labels.json", "p2_create_dataset.py")
    else:
        expected["learning_rate"] = EXPERIMENT_6_LR
        paths = sorted(experiment.runs.glob("*/metrics.json"), reverse=True)
    for path in paths:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if batch_comparison and (previous["name"] != "실험 7" or previous["id"] != EXPERIMENT_7_ID):
                continue
            settings = previous["settings"].copy()
            settings.pop("reference_run_id", None)
            if (settings == expected and previous["split_id"] == experiment.info["split_id"]
                    and previous["labels"] == experiment.info["labels"]
                    and previous["best"] and len(previous["history"]) == expected["epochs"]
                    and all((path.parent / key).read_bytes() == experiment.files[key] for key in files)):
                return path.parent.name
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if batch_comparison:
        raise ValueError("원본 실험 7 기록을 찾지 못했거나 배치 크기 외에 설정 또는 데이터가 달라졌습니다.")
    return None


def main():
    if __package__:
        from .experiment_log import ExperimentLog
    else:
        from experiment_log import ExperimentLog

    parser = argparse.ArgumentParser(description="배구 동작 분류 모델 학습 및 실험 기록")
    parser.add_argument("--experiment", type=int, choices=(7, 8),
                        help="실험 8은 배치 12(기본), 실험 7은 배치 16")
    parser.add_argument("--name", help="실험 이름")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE,
                        help=f"실험 7·8은 {LEARNING_RATE:g}. 다른 학습률은 기존 배치 16 비교용")
    parser.add_argument("--model-name", help="기록에 표시할 모델 이름")
    args = parser.parse_args()
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate에는 0보다 큰 유한한 값을 입력하세요.")
    if args.experiment is not None and args.learning_rate != LEARNING_RATE:
        parser.error(f"실험 7·8의 학습률은 {LEARNING_RATE:g}로 고정됩니다.")
    # 기존 --learning-rate 비교 명령의 배치 16 동작도 유지한다.
    batch_comparison = args.experiment == 8 or (args.experiment is None and args.learning_rate == LEARNING_RATE)
    batch_size = EXPERIMENT_8_BATCH_SIZE if batch_comparison else BATCH_SIZE
    compare_lr = args.learning_rate != EXPERIMENT_6_LR
    if args.name is None:
        if batch_comparison:
            args.name = "실험 8"
        elif not compare_lr:
            args.name = "실험 6"
        elif args.learning_rate == LEARNING_RATE:
            args.name = "실험 7"
        else:
            args.name = f"학습률 비교 {args.learning_rate:g}"
    if args.model_name is None:
        if batch_comparison:
            args.model_name = f"실험 7 MLP + 배치 크기 {BATCH_SIZE} → {batch_size}"
        elif compare_lr:
            args.model_name = f"실험 6 MLP + 학습률 {args.learning_rate:g}"
        else:
            args.model_name = f"실험 4 MLP + FPS 기준 최대 {dataset.SAMPLING_SECONDS:g}초에서 {dataset.SEQ_LENGTH}장"

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    labels = json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8"))
    print(f"{args.name} · {args.model_name} | 클래스 {labels}")
    print(f"학습률 {args.learning_rate:g} | 배치 {batch_size} | {EPOCHS}에폭 | 드롭아웃 {DROPOUT_RATE}")
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # 실험 4의 설정과 동일하게 구간마다 같은 비중으로 학습한다. 관찰 범위만 FPS에 맞춘다.
    training_path = DATA_DIR / "training.json"
    if not training_path.is_file():
        raise FileNotFoundError("training.json이 없습니다. p2_create_dataset.py를 먼저 실행하세요.")
    training_bytes = training_path.read_bytes()
    training = json.loads(training_bytes)
    validation = json.loads((DATA_DIR / "validation.json").read_text(encoding="utf-8"))
    if (X_val.shape != (120, 30, 99) or y_val.shape != (120,)
            or any(training[k] != validation[k] for k in ("split_id", "sequence_length", "stride"))):
        raise ValueError("실험 3과 동일한 분할과 검증 120구간이 필요합니다.")
    keep, selection = select_training_windows(X_train, y_train, labels, training)
    if selection["before"] != 290 or selection["after"] != 273:
        raise ValueError("실험 3의 학습 구간 290개와 제외 구간 17개를 확인하세요.")
    X_train = resample_windows(X_train, training)[keep]
    y_train = y_train[keep]
    X_val = resample_windows(X_val, validation)
    print(f"각 시작점에서 FPS 기준 최대 {dataset.SAMPLING_SECONDS:g}초 중 {dataset.SEQ_LENGTH}장 균등 추출 "
          f"(이동 간격 {dataset.STRIDE}프레임)")
    print(f"학습 {selection['before']} → {selection['after']}구간 "
          f"(준비 구간 {len(selection['excluded'])}개 제외) | 검증 {len(y_val)}구간 유지")
    for name, counts in selection["by_class"].items():
        print(f"  {name}: {counts['before']} → {counts['after']}구간")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size
    )

    # Create MLP model
    model = ActionMLP(num_classes=len(labels), sampling_seconds=dataset.SAMPLING_SECONDS)
    align_initial_outputs(model, labels)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    experiment = ExperimentLog(ROOT, args.name, args.model_name, y_val, {
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "dropout": DROPOUT_RATE,
        "heading_normalization": "shoulders_hips_mean_yaw_per_window",
        "training_selection": selection,
        "sampling_seconds": dataset.SAMPLING_SECONDS,
        "sampling_method": "uniform_time_nearest",
        "epochs": EPOCHS,
        "sequence_length": X_val.shape[1],
        "optimizer": type(optimizer).__name__,
        "loss": type(criterion).__name__,
        "architecture": str(model),
        "seed": torch.initial_seed(),
    })
    experiment.files["training.json"] = training_bytes
    experiment.files["p2_create_dataset.py"] = Path(dataset.__file__).read_bytes()
    if batch_comparison:
        experiment.info["experiment_number"] = 8
        experiment.info["selection_note"] = "배치 크기 선택에 기존 테스트 영상 9개의 결과를 참고했습니다."
    reference = (find_reference(experiment, batch_comparison=batch_comparison)
                 if compare_lr else "20261220_154845_855753")
    if reference is not None:
        experiment.info["settings"]["reference_run_id"] = reference
    else:
        print(f"같은 조건의 학습률 {EXPERIMENT_6_LR:g} 기록이 없어 학습률 기준 비교를 생략합니다.")
    best_val_acc = -1.0
    shuffle_state = torch.get_rng_state()

    for epoch in range(EPOCHS):
        # CPU에서 Dropout이 쓰는 난수와 배치를 섞는 난수를 분리한다.
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(shuffle_state)
            train_batches = list(train_loader)
            val_batches = list(val_loader)
            shuffle_state = torch.get_rng_state()

        # Training(학습)
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_batches:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation(검증)
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_logits = []

        with torch.no_grad():
            for X, y in val_batches:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                val_logits.append(logits.cpu())
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        experiment.history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss, "val_loss": val_loss,
            "train_acc": train_acc, "val_acc": val_acc,
        })
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            # 실험 8은 실행 폴더에만 저장해 실험 7의 기존 체크포인트를 보존한다.
            if not batch_comparison:
                torch.save(model.state_dict(), MODEL_DIR / "best_mlp.pth")
            experiment.record_best(model, val_logits)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    report_receive_views(experiment)
    report_toss_windows(experiment)
    print("실험 기록:", experiment.save())


if __name__ == "__main__":
    main()
