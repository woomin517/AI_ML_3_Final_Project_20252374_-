
from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
SAMPLING_SPAN = 60  # 실험 4에서 한 구간이 볼 수 있는 최대 검출 프레임 수
SAMPLING_SECONDS = 2.0  # 실험 6: 영상의 원본 시간 기준
VAL_RATIO = 0.2
SEED = 42
CLASS_LABELS = {"Spike": 0, "Toss": 1, "Receive": 2}

def load_raw_keypoints(path, *, with_timing=False):
    """실험 6에서는 좌표와 같은 순서의 원본 프레임 번호와 FPS도 반환한다."""
    if with_timing and path.suffix != ".npz":
        raise ValueError(f"{path.name}: 시간 기준 추출에는 원본 프레임 번호와 FPS가 있는 P1 NPZ가 필요합니다.")
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        with np.load(path, allow_pickle=False) as archive:
            data = archive["data"]
            if with_timing:
                if "fps" not in archive:
                    raise ValueError(f"{path.name}: 원본 FPS가 없습니다. P1의 추출 결과를 확인하세요.")
                fps = float(archive["fps"].item())
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f"{path.name}: 원본 FPS가 올바르지 않습니다.")

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq, frames = [], []
        for frame, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)
            frames.append(frame)

        if with_timing:
            return np.asarray(pts_seq), np.asarray(frames), fps
        return np.array(pts_seq)


def time_window_indices(frames, fps, seconds=SAMPLING_SECONDS):
    """기존 시작점마다 [시작, 시작 + seconds) 안의 실제 관측치 30장을 고른다."""
    frames = np.asarray(frames, dtype=np.float64)
    if (frames.ndim != 1 or not np.isfinite(frames).all()
            or np.any(np.diff(frames) <= 0)):
        raise ValueError("원본 프레임 번호는 시간순으로 증가해야 합니다.")
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("FPS와 관찰 시간은 양수여야 합니다.")

    # 시작점은 P2와 동일하게 검출된 15장씩 이동한다. 누락된 시간은 건너뛰지 않는다.
    for start in range(0, len(frames) - SEQ_LENGTH + 1, STRIDE):
        stop = np.searchsorted(frames, frames[start] + fps * seconds, side="left")
        clip = frames[start:stop]
        if len(clip) < SEQ_LENGTH:
            raise ValueError(
                f"원본 {frames[start]:g}프레임부터 {seconds:g}초 안에 검출된 장면이 "
                f"{len(clip)}장입니다. 서로 다른 {SEQ_LENGTH}장이 필요합니다."
            )

        # 영상 끝에서는 남아 있는 시간만 쓴다. 검출 누락 시 가장 가까운 시각을 찾되
        # 이미 뽑은 장면은 다시 쓰지 않고, 뒤에 뽑아야 할 장수도 확보한다.
        targets = np.linspace(clip[0], clip[-1], SEQ_LENGTH)
        right = np.searchsorted(clip, targets)
        left = np.maximum(right - 1, 0)
        nearest = np.where(targets - clip[left] <= clip[right] - targets, left, right)
        for i in range(1, SEQ_LENGTH):
            first_unused = nearest[i - 1] + 1
            last_available = len(clip) - (SEQ_LENGTH - i)
            nearest[i] = min(max(nearest[i], first_unused), last_available)
        yield start + nearest


def create_timed_sequences(motion, frames, fps, seconds=SAMPLING_SECONDS):
    """P3 학습·검증과 P4 예측에서 동일한 시간 기준 추출을 사용한다."""
    if motion.shape != (len(frames), 33, 3) or not np.isfinite(motion).all():
        raise ValueError("원본 프레임 번호와 관절 좌표가 일치하지 않습니다.")
    return [motion[idx].reshape(SEQ_LENGTH, 99)
            for idx in time_window_indices(frames, fps, seconds)]


def create_sequences(motion, sampling_span=SEQ_LENGTH):
    """영상 하나에서 15장씩 이동하며, 각 관찰 범위의 양 끝을 포함해 30장을 뽑는다."""
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    if sampling_span < SEQ_LENGTH:
        raise ValueError("관찰 범위는 입력 프레임 수 이상이어야 합니다.")

    sequences = []

    # 시작점은 실험 3처럼 30장 이상 남은 곳까지 사용한다.
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        # 영상 끝에서는 남은 프레임만 사용한다. 다음 영상과 연결하거나 끝을 복제하지 않는다.
        clip = motion[start:start + sampling_span]
        if len(clip) > SEQ_LENGTH:
            indices = np.linspace(0, len(clip) - 1, SEQ_LENGTH).round().astype(int)
            clip = clip[indices]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Baseline과 같은 순서로 난수를 사용해야 학습·검증 영상이 그대로 유지된다.
    # 폴더를 읽는 순서와 모델이 사용하는 클래스 번호는 따로 정한다.
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = CLASS_LABELS
    if {p.name for p in class_dirs} != set(labels):
        raise RuntimeError(f"{INPUT_DIR}의 클래스 폴더를 확인하세요. 필요한 폴더는 {list(labels)}입니다.")

    X_train, y_train = [], []
    X_val, y_val = [], []
    split_files = {"train": [], "val": []}
    training_videos = []
    validation_videos = []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted([*class_dir.glob("*.npz"), *class_dir.glob("*.npy")])

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                # 윈도우 길이와 관계없이 영상의 분할과 순서만 비교한다.
                split_files[split].append(path.relative_to(INPUT_DIR).as_posix())
                motion = load_raw_keypoints(path)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                # P2에는 실험 3의 연속 30장과 제외 기준을 유지한다. 실험 4의 추출은 P3에서 한다.
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                offset = len(X_train) if split == "train" else len(X_val)
                video = {
                    "path": path.relative_to(ROOT).as_posix(),
                    "label": class_dir.name,
                    "start": offset,
                    "end": offset + len(sequences),
                }
                if split == "train":
                    # 검출이 누락된 프레임이 있어도 구간의 원본 영상 위치를 찾을 수 있게 한다.
                    # 좌표를 자르거나 이어 붙이지 않고 모든 학습 구간을 그대로 저장한다.
                    if path.suffix == ".npz":
                        with np.load(path) as keypoints:
                            frames = np.unique(keypoints["data"][:, 0]).astype(int)
                            if "source" in keypoints.files:
                                video["source"] = str(keypoints["source"].item()).split("|")[0]
                        video["frame_ranges"] = [
                            [int(frames[i]), int(frames[i + SEQ_LENGTH - 1])]
                            for i in range(0, len(frames) - SEQ_LENGTH + 1, STRIDE)
                        ]
                    training_videos.append(video)
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    # X_val[start:end]가 이 영상에서 나온 모든 구간이다.
                    if path.suffix == ".npz":
                        with np.load(path) as keypoints:
                            if "fps" in keypoints.files:
                                fps = float(keypoints["fps"].item())
                                if np.isfinite(fps) and fps > 0:
                                    video["fps"] = fps
                    validation_videos.append(video)
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    split_bytes = json.dumps(split_files, ensure_ascii=False).encode("utf-8")
    validation = {
        "split_id": hashlib.sha256(split_bytes).hexdigest(),
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE,
        "videos": validation_videos,
    }
    with open(OUTPUT_DIR / "validation.json", "w", encoding="utf-8") as f:
        json.dump(validation, f, indent=2, ensure_ascii=False)

    training = {
        "split_id": validation["split_id"],
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE,
        "x_sha256": hashlib.sha256(X_train.tobytes()).hexdigest(),
        "videos": training_videos,
    }
    with open(OUTPUT_DIR / "training.json", "w", encoding="utf-8") as f:
        json.dump(training, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
