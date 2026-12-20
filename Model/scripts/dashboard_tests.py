"""P4와 VolleyLab에서 직접 촬영한 영상을 선택한 실험의 최적 모델로 평가한다."""

import hashlib
from pathlib import Path
from threading import Lock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO_DIR = ROOT / "data" / "test_videos"
KEYPOINT_DIR = ROOT / "data" / "test_keypoints"


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _key(path, video_stamp):
    version = (path.as_posix(), _stamp(path) if path.is_file() else None, video_stamp)
    return hashlib.sha256(repr(version).encode()).hexdigest()[:20]


def _prepare(video, path, video_stamp):
    # P1의 source 형식과 대조한다. 기존 키포인트가 최신이면 MediaPipe도 불러오지 않는다.
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if "source" in saved and saved["source"].item() == f"{video.name}|{video_stamp[0]}|0|None":
                return
    if __package__:
        from .p1_create_raw_keypoints import extract_3d_keypoints
    else:
        from p1_create_raw_keypoints import extract_3d_keypoints
    extract_3d_keypoints(video, path)


class TestEvaluator:
    def __init__(self):
        self._lock = Lock()
        self._cache = {}
        self._videos = {}
        self.keypoint_paths = set()

    def video_file(self, key):
        """마지막 평가에서 확인한 원본만 제공한다. 요청 값은 파일 경로로 사용하지 않는다."""
        try:
            video, stamp = self._videos[key]
            if video.resolve().is_relative_to(VIDEO_DIR.resolve()) and _stamp(video) == stamp:
                return video
        except (KeyError, TypeError, OSError):
            pass
        raise ValueError("테스트 영상이 변경되었거나 없습니다. 새로고침해 주세요.")

    def evaluate(self, experiment=8):
        with self._lock:
            return self._evaluate(experiment)

    def _evaluate(self, experiment):
        if __package__:
            from . import dashboard_inference as inference
        else:
            import dashboard_inference as inference

        model, classes, metadata = inference.load_model(experiment)
        model_key = (metadata["run_id"], metadata["checkpoint_sha256"])
        # 원본이 있는 경우 현재 MP4 목록만 평가해 삭제한 영상의 NPZ를 제외한다.
        paths = sorted(p for p in VIDEO_DIR.rglob("*") if p.suffix.lower() == ".mp4" and p.is_file())
        has_video = bool(paths)
        base = VIDEO_DIR if has_video else KEYPOINT_DIR
        if not has_video:
            paths = sorted(p for p in base.rglob("*.npz") if p.is_file())

        cache, originals, issues = {}, {}, []
        for source in paths:
            relative = source.relative_to(base)
            path = KEYPOINT_DIR / relative.with_suffix(".npz")
            actual = relative.parts[0]
            try:
                if actual not in classes:
                    raise ValueError("Spike, Toss, Receive 중 해당하는 폴더에 넣어 주세요.")
                if (not source.resolve().is_relative_to(base.resolve())
                        or not path.resolve().is_relative_to(KEYPOINT_DIR.resolve())):
                    raise ValueError("테스트 폴더 안의 파일만 사용할 수 있습니다.")
                stamp = _stamp(source) if has_video else None
                key = _key(path, stamp)
                # 원본 프레임 키는 모델과 무관하지만 예측값은 실행별로 구분해야 한다.
                result = self._cache.get((model_key, key))
                if result is None:
                    if has_video:
                        _prepare(source, path, stamp)
                        key = _key(path, stamp)
                    # 정답과 파일명은 모델의 예측이 끝난 뒤에만 붙인다.
                    result = inference.evaluate_video(path, model, classes)
                    result.update(key=key, path=path.relative_to(ROOT).as_posix(),
                                  name=relative.with_suffix("").relative_to(actual).as_posix(),
                                  actual=actual, has_video=has_video)
                if has_video:
                    originals[key] = (source, stamp)
                cache[model_key, key] = result
            except Exception as exc:
                # 잘못된 영상 하나가 다른 영상의 평가와 재생을 막지 않게 한다.
                issues.append(f"{relative.as_posix()} · {exc}")

        self._cache = cache
        self._videos = originals
        self.keypoint_paths = {v["path"] for v in cache.values()}
        videos = sorted(cache.values(), key=lambda v: (classes.index(v["actual"]), v["name"]))
        by_video = [(v["actual"], v["predicted"]) for v in videos]
        by_window = [(v["actual"], w["predicted"]) for v in videos for w in v["windows"]]
        return {
            **metadata,
            "classes": classes, "videos": videos, "issues": issues,
            "video_summary": inference.summarize(by_video, classes),
            "window_summary": inference.summarize(by_window, classes),
        }
