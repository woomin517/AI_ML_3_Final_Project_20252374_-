"""배구 영상에서 BlazePose 3D 관절 좌표를 추출한다.

python scripts/p1_create_raw_keypoints.py                 # 유튜브와 직접 촬영한 영상 모두
python scripts/p1_create_raw_keypoints.py --mode youtube  # 학습 · 검증용
python scripts/p1_create_raw_keypoints.py --mode test     # 직접 촬영한 MP4만 (전체 구간)
"""

import argparse
import math
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import mediapipe as mp
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
RAW_VIDEO_DIR = DATA / "raw_videos"
RAW_KEYPOINT_DIR = DATA / "raw_keypoints"
TEST_VIDEO_DIR = DATA / "test_videos"
RAW_TEST_DIR = DATA / "test_keypoints"
MIN_FRAMES = 30  # p2와 p4의 SEQ_LENGTH

# (유튜브 동영상 ID, 시작 초, 종료 초). 시작 시점은 포함하고 종료 시점은 제외한다.
YOUTUBE_CLIPS = {
    "Spike": [
        ("1ScC315AuKo", 3, 8),  # Spike_01
        ("MLeltcJeqSY", 7, 11),  # Spike_02
        ("kqT-UZPLa7U", 14, 18),  # Spike_03
        ("hCJMNSr9nX8", 6, 11),  # Spike_04
        ("81NJccN1nUY", 22, 26),  # Spike_05
        ("LAEflmx3JhQ", 4, 10),  # Spike_06
        ("nrkN1GORr0E", 5, 9),  # Spike_07
        ("DEzI8jJtIhQ", 0, 5),  # Spike_08
        ("OMkOEMY70t0", 95, 105),  # Spike_09
    ],
    "Toss": [
        ("zNQoioDCSV0", 0, 12),  # Toss_01
        ("jb7N3O5tfew", 39, 48),  # Toss_02
        ("VW-EgXZhMTk", 60, 65),  # Toss_03
        ("LEQn2Rk6qr0", 4, 7),  # Toss_04
        ("TyYK7oWM93w", 0, 8),  # Toss_05
        ("RY2Y4J3VLs8", 5, 11),  # Toss_06
        ("JelzqjeO-Vg", 8, 18),  # Toss_07
        ("yJKNdxfuO1U", 2, 8),  # Toss_08
        ("43_cAd3__-Y", 0, 2.5),  # Toss_09
    ],
    "Receive": [
        ("VDBK49TZ8l8", 67, 78),  # Receive_01
        ("1Fve0j-JIwA", 17, 28),  # Receive_02
        ("ElP6yHz994c", 20, 31),  # Receive_03
        ("5Vlbo0Bf7vc", 104, 116),  # Receive_04
        ("QLmDVM6JTEk", 2, 10),  # Receive_05
        ("siDVtYyRG_M", 7, 10.5),  # Receive_06
        ("h3wKYY-Wnyg", 95, 101),  # Receive_07
        ("NrP1TB7bzSQ", 132, 137),  # Receive_08
        ("1ziHHB2tvBY", 52, 60),  # Receive_09
    ],
}


def download_youtube(video_id):
    """동영상 제목 대신 고유 ID로 저장하고, 이미 받은 원본은 재사용한다."""
    path = RAW_VIDEO_DIR / f"{video_id}.mp4"
    if path.is_file() and path.stat().st_size:
        return path

    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            download_mp4(video_id, path)
            return path
        except (ConnectionError, TimeoutError, IncompleteRead):
            if attempt == 2:
                raise
            print(f"  연결 중단, 다운로드 재시도 {attempt + 1}/2", flush=True)


def download_mp4(video_id, path):
    from pytubefix import YouTube

    yt = YouTube(f"https://www.youtube.com/watch?v={video_id}")
    streams = yt.streams.filter(type="video", file_extension="mp4")
    # 관절 검출에는 오디오가 필요 없다.
    stream = (
        streams.filter(res="720p").first()
        or streams.filter(res="480p").first()
        or streams.filter(res="360p").first()
        or streams.first()
    )
    if stream is None:
        raise RuntimeError("사용 가능한 MP4 영상이 없습니다.")

    # 다운로드 도중 중단된 파일을 다음 실행에서 원본으로 읽지 않도록 한다.
    with TemporaryDirectory(dir=path.parent) as tmp:
        downloaded = stream.download(
            output_path=tmp, filename=path.name, timeout=30, max_retries=2
        )
        if not downloaded or not Path(downloaded).stat().st_size:
            raise RuntimeError("MP4 다운로드에 실패했습니다.")
        Path(downloaded).replace(path)


def extract_3d_keypoints(video_path, output_path, start_sec=0, end_sec=None):
    """지정 구간만 처리한다. 종료 시간을 생략하면 영상의 끝까지 읽는다."""
    if start_sec < 0 or (end_sec is not None and end_sec <= start_sec):
        raise ValueError(f"잘못된 추출 구간 {start_sec}~{end_sec}초")

    # 원본이나 추출 구간이 달라졌을 때만 다시 계산한다.
    source = f"{video_path.name}|{video_path.stat().st_mtime_ns}|{start_sec}|{end_sec}"
    if output_path.is_file():
        with np.load(output_path) as saved:
            if "source" in saved and saved["source"].item() == source:
                return "기존 결과 재사용"

    cap = cv2.VideoCapture(str(video_path))
    rows = []
    try:
        if not cap.isOpened():
            raise ValueError(f"영상을 열 수 없습니다. {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("영상 FPS를 읽을 수 없습니다.")

        first = math.ceil(start_sec * fps)
        stop = math.ceil(end_sec * fps) if end_sec is not None else None
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError(f"{start_sec}초 지점으로 이동할 수 없습니다.")

        # 이전 영상의 인물 추적 정보가 다음 영상으로 넘어가지 않게 매번 초기화한다.
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            frame_idx = first
            while stop is None or frame_idx < stop:
                ok, frame = cap.read()
                if not ok:
                    break
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                world = result.pose_world_landmarks
                if world and len(world.landmark) == 33:
                    for i, lm in enumerate(world.landmark):
                        rows.append((frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility))
                frame_idx += 1
    finally:
        cap.release()

    detected = len(rows) // 33
    if detected < MIN_FRAMES:
        raise ValueError(f"관절 검출 {detected}/{frame_idx - first}프레임 (최소 {MIN_FRAMES} 필요)")

    # p2와 p4에서 읽는 원본 형식. 각 행은 frame, landmark, x, y, z, visibility 순서다.
    data = np.asarray(rows)
    if not np.isfinite(data).all():
        raise ValueError("검출된 좌표에 유효하지 않은 값이 있습니다.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        temp_path = Path(tmp) / output_path.name
        np.savez(temp_path, data=data, source=source, fps=fps)
        temp_path.replace(output_path)
    return f"관절 검출 {detected}/{frame_idx - first}프레임"


def main():
    parser = argparse.ArgumentParser(description="배구 영상 3D 관절 좌표 추출")
    parser.add_argument("--mode", choices=["all", "youtube", "test"], default="all")
    args = parser.parse_args()

    for label in YOUTUBE_CLIPS:
        (TEST_VIDEO_DIR / label).mkdir(parents=True, exist_ok=True)

    failures = []
    if args.mode in ("all", "youtube"):
        for label, clips in YOUTUBE_CLIPS.items():
            for i, (video_id, start, end) in enumerate(clips, 1):
                name = f"{label}_{i:02d}"
                output = RAW_KEYPOINT_DIR / label / f"{name}.npz"
                print(f"[{name}] {video_id}  {start}~{end}초", flush=True)
                try:
                    video = download_youtube(video_id)
                    status = extract_3d_keypoints(video, output, start, end)
                    print(f"  {status} -> {output.relative_to(DATA)}", flush=True)
                except Exception as exc:
                    failures.append(name)
                    print(f"  실패 | {exc}", flush=True)

    if args.mode in ("all", "test"):
        # 예시: test_videos/Spike/직접촬영01.mp4 -> test_keypoints/Spike/직접촬영01.npz
        videos = sorted(
            p for p in TEST_VIDEO_DIR.rglob("*") if p.suffix.lower() == ".mp4" and p.is_file()
        )
        if not videos:
            print(f"테스트 MP4가 없습니다. 입력 폴더 {TEST_VIDEO_DIR}")
        for video in videos:
            relative = video.relative_to(TEST_VIDEO_DIR)
            output = RAW_TEST_DIR / relative.with_suffix(".npz")
            try:
                status = extract_3d_keypoints(video, output)
                print(f"[테스트] {status} -> {output.relative_to(DATA)}", flush=True)
            except Exception as exc:
                failures.append(str(relative))
                print(f"[테스트] {relative} 실패 | {exc}", flush=True)

    if failures:
        print(f"실패 {len(failures)}개 | {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
