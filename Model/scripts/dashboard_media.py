"""VolleyLab 로컬 테스트 영상 추가 및 브라우저용 프레임 미리보기."""

import base64
import filecmp
import math
import os
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

import cv2


TEST_VIDEO_DIR = Path(__file__).resolve().parents[1] / "data" / "test_videos"
MAX_VIDEO_BYTES = 256 * 1024 * 1024
CHUNK_FRAMES = 30


def preview_chunk(path: Path, first: int) -> dict:
    """허용 목록에 있는 원본을 30장씩 읽는다. HEVC 재생 지원 여부에 의존하지 않는다."""
    if type(first) is not int or first < 0 or first % CHUNK_FRAMES:
        raise ValueError("시작 프레임은 0 이상의 30의 배수여야 합니다.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("원본 MP4를 열 수 없습니다.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if first >= total:
            raise ValueError("영상 범위를 벗어난 프레임입니다.")
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("요청한 시점으로 이동할 수 없습니다.")
        frames = []
        for i in range(first, min(first + CHUNK_FRAMES, total)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"원본 영상의 {i}번 프레임을 읽을 수 없습니다.")
            scale = 800 / max(frame.shape[:2])
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok:
                raise ValueError("영상 미리보기를 만들 수 없습니다.")
            frames.append(base64.b64encode(jpg).decode("ascii"))
        return {"first": first, "frames": frames, "total": total}
    except cv2.error as exc:
        raise ValueError("이 영상의 프레임을 변환할 수 없습니다.") from exc
    finally:
        cap.release()


def add_video(stream, size: int, label: str, filename: str) -> str:
    """업로드를 임시 파일로 검증한 뒤 기존 영상과 충돌하지 않을 때만 등록한다."""
    if label not in ("Spike", "Toss", "Receive"):
        raise ValueError("실제 동작을 선택하세요.")
    if type(size) is not int or not 0 < size <= MAX_VIDEO_BYTES:
        raise ValueError("256MB 이하의 MP4 파일을 선택하세요.")
    name = PureWindowsPath(filename)
    if (name.name != filename or name.suffix.lower() != ".mp4" or name.is_reserved()
            or filename.startswith(".") or name.stem.endswith((" ", "."))
            or any(ch in '<>:"/\\|?*' or ord(ch) < 32 for ch in filename)):
        raise ValueError("경로와 특수 문자가 없는 MP4 파일명을 사용하세요.")

    folder = TEST_VIDEO_DIR / label
    if folder.resolve() != folder.absolute():
        raise ValueError("테스트 영상 폴더에 연결된 외부 경로가 있습니다.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (name.stem + ".mp4")
    if target.is_symlink() or target.resolve() != target.absolute():
        raise ValueError("파일 링크에는 영상을 저장할 수 없습니다.")

    # 평가 목록에 미완성 영상이 표시되지 않도록 확장자는 mp4 대신 part를 쓴다.
    output = NamedTemporaryFile(dir=folder, suffix=".part", delete=False)
    temp = Path(output.name)
    try:
        with output:
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("영상 전송이 중단됐습니다. 다시 시도하세요.")
                output.write(chunk)
                remaining -= len(chunk)
        with temp.open("rb") as f:
            if f.read(8)[4:] != b"ftyp":
                raise ValueError("유효한 MP4 파일을 선택하세요.")
        cap = cv2.VideoCapture(str(temp), cv2.CAP_FFMPEG)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or not cap.read()[0]:
                raise ValueError("영상의 FPS 또는 첫 프레임을 읽을 수 없습니다.")
            if cap.get(cv2.CAP_PROP_FRAME_COUNT) < 30:
                raise ValueError("30프레임 이상의 영상이 필요합니다.")
        except cv2.error as exc:
            raise ValueError("디코딩할 수 있는 MP4 파일을 선택하세요.") from exc
        finally:
            cap.release()
        try:
            if os.name == "nt":
                temp.rename(target)  # Windows에서는 대상이 이미 존재하면 실패한다.
            else:
                os.link(temp, target)
        except FileExistsError:
            if not target.is_file() or not filecmp.cmp(temp, target, shallow=False):
                raise ValueError(f"{target.name}과 같은 이름의 다른 파일이 있습니다. 이름을 바꿔 주세요.")
        return target.stem
    finally:
        temp.unlink(missing_ok=True)
