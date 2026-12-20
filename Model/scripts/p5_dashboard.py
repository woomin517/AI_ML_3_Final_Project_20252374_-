"""VolleyLab 로컬 대시보드. 검증 기록과 직접 촬영한 영상 평가를 구분한다."""

import argparse
import io
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

if __package__:
    from . import p2_create_dataset as dataset
    from .dashboard_tests import TestEvaluator
    from .dashboard_media import MAX_VIDEO_BYTES, add_video, preview_chunk
    from .pose_viewer import PoseViewer
else:
    import p2_create_dataset as dataset
    from dashboard_tests import TestEvaluator
    from dashboard_media import MAX_VIDEO_BYTES, add_video, preview_chunk
    from pose_viewer import PoseViewer


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_name("dashboard")
RUNS = ROOT / "results" / "runs"
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"),
         "/tests.js": ("tests.js", "text/javascript"), "/tests.css": ("tests.css", "text/css"),
         "/runs.js": ("runs.js", "text/javascript"), "/runs.css": ("runs.css", "text/css")}
HOST = "127.0.0.1"
HISTORY_LOCK = Lock()


def validation_preview():
    """학습 기록이 없어도 p2에서 정한 검증 동작을 재생할 수 있다."""
    manifest = dataset.OUTPUT_DIR / "validation.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))["videos"]
    rng = np.random.default_rng(dataset.SEED)
    videos = []
    for folder in sorted(dataset.INPUT_DIR.glob("*/")):
        paths = sorted([*folder.glob("*.npz"), *folder.glob("*.npy")])
        if len(paths) >= 2:
            _, selected = dataset.split_video_paths(paths, rng)
            for path in selected:
                videos.append({"path": path.relative_to(ROOT).as_posix(), "label": folder.name})
    return videos


def read_runs():
    """완료된 실험만 시간순으로 노출한다. 손상된 기록은 별도로 알린다."""
    runs, skipped = [], []
    for path in sorted(RUNS.glob("*/metrics.json")):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            if not run["history"] or not run["best"] or not run["labels"]:
                raise ValueError("빈 학습 기록")
            run["id"] = path.parent.name
            runs.append(run)
        except (ValueError, OSError, KeyError, TypeError):
            skipped.append(path.parent.name)
    return runs, skipped


def dashboard_runs():
    """목록에서 삭제한 실행도 학습 비교와 모델 재현에 쓸 수 있게 보존한다."""
    runs, skipped = read_runs()
    visible, deleted = [], []
    for run in runs:
        if (RUNS / run["id"] / ".volley-removed").is_file():
            deleted.append({k: run[k] for k in ("id", "name", "model", "created_at")})
        else:
            visible.append(run)
    return visible, deleted, skipped


def change_run_status(run_id, remove):
    # 요청값을 경로로 직접 사용하지 않고 현재 목록의 고유 실행 ID와 대조한다.
    with HISTORY_LOCK:
        visible, deleted, _ = dashboard_runs()
        source = visible if remove else deleted
        match = next((r for r in source if r["id"] == run_id), None)
        if not match:
            raise ValueError("목록이 변경되었습니다. 새로고침 후 다시 선택해 주세요.")
        folder = RUNS / match["id"]
        marker = folder / ".volley-removed"
        if (folder.resolve() != RUNS.resolve() / match["id"] or marker.is_symlink()
                or RUNS.resolve() != RUNS.absolute()):
            raise ValueError("실험 기록 폴더를 확인해 주세요.")
        if remove:
            marker.touch(exist_ok=False)
        else:
            marker.unlink()


def load_motion(relative_path, *, test=False):
    """요청 종류에 해당하는 키포인트 폴더 안의 파일만 읽는다."""
    path = (ROOT / relative_path).resolve()
    base = ROOT / "data" / "test_keypoints" if test else dataset.INPUT_DIR
    if (not path.is_relative_to(base.resolve())
            or path.suffix not in (".npz", ".npy") or not path.is_file()):
        raise ValueError("키포인트 파일을 확인해 주세요.")
    fps = 30.0
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            rows = data["data"]
            if "fps" in data:
                fps = float(data["fps"].item())
        if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) % 33:
            raise ValueError("관절 좌표의 열 또는 프레임 수가 올바르지 않습니다.")
        groups = rows[np.lexsort((rows[:, 1], rows[:, 0]))].reshape(-1, 33, 6)
        if (not np.all(groups[:, :, 1] == np.arange(33))
                or not np.all(groups[:, :, 0] == groups[:, :1, 0])):
            raise ValueError("프레임마다 33개의 관절이 필요합니다.")
        motion = groups[:, :, 2:5]
    else:
        motion = np.load(path, allow_pickle=False)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    if (not len(motion) or motion.shape[1:] != (33, 3)
            or not np.isfinite(motion).all()):
        raise ValueError("키포인트가 비어 있거나 형식이 다릅니다.")
    return motion, fps


def render_png(viewer, width, height):
    # Viser에 사용자가 선택한 시점 그대로의 한 프레임을 요청한다.
    clients = viewer.server.get_clients()
    if not clients:
        raise ValueError("Viser 연결 후 다시 저장해 주세요.")
    client = clients[max(clients)]
    rgba = client.get_render(height, width, transport_format="png", timeout=10)
    output = io.BytesIO()
    Image.fromarray(rgba).save(output, format="PNG")
    return output.getvalue()


class DashboardServer(ThreadingHTTPServer):
    # Windows에서는 SO_REUSEADDR로 같은 포트에 두 서버가 동시에 열릴 수 있다.
    allow_reuse_address = sys.platform != "win32"


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # 처리 중 새로고침으로 닫힌 연결에는 오류 응답도 보낼 수 없다.
            return

    def send_data(self, data, code=200):
        self.send_bytes(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                        "application/json; charset=utf-8", code)

    def do_GET(self):
        path = urlsplit(self.path).path
        viewer = self.server.viewer
        if path in FILES:
            name, mime = FILES[path]
            self.send_bytes((ASSETS / name).read_bytes(), mime + "; charset=utf-8")
        elif path == "/viewer":
            self.send_bytes(viewer.html, "text/html; charset=utf-8")
        elif path == "/api/state":
            self.send_data(viewer.state())
        elif path == "/api/report":
            with HISTORY_LOCK:
                runs, deleted, skipped = dashboard_runs()
            preview = validation_preview() if not runs else []
            self.server.paths = {v["path"] for r in runs for v in r["videos"]}
            self.server.paths.update(v["path"] for v in preview)
            self.send_data({"runs": runs, "deleted": deleted, "skipped": skipped, "preview": preview,
                            "viewer": viewer.url, "length": dataset.SEQ_LENGTH,
                            "stride": dataset.STRIDE})
        else:
            self.send_error(404)

    def do_POST(self):
        viewer = self.server.viewer
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        port = self.server.server_port
        upload = self.path == "/api/test-upload"
        kind = "application/octet-stream" if upload else "application/json"
        if (host not in (f"{HOST}:{port}", f"localhost:{port}")
                or (origin and origin != "http://" + host)
                or self.headers.get_content_type() != kind):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if upload:
                if not 0 < size <= MAX_VIDEO_BYTES:
                    raise ValueError("영상은 256 MB 이하의 MP4 파일을 선택해 주세요.")
                name = add_video(self.rfile, size, self.headers.get("X-Label", ""),
                                 unquote(self.headers.get("X-Filename", "")))
                return self.send_data({"name": name})
            if not 0 < size <= 4096:
                raise ValueError("요청 크기가 잘못됐습니다.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("요청 형식이 올바르지 않습니다.")
            if self.path in ("/api/run-delete", "/api/run-restore"):
                change_run_status(data["id"], self.path == "/api/run-delete")
                return self.send_data({"ok": True})
            if self.path == "/api/tests":
                experiment = data.get("experiment", 8)
                if type(experiment) is not int or experiment not in (7, 8):
                    raise ValueError("테스트 모델은 실험 7 또는 8을 선택하세요.")
                return self.send_data(self.server.tests.evaluate(experiment=experiment))
            if self.path == "/api/test-frames":
                path = self.server.tests.video_file(data["key"])
                return self.send_data(preview_chunk(path, data["first"]))
            if self.path == "/api/test-pose":
                if data["path"] not in self.server.tests.keypoint_paths:
                    raise ValueError("테스트 영상 목록에서 골라 주세요.")
                viewer.load(*load_motion(data["path"], test=True))
                viewer.control(frame=int(data["frame"]), playing=False)
            elif self.path == "/api/load":
                if data["path"] not in self.server.paths:
                    raise ValueError("검증 영상 목록에서 골라 주세요.")
                viewer.load(*load_motion(data["path"]))
            elif self.path == "/api/control":
                if not data.keys() <= {"speed", "playing", "frame", "reset"}:
                    raise ValueError("잘못된 재생 명령입니다.")
                if "speed" in data and data["speed"] not in (0.25, 0.5, 1, 1.5, 2):
                    raise ValueError("잘못된 재생 속도입니다.")
                viewer.control(**data)
            elif self.path == "/api/render":
                width, height = int(data["width"]), int(data["height"])
                if not (0 < width <= 2400 and 0 < height <= 1800):
                    raise ValueError("캡처 크기를 확인해 주세요.")
                return self.send_bytes(render_png(viewer, width, height), "image/png")
            else:
                return self.send_error(404)
            self.send_data(viewer.state())
        except (TimeoutError, RuntimeError, OSError, ImportError) as exc:
            self.send_data({"error": str(exc)}, 503)
        except (ValueError, KeyError, TypeError) as exc:
            self.send_data({"error": str(exc)}, 400)


def main():
    parser = argparse.ArgumentParser(description="VolleyLab 배구 동작 분석")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=True,
                        help="기본 브라우저에서 대시보드 열기")
    args = parser.parse_args()

    try:
        httpd = DashboardServer((HOST, args.port), DashboardHandler)
    except OSError as exc:
        import errno
        from urllib.request import urlopen
        if exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) != 10048:
            raise
        base = f"http://{HOST}:{args.port}/"
        try:
            with urlopen(base, timeout=2) as response:
                existing = b'<title>VolleyLab' in response.read(1024)
        except OSError:
            existing = False
        if not existing:
            parser.error(f"{args.port}번 포트가 사용 중입니다. --port 옵션으로 다른 포트를 선택하세요.")
        print("실행 중인 VolleyLab  " + base)
        if args.open:
            import webbrowser
            webbrowser.open(base)
        return

    with httpd as server:
        server.viewer = PoseViewer()
        server.paths = set()
        server.tests = TestEvaluator()
        url = f"http://{HOST}:{server.server_port}/"
        print(f"\n배구 동작 분석 화면  {url}\n종료하려면 Ctrl+C를 누르세요.\n", flush=True)
        try:
            if args.open:
                import webbrowser
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.viewer.close()


if __name__ == "__main__":
    main()
