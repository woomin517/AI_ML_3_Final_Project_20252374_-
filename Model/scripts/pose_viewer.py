"""로컬 대시보드에서 MediaPipe 3D 관절 좌표만 재생하는 Viser 뷰어."""

import math
from pathlib import Path
import threading
import time

import numpy as np
import trimesh
import viser


# MediaPipe의 좌우는 관찰자가 아닌 동작을 하는 사람 기준이다.
LEFT, RIGHT = (0, 194, 174), (104, 117, 245)
CORE = (59, 78, 111)
UP = (0.0, 1.0, 0.0)
FOV = math.radians(32)
NECK, PELVIS, HEAD = 33, 34, 35

# 왼쪽 관절 번호에 1을 더하면 오른쪽 관절이 된다. 반지름 단위는 m.
_SIDE = [
    (11, 13, .021), (13, 15, .018), (11, 23, .014),
    (23, 25, .025), (25, 27, .022),
    (15, 17, .010), (17, 19, .009), (19, 15, .011), (15, 21, .009),
    (27, 29, .014), (29, 31, .015), (31, 27, .012),
]
_BONES = [
    (a + i, b + i, r, color)
    for i, color in enumerate((LEFT, RIGHT)) for a, b, r in _SIDE
] + [
    (11, NECK, .019, LEFT), (12, NECK, .019, RIGHT),
    (23, PELVIS, .019, LEFT), (24, PELVIS, .019, RIGHT),
    (PELVIS, NECK, .015, CORE), (NECK, HEAD, .020, CORE), (HEAD, 0, .012, CORE),
]
_START, _END, _RADII, _COLORS = map(np.asarray, zip(*_BONES))


def _display_points(motion):
    # 원본 골반 기준 상대 좌표는 그대로 보존한다. 화면에서만 매 프레임
    # 발끝을 바닥에 맞추므로 점프의 실제 높이를 나타내지는 않는다.
    p = np.array(motion, dtype=np.float32, copy=True)
    if p.ndim != 3 or p.shape[1:] != (33, 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("유효한 (프레임 수, 33, 3) 관절 좌표가 필요합니다.")
    p[:, :, 1] -= p[:, 31:33, 1].min(axis=1, keepdims=True)
    np.maximum(p[:, :, 1], 0, out=p[:, :, 1])
    neck = (p[:, 11] + p[:, 12]) / 2
    pelvis = (p[:, 23] + p[:, 24]) / 2
    head = (p[:, 7] + p[:, 8]) / 2  # 양쪽 귀의 중점
    return np.concatenate((p, np.stack((neck, pelvis, head), axis=1)), axis=1)


def _camera(points):
    # 어깨 방향을 이용해 약간 비스듬히 본다. 전체 구간에서 같은 시점을
    # 유지하면서 가장 높이 뻗은 손과 바닥까지 한 화면에 담는다.
    dx, _, dz = np.median(points[:, 11] - points[:, 12], axis=0)
    yaw = math.atan2(dz, -dx) + math.radians(33)
    pitch = math.radians(12)
    eye = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch),
                    math.cos(yaw) * math.cos(pitch)])
    right = np.array([math.cos(yaw), 0., -math.sin(yaw)])
    screen_up = np.cross(eye, right)
    target = points[:, PELVIS].mean(axis=0)
    relative = points - target
    # 원근 투영에서 카메라에 가까울수록 같은 여백을 위해 더 멀리 물러난다.
    # 투영한 상하·좌우의 양 끝을 맞춰 두상까지 약 88% 안에 담는다.
    axes = np.stack((right, screen_up), axis=1)
    projected = relative @ axes
    limit = .88 * math.tan(FOV / 2)
    padding = (relative @ eye) * limit + .04
    padding[:, HEAD] += .075
    upper = np.max(projected + padding[..., None], axis=(0, 1))
    lower = np.min(projected - padding[..., None], axis=(0, 1))
    target = target + axes @ ((upper + lower) / 2)
    distance = np.max(upper - lower) / (2 * limit)
    return target + eye * max(distance, 1.8), target


def _meshes(scene):
    # 관절과 뼈를 각각 한 번씩 생성하고 재생 중에는 인스턴스 변환만 전송한다.
    def add(name, mesh, colors, scales):
        return scene.add_batched_meshes_simple(
            name, mesh.vertices, mesh.faces,
            batched_wxyzs=np.tile([1., 0., 0., 0.], (len(colors), 1)),
            batched_positions=np.zeros((len(colors), 3)),
            batched_scales=scales, batched_colors=np.asarray(colors, dtype=np.uint8),
            lod="off", receive_shadow=False, visible=False,
        )

    radii = np.repeat([.038, .034, .031, .014, .015, .012, .039, .038, .032,
                       .018, .018], 2)
    radii = np.r_[radii, .029, .029, .094, .022]
    sizes = np.repeat(radii[:, None], 3, axis=1)
    sizes[-2, 1] = .112
    joints = add("/joints", trimesh.creation.icosphere(subdivisions=2),
                 [LEFT, RIGHT] * 11 + [CORE, CORE, CORE, (153, 176, 210)], sizes)
    bones = add("/bones", trimesh.creation.cylinder(radius=1., height=1., sections=20),
                _COLORS, np.ones((len(_BONES), 3)))
    return joints, bones


class PoseViewer:
    """p5 대시보드에서 공유하는 단일 스켈레톤과 재생 시계."""

    def __init__(self, port=4242):
        # Viser 1.1.1의 단일 페이지 클라이언트를 설치본 수정 없이 제공한다.
        # 배경은 CSS로만 지정해 get_render의 PNG 투명도를 유지한다.
        index = Path(viser.__file__).parent / "client" / "build" / "index.html"
        style = b"""<style>
        [data-floating-window], [data-testid="floating-panel"],
        .mantine-Paper-root[style*="position: fixed"] { display: none !important; }
        canvas[data-engine] { background-color: #f4f7fa !important; }
        </style>"""
        self.html = index.read_bytes().replace(b"</head>", style + b"</head>", 1)
        self.server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
        self.url = f"/viewer?websocket=ws://127.0.0.1:{self.server.get_port()}&hideViserLogo"
        self.server.gui.configure_theme(show_logo=False, show_share_button=False)
        scene = self.server.scene
        scene.set_up_direction("+y")
        scene.world_axes.visible = False
        scene.add_grid(
            "/floor", plane="xz", width=9, height=9,
            cell_size=.25, section_size=1., cell_thickness=.85, section_thickness=1.,
            cell_color=(177, 195, 212), section_color=(142, 164, 188),
            fade_from="origin", fade_distance=3.4, fade_strength=1.35, shadow_opacity=.12,
        )
        self._joints, self._bones = _meshes(scene)
        self._condition = threading.Condition()
        self._closed = self._playing = False
        self._points = np.empty((0, 36, 3))
        self._frame, self._fps, self._speed = 0, 30., 1.
        self._thread = threading.Thread(target=self._playback, name="PoseViewer", daemon=True)
        self._thread.start()

    def _draw(self):
        p = self._points[self._frame]
        a, b = p[_START], p[_END]
        difference = b - a
        lengths = np.linalg.norm(difference, axis=1)
        # 원기둥의 로컬 +Z축을 두 관절 사이 방향으로 돌리는 단위 쿼터니언.
        x, y, z = difference.T
        rotation = np.column_stack((lengths + z, -y, x, np.zeros_like(x)))
        rotation[np.linalg.norm(rotation, axis=1) < 1e-7] = (0., 1., 0., 0.)
        rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
        with self.server.atomic():
            self._joints.batched_positions = np.vstack((p[11:], p[0]))
            self._bones.batched_positions = (a + b) * .5
            self._bones.batched_wxyzs = rotation
            self._bones.batched_scales = np.column_stack((_RADII, _RADII, lengths.clip(1e-6)))
            self._joints.visible = self._bones.visible = True

    def _home(self):
        position, target = self._home_pose
        initial = self.server.initial_camera
        initial.position, initial.look_at, initial.up, initial.fov = position, target, UP, FOV
        for client in self.server.get_clients().values():
            camera = client.camera
            with client.atomic():
                camera.position, camera.look_at = position, target
                camera.up_direction, camera.fov = UP, FOV

    def load(self, motion, fps):
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("FPS는 양수여야 합니다.")
        points = _display_points(motion)
        home_pose = _camera(points)
        with self._condition:
            self._points, self._fps, self._home_pose = points, fps, home_pose
            self._frame, self._playing = 0, len(points) > 1
            self._home()
            self._draw()
            self._sync_clock()

    def control(self, playing=None, frame=None, speed=None, reset=False):
        with self._condition:
            count = len(self._points)
            if speed is not None:
                if not math.isfinite(speed) or speed <= 0:
                    raise ValueError("재생 속도는 양수여야 합니다.")
                self._speed = float(speed)
            if playing is not None:
                self._playing = bool(playing) and count > 1
            if frame is not None and count:
                self._frame = max(0, min(count - 1, int(frame)))
                self._draw()
            if reset and count:
                self._home()
            self._sync_clock()

    def _sync_clock(self):
        self._first, self._start = self._frame, time.monotonic()
        self._condition.notify()

    def state(self):
        with self._condition:
            return dict(frame=self._frame, playing=self._playing, speed=self._speed,
                        frames=len(self._points), fps=self._fps)

    def _playback(self):
        # 그리기 시간이 프레임마다 누적되지 않게 단조 시계로 재생 위치를 계산.
        with self._condition:
            while not self._closed:
                if not self._playing:
                    self._condition.wait()
                    continue
                rate = self._fps * self._speed
                step = int((time.monotonic() - self._start) * rate)
                frame = (self._first + step) % len(self._points)
                if frame != self._frame:
                    self._frame = frame
                    self._draw()
                delay = self._start + (step + 1) / rate - time.monotonic()
                self._condition.wait(timeout=max(0., delay))

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed, self._playing = True, False
            self._condition.notify()
        self._thread.join()
        self.server.stop()
