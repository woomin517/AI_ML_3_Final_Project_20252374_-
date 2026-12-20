"""p3에서 계산한 검증 결과와 최고 정확도 모델을 실행별로 보관한다."""

import hashlib
import json
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch


class ExperimentLog:
    def __init__(self, root, name, model_name, y_val, settings):
        self.runs = root / "results" / "runs"
        self.history = []
        self.y_val = y_val
        self.best = None

        # 학습 도중 원본 코드를 편집해도 실행 시작 당시의 설정을 보존한다.
        dataset = root / "data" / "dataset"
        self.files = {
            "p3_train_mlp.py": Path(__file__).with_name("p3_train_mlp.py").read_bytes(),
            "experiment_log.py": Path(__file__).read_bytes(),
            "labels.json": (dataset / "labels.json").read_bytes(),
        }
        labels = json.loads(self.files["labels.json"])
        manifest = {}
        path = dataset / "validation.json"
        if path.is_file():
            self.files[path.name] = path.read_bytes()
            manifest = json.loads(self.files[path.name])
            # 검증 로더는 순서를 섞지 않으므로 p2의 [start, end)와 일치해야 한다.
            cursor = 0
            for video in manifest["videos"]:
                start, end = video["start"], video["end"]
                if (start != cursor or not start < end <= len(y_val)
                        or not np.all(y_val[start:end] == labels[video["label"]])):
                    raise ValueError("validation.json 구간과 검증 라벨이 일치하지 않습니다. p2를 확인하세요.")
                cursor = end
            if cursor != len(y_val) or manifest["sequence_length"] != settings["sequence_length"]:
                raise ValueError("validation.json과 검증 배열 크기가 다릅니다. p2를 확인하세요.")

        self.videos = manifest.get("videos", [])
        self.info = {
            "name": name,
            "model": model_name,
            "labels": labels,
            "split_id": manifest.get("split_id"),
            "settings": {**settings, "stride": manifest.get("stride")},
        }

    def record_best(self, model, val_logits):
        # 이후 에폭의 파라미터 업데이트가 최고 기록을 바꾸지 않도록 복사한다.
        self.best = self.history[-1]
        self.weights = deepcopy(model.state_dict())
        self.logits = torch.cat(val_logits)

    def save(self):
        if self.best is None:
            raise ValueError("기록할 수 있는 검증 결과가 없습니다.")

        # 실제 클래스가 행, 예측 클래스가 열이다. 한 구간이 한 표다.
        n = len(self.info["labels"])
        matrix = np.zeros((n, n), dtype=np.int64)
        np.add.at(matrix, (self.y_val, self.logits.argmax(dim=1).numpy()), 1)

        # p4와 동일하게 각 구간에 softmax를 적용한 뒤 영상별로 평균을 낸다.
        probabilities = torch.softmax(self.logits, dim=1)
        videos = []
        for video in self.videos:
            start, end = video["start"], video["end"]
            videos.append({
                **video,
                "windows": end - start,
                "probabilities": probabilities[start:end].mean(dim=0).tolist(),
            })

        # 여러 실행이 동시에 끝나도 기존 기록을 사용하지 않는다.
        self.runs.mkdir(parents=True, exist_ok=True)
        now = datetime.now().astimezone()
        while True:
            run_id = now.strftime("%Y%m%d_%H%M%S_%f")
            folder = self.runs / run_id
            try:
                folder.mkdir()
                break
            except FileExistsError:
                now += timedelta(microseconds=1)
        report = {
            **self.info,
            "id": run_id,
            "created_at": now.isoformat(),
            "best_epoch": self.best["epoch"],
            "best": self.best,
            "history": self.history,
            "confusion_matrix": matrix.tolist(),
            "videos": videos,
        }
        for filename, content in self.files.items():
            (folder / filename).write_bytes(content)
        checkpoint = folder / "best_mlp.pth"
        torch.save(self.weights, checkpoint)
        report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        # 대시보드가 저장 도중인 실험을 읽지 않도록 마지막에 공개한다.
        temp = folder / "metrics.tmp"
        content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write_text(content, encoding="utf-8")
        temp.rename(folder / "metrics.json")
        return folder
