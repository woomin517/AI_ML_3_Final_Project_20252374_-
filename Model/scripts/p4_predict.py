"""테스트 영상을 일괄 평가한다. NPZ를 지정하면 한 영상만 예측하고 Unity CSV를 만든다."""

import argparse
import csv
import json
from pathlib import Path
import sys

if __package__:
    from . import dashboard_inference as inference, p2_create_dataset as dataset
    from .dashboard_tests import TestEvaluator
else:
    import dashboard_inference as inference
    import p2_create_dataset as dataset
    from dashboard_tests import TestEvaluator

ROOT = Path(__file__).resolve().parent.parent

# --view로 단일 영상 재생 시 기본 P1 키포인트 파일
INPUT_PATH = ROOT / "data" / "test_keypoints" / "Spike" / "spike_test_01.npz"


def export_unity_csv(motion, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        for frame, points in enumerate(motion):
            for index, point in enumerate(points):
                writer.writerow([frame, index, *point, 1.0])
    print(f"Unity CSV saved: {output_path}")


def predict(path, experiment=8):
    path = Path(path)
    model, classes, metadata = inference.load_model(experiment)
    motion, frames, fps = dataset.load_raw_keypoints(path, with_timing=True)
    result = inference.evaluate_motion(motion, frames, fps, model, classes)
    scores = result["probabilities"]
    print(f"{metadata['experiment']} · {metadata['best_epoch']}에폭 · {path.name} "
          f"· {len(motion)}프레임 · {len(result['windows'])}구간")
    for name, probability in scores.items():
        print(f"  {name}: {probability:.4f}")
    return motion, fps, scores


def save_report(report, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    classes = report["classes"]
    columns = ["예측", "판정", *[f"{c} 확률(%)" for c in classes]]

    def scores(item, actual):
        return [item["predicted"], "정답" if item["predicted"] == actual else "오답",
                *[round(100 * item["probabilities"][c], 4) for c in classes]]

    with (folder / "videos.csv").open("w", newline="", encoding="utf-8-sig") as vf, \
            (folder / "windows.csv").open("w", newline="", encoding="utf-8-sig") as wf:
        videos, windows = csv.writer(vf), csv.writer(wf)
        header = ["실험", "실행 ID", "영상", "실제 동작"]
        videos.writerow([*header, *columns, "정답 구간 수", "구간 수"])
        windows.writerow([*header, "구간", "시작 프레임", "끝 프레임", "시작(초)", "끝(초)", *columns])
        for v in report["videos"]:
            row = [report["experiment"], report["run_id"], v["name"], v["actual"]]
            hits = sum(w["predicted"] == v["actual"] for w in v["windows"])
            videos.writerow([*row, *scores(v, v["actual"]), hits, len(v["windows"])])
            for w in v["windows"]:
                windows.writerow([*row, w["index"], w["first_frame"], w["last_frame"],
                                  w["start_sec"], w["end_sec"], *scores(w, v["actual"])])


def evaluate_all(experiment=8):
    report = TestEvaluator().evaluate(experiment)
    print(f"{report['experiment']} · 배치 {report['settings']['batch_size']} "
          f"· 최적 에폭 {report['best_epoch']} · {report['run_id']}")
    if report["selection_note"]:
        print(report["selection_note"])
    for issue in report["issues"]:
        print(f"평가 제외 · {issue}", file=sys.stderr)
    if not report["videos"]:
        raise ValueError("평가할 영상이 없습니다. data/test_videos 폴더를 확인하세요.")
    for v in report["videos"]:
        hit = "정답" if v["predicted"] == v["actual"] else "오답"
        print(f"{v['name']} · {v['actual']} → {v['predicted']} "
              f"{max(v['probabilities'].values()):.1%} · {hit}")
    for unit, s in (("영상", report["video_summary"]), ("구간", report["window_summary"])):
        print(f"{unit} 정확도 {s['accuracy']:.1%} ({s['correct']}/{s['total']})")
    folder = ROOT / "results" / f"test_exp{experiment}"
    save_report(report, folder)
    print(f"결과 저장 · {folder}")
    return report


def main():
    parser = argparse.ArgumentParser(description="VolleyLab 테스트 영상 평가")
    parser.add_argument("--experiment", type=int, choices=(7, 8), default=8, help="평가할 실험 (기본 8)")
    parser.add_argument("path", nargs="?", type=Path, help="단일 영상의 P1 NPZ 파일")
    parser.add_argument("--view", action="store_true", help="단일 영상을 3D로 재생 (기본 spike_test_01)")
    args = parser.parse_args()
    try:
        if args.path is None and not args.view:
            evaluate_all(args.experiment)
            return
        path = args.path or INPUT_PATH
        motion, fps, scores = predict(path, args.experiment)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    label = max(scores, key=scores.get)
    print(f"Predicted action: {label}")
    export_unity_csv(motion, ROOT / "data" / "output" / f"{path.stem}_{label}.csv")
    if not args.view:
        return

    sys.path.insert(0, str(ROOT))
    from utils.viser_test import PoseViser

    vis = PoseViser(fps=fps)
    vis.server.gui.add_text("Predicted Action", initial_value=label, disabled=True)
    vis.server.gui.add_number("Confidence", initial_value=scores[label], disabled=True)
    vis.play_sequence(motion)


if __name__ == "__main__":
    main()
