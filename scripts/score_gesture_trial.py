#!/usr/bin/env python3
"""
Chấm bài thử 5 cử chỉ khi đeo điện thoại trước ngực.

Quay 6 video bằng camera sau, điện thoại đeo ngực, để dọc:
  like, ok, hoa_binh, yeu, xoe_tay   mỗi video 10 lần: giơ 2 giây, hạ hẳn tay 2 giây
  di_bo                              đi bộ 10 phút, KHÔNG ra cử chỉ nào

Đặt tên file theo cử chỉ (like.mp4, ok.mov, ...), để chung một thư mục rồi chạy:
  python scripts/score_gesture_trial.py recordings/gesture_trial

ĐẠT khi đúng từ 45/50 VÀ đi bộ 10 phút nhầm tối đa 1 lần.
Script không lưu khung hình nào, chỉ ghi ket_qua.md vào thư mục video.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "weights" / "hand_landmarker.task"

GESTURES: Dict[str, str] = {
    "like": "Giơ ngón cái",
    "ok": "OK",
    "hoa_binh": "Chữ V",
    "yeu": "Anh yêu em (cái + trỏ + út)",
    "xoe_tay": "Xòe bàn tay",
}
WALK = "di_bo"
VIDEO_EXTS = (".mp4", ".mov", ".m4v", ".avi", ".mkv")

REPS = 10                # Số lần mỗi cử chỉ
PASS_CORRECT = 45        # Trên tổng 50
PASS_FALSE_PER_10MIN = 1.0
MIN_WALK_MINUTES = 9.5   # Quay hụt vài giây vẫn tính là 10 phút

HOLD_S = 0.4             # Giữ đủ lâu mới tính là máy đã nhận
DROPOUT_S = 0.25         # Mất dấu ngắn hơn mức này không làm đứt lần giơ
REST_S = 1.0             # Hạ tay lâu hơn mức này là sang lần mới
# Chỉ nhận tay người đeo, bỏ tay người đi đường. Camera thường thấy khoảng 0,65 m theo cạnh dài
# ở cự ly 0,5 m, nên nắm tay giơ ngón cái (~12 cm) chiếm ~18%; tay người đứng cách trên 1,2 m thì dưới 15%.
MIN_HAND_FRACTION = 0.15
SEGMENT_S = 100.0        # Video dài được chia đoạn để chạy song song

Point3 = Tuple[float, float, float]
Sample = Tuple[float, Optional[str], bool]   # (giây, cử chỉ, có thấy tay)
Rep = Tuple[float, str]                      # (giây máy nhận, cử chỉ)


@dataclass
class ClipResult:
    gesture: str
    correct: int
    wrong: int
    seen: int      # Số lần giơ mà máy thấy bàn tay, dù đoán ra cử chỉ hay không
    extra: int
    reps: List[Rep]


def _angle(a: Point3, b: Point3, c: Point3) -> float:
    """Góc tại b, theo độ. 180 là duỗi thẳng."""
    u = [a[i] - b[i] for i in range(3)]
    v = [c[i] - b[i] for i in range(3)]
    n = math.hypot(*u) * math.hypot(*v)
    if n < 1e-12:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(u, v)) / n))))


def classify_hand(world: Sequence[Point3], image: Sequence[Point3]) -> Optional[str]:
    """
    Đoán cử chỉ từ 21 khớp MediaPipe. `world` (mét, 3D) để xét ngón duỗi hay gập,
    `image` (Y hướng xuống) để xét ngón cái có chỉ lên trời không.
    """
    palm = math.dist(world[5], world[17])
    if palm < 1e-6:
        return None
    index, middle, ring, pinky = (_angle(world[b], world[b + 1], world[b + 3]) > 140.0 for b in (5, 9, 13, 17))
    thumb = _angle(world[2], world[3], world[4]) > 145.0 and math.dist(world[4], world[5]) > 0.55 * palm
    pinch = math.dist(world[4], world[8]) < 0.45 * palm

    if pinch and middle and ring and pinky:
        return "ok"
    if index and middle and ring and pinky:
        return "xoe_tay"
    if index and middle and not ring and not pinky:
        return "hoa_binh"
    if thumb and index and pinky and not middle and not ring:
        return "yeu"
    if thumb and not (index or middle or ring or pinky):
        dx, dy = image[4][0] - image[2][0], image[4][1] - image[2][1]
        if -dy > abs(dx):
            return "like"
    return None


def hand_fraction(image: Sequence[Point3], frame_long_side: float) -> float:
    """Cạnh dài của khung bao bàn tay so với cạnh dài khung hình."""
    xs, ys = [p[0] for p in image], [p[1] for p in image]
    return max(max(xs) - min(xs), max(ys) - min(ys)) / frame_long_side


def find_reps(samples: Sequence[Sample]) -> List[Rep]:
    """
    Gom chuỗi nhận dạng thành từng lần giơ tay. Mỗi lần chỉ tính cử chỉ ĐẦU TIÊN giữ đủ
    HOLD_S, vì ngoài đời máy đã đọc câu đó ra rồi, đoán lại sau cũng muộn.
    """
    reps: List[Rep] = []
    run_label: Optional[str] = None
    run_start = last_seen = 0.0
    last_active = -math.inf
    fired = False
    for t, label, _ in samples:
        if fired and t - last_active > REST_S:
            fired = False
        if label is None:
            if run_label is not None and t - last_seen > DROPOUT_S:
                run_label = None
            continue
        if label != run_label:
            run_label, run_start = label, t
        last_seen = t
        if fired:
            last_active = t
        elif t - run_start >= HOLD_S - 1e-6:
            reps.append((run_start, label))
            fired, last_active = True, t
    return reps


def score_gesture_clip(gesture: str, samples: Sequence[Sample]) -> ClipResult:
    reps = find_reps(samples)
    seen = len(find_reps([(t, "tay" if hand else None, hand) for t, _, hand in samples]))
    correct = sum(1 for _, label in reps if label == gesture)
    extra = max(0, len(reps) - REPS)
    # Lần thừa bị trừ, để một lần nhận đúp không bù được cho một lần hụt.
    return ClipResult(gesture, max(0, min(REPS, correct) - extra), len(reps) - correct, seen, extra, reps)


def verdict(
    clips: Dict[str, ClipResult], walk_false: Optional[int], walk_minutes: float
) -> Tuple[str, List[str]]:
    """Trả về (ĐẠT | KHÔNG ĐẠT | CHƯA ĐỦ DỮ LIỆU, các lý do)."""
    missing = [f"thiếu video `{g}`" for g in GESTURES if g not in clips]
    if walk_false is None:
        missing.append(f"thiếu video `{WALK}`")
    elif walk_minutes < MIN_WALK_MINUTES:
        missing.append(f"video `{WALK}` mới {walk_minutes:.1f} phút, cần 10 phút")
    if missing:
        return "CHƯA ĐỦ DỮ LIỆU", missing

    assert walk_false is not None
    total = sum(c.correct for c in clips.values())
    rate = walk_false * 10.0 / max(10.0, walk_minutes)
    reasons = [
        f"đúng {total}/{REPS * len(GESTURES)}, cần từ {PASS_CORRECT}",
        f"đi bộ nhầm {rate:.1f} lần/10 phút, cho phép tối đa {PASS_FALSE_PER_10MIN:.0f}",
    ]
    ok = total >= PASS_CORRECT and rate <= PASS_FALSE_PER_10MIN
    return ("ĐẠT" if ok else "KHÔNG ĐẠT"), reasons


def plan_segments(path: str) -> Tuple[float, List[Tuple[int, Optional[int]]]]:
    """Trả về (fps, các đoạn [khung đầu, khung cuối)). Đoạn cuối luôn chạy tới hết video."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (1.0 <= fps <= 1000.0):
        fps = 30.0
    count = int(max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    size = int(SEGMENT_S * fps)
    starts = list(range(0, count, size)) or [0]
    if len(starts) > 1 and count - starts[-1] < size // 4:
        starts.pop()
    return fps, [(a, b) for a, b in zip(starts, [*starts[1:], None])]


def analyze_segment(
    path: str, model: str, fps: float, start: int, end: Optional[int], sample_fps: float, rotate: int
) -> Tuple[List[Sample], int]:
    """Chạy MediaPipe Hands trên một đoạn. Trả về (chuỗi nhận dạng, khung hình đã tới)."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(path)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
    )
    samples: List[Sample] = []
    idx = start
    next_t = start / fps
    with vision.HandLandmarker.create_from_options(options) as hands:
        while (end is None or idx < end) and cap.grab():
            t = idx / fps
            idx += 1
            if t + 1e-9 < next_t:
                continue
            next_t += 1.0 / sample_fps
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if turn is not None:
                frame = cv2.rotate(frame, turn)
            scale = 640.0 / max(frame.shape[:2])
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
            h, w = rgb.shape[:2]
            label, seen = None, False
            for world, image in zip(res.hand_world_landmarks, res.hand_landmarks):
                px = [(p.x * w, p.y * h, 0.0) for p in image]
                if hand_fraction(px, max(w, h)) < MIN_HAND_FRACTION:
                    continue
                seen = True
                label = label or classify_hand([(p.x, p.y, p.z) for p in world], px)
            samples.append((t, label, seen))
    cap.release()
    return samples, idx


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def build_report(clips: Dict[str, ClipResult], walk: Optional[List[Rep]], walk_minutes: float) -> str:
    result, reasons = verdict(clips, None if walk is None else len(walk), walk_minutes)
    lines = [f"# Kết quả thử cử chỉ đeo ngực: {result}", ""]
    lines += [f"- {r}" for r in reasons]
    lines += ["", "| Cử chỉ | Máy thấy tay | Đúng | Nhầm | Thời điểm máy nhận |", "|:---|---:|---:|---:|:---|"]
    for g, name in GESTURES.items():
        c = clips.get(g)
        if c is None:
            lines.append(f"| {name} (`{g}`) | - | - | - | chưa có video |")
            continue
        when = ", ".join(_clock(t) + ("" if lab == g else f" ({lab})") for t, lab in c.reps) or "không nhận lần nào"
        lines.append(f"| {name} (`{g}`) | {c.seen}/{REPS} | {c.correct}/{REPS} | {c.wrong} | {when} |")
    if walk is not None:
        when = ", ".join(f"{_clock(t)} ({lab})" for t, lab in walk) or "không nhầm lần nào"
        lines += ["", f"**Đi bộ {walk_minutes:.1f} phút:** nhầm {len(walk)} lần. {when}"]
    for c in clips.values():
        if c.extra:
            lines += ["", f"**Lưu ý:** video `{c.gesture}` có hơn {REPS} lần giơ, đã trừ {c.extra}. Xem lại video."]
    lines += [
        "",
        "**Cách đọc:** \"Máy thấy tay\" thấp là do góc camera hoặc ánh sáng, đổi bộ đoán cử chỉ không cứu được. "
        "Thấy tay đủ mà \"Đúng\" thấp là do bộ đoán cử chỉ, còn sửa được.",
    ]
    return "\n".join(lines) + "\n"


def find_clips(folder: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        key = p.stem.lower()
        if p.suffix.lower() in VIDEO_EXTS and (key in GESTURES or key == WALK):
            if key in found:
                raise SystemExit(f"Có hai video cho `{key}`: {found[key].name} và {p.name}. Giữ lại một.")
            found[key] = p
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="Thư mục chứa 6 video")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="File hand_landmarker.task")
    ap.add_argument("--fps", type=float, default=10.0, help="Số khung hình phân tích mỗi giây")
    ap.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0, help="Xoay nếu video bị nằm ngang")
    args = ap.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"Không có thư mục: {args.folder}")
    if not args.model.is_file():
        raise SystemExit(f"Không có model: {args.model}. Dùng --model để chỉ tới hand_landmarker.task")
    if args.fps < 5.0:
        raise SystemExit("--fps phải từ 5 trở lên, thấp hơn thì không đo được thời gian giữ tay")
    found = find_clips(args.folder)
    if not found:
        raise SystemExit(f"Không thấy video nào. Đặt tên: {', '.join([*GESTURES, WALK])}")

    clips: Dict[str, ClipResult] = {}
    walk: Optional[List[Rep]] = None
    walk_minutes = 0.0
    plans = {key: plan_segments(str(path)) for key, path in found.items()}
    with ProcessPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        jobs = {
            key: [
                pool.submit(analyze_segment, str(found[key]), str(args.model), fps, a, b, args.fps, args.rotate)
                for a, b in segments
            ]
            for key, (fps, segments) in plans.items()
        }
        for key, parts in jobs.items():
            done = [part.result() for part in parts]
            samples = [s for chunk, _ in done for s in chunk]
            minutes = done[-1][1] / plans[key][0] / 60.0
            if not samples:
                raise SystemExit(f"Video không có khung hình nào: {found[key]}")
            if key == WALK:
                walk, walk_minutes = find_reps(samples), minutes
            else:
                clips[key] = score_gesture_clip(key, samples)

    report = build_report(clips, walk, walk_minutes)
    (args.folder / "ket_qua.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
