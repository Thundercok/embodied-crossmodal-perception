"""Sign-spotter sweep cut from `scripts/run_ablation_sweep.py` (reference only, not runnable as is)."""

def _clip_to_62d(seq: List[List[Tuple[float, float]]]) -> np.ndarray:
    feats = []
    prev_pts = None
    for fr in seq:
        feats.append(extract_kinematic_frame_62d(fr, prev_pts, dt=0.04))
        prev_pts = fr
    return np.asarray(feats, dtype=np.float32)


def _make_sign_clip(sign_idx: int, n_frames: int, jitter: float, rng: np.random.Generator) -> List[List[Tuple[float, float]]]:
    clip: List[List[Point2D]] = []
    for f in range(n_frames):
        phase = f / max(1, n_frames - 1)
        pts: List[Point2D] = []
        for j in range(21):
            base_x = 0.5 + 0.08 * np.cos(2 * np.pi * phase + sign_idx * 1.1 + j * 0.15)
            base_y = 0.35 + 0.08 * np.sin(2 * np.pi * phase + sign_idx * 0.9 + j * 0.2)
            if jitter > 0:
                base_x += float(rng.normal(0.0, jitter))
                base_y += float(rng.normal(0.0, jitter))
            pts.append((float(np.clip(base_x, 0.05, 0.95)), float(np.clip(base_y, 0.05, 0.95))))
        clip.append(pts)
    return clip


def run_sweep3_sign_sdtw() -> Dict[str, object]:
    warps = [0.6, 0.8, 1.0, 1.25, 1.5]
    jitters = [0.0, 0.01, 0.02, 0.035]
    acc_grid = np.zeros((len(jitters), len(warps)), dtype=np.float64)

    for ji, jit in enumerate(jitters):
        for wi, warp in enumerate(warps):
            correct = 0
            total = 0
            spotter = TemporalSignSpotter()
            spotter.prototypes.clear()
            rng = np.random.default_rng(3000 + ji * 20 + wi)
            # Enroll 5 distinct signs
            for s_idx in range(5):
                c1 = _clip_to_62d(_make_sign_clip(s_idx, 18, 0.003, rng))
                c2 = _clip_to_62d(_make_sign_clip(s_idx, 18, 0.003, rng))
                spotter.enroll_few_shot(f"sign_{s_idx}", f"Ký hiệu {s_idx}", [c1, c2], requires_motion=True)

            test_len = max(8, int(round(18 * warp)))
            for s_idx in range(5):
                spotter.reset()
                seq = _make_sign_clip(s_idx, test_len, jit, rng)
                matched_id = None
                for f_i, hand_pts in enumerate(seq):
                    res = spotter.push_landmarks(hand_pts, timestamp=f_i * 0.04)
                    if res is not None:
                        matched_id = res.sign_id
                total += 1
                if matched_id == f"sign_{s_idx}":
                    correct += 1
            acc_grid[ji, wi] = (correct / total) * 100.0

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=220)
    im = ax.imshow(acc_grid, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(warps)))
    ax.set_xticklabels([f"{w:.2f}x" for w in warps])
    ax.set_yticks(range(len(jitters)))
    ax.set_yticklabels([f"{j:.3f}" for j in jitters])
    ax.set_xlabel("Temporal Speed Warp", fontweight="bold", color=CHARCOAL)
    ax.set_ylabel("Landmark Jitter (sigma)", fontweight="bold", color=CHARCOAL)
    ax.set_title("62-D sDTW Sign Spotter Accuracy (%) Across Warp & Jitter", fontweight="bold", color=FOREST)
    for i in range(len(jitters)):
        for j in range(len(warps)):
            val = acc_grid[i, j]
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color="white" if val > 55 else CHARCOAL, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_sign_sdtw_robustness.png")
    plt.close(fig)
    return {"warps": warps, "jitters": jitters, "acc_grid": acc_grid.tolist()}
