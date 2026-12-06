"""dev 점수가 우연히 얼마나 흔들리는지 재기 (부트스트랩, 재학습 없음).

dev 사진 목록에서 같은 수만큼 '복원 추출'(같은 사진이 여러 번 뽑힐 수 있음)한 가상 dev 를 수백 개 만들고,
그때마다 Moderate AP40 을 다시 계산한다. 점수가 퍼진 폭이 '사진 운'으로 생기는 흔들림이다.

- 모델 여러 개를 넣으면 **같은 가상 dev** 로 채점해서(짝지은 부트스트랩) 첫 번째 모델과의 차이도 잰다.
  차이의 95% 구간이 0 을 포함하면 "두 모델은 구분할 수 없다"로 본다.
- 채점 규칙은 kitti_eval.py 와 똑같다. 속도를 위해 사진마다 '점수 기준값에 따른 tp/fp' 를 미리 계산해 두고
  가상 dev 마다 가중합만 한다. 원래 dev 그대로일 때 kitti_eval.evaluate 와 같은 값이 나오는지 스스로 확인한다.

사용법:
    python scripts/bootstrap_eval.py --label /content/kitti/training/label_2 --ids dev_ids.txt \
        --pred 기준=/content/preds_dev/A/fp32 --pred 새모델=/content/preds_dev/B/fp32 --n 200
"""

import argparse
from pathlib import Path

import numpy as np

from kitti_eval import (CLASSES, MIN_OVERLAP, N_SAMPLE_PTS, box_overlap, clean_data, compute_statistics,
                        eval_class, get_thresholds, read_kitti_file)

DIFF = 1  # Moderate


def prepare_class(all_gts, all_dets, cls):
    """사진마다 (유효 정답 수, tp 점수들, 점수 기준값 꺾이는 점들과 그때의 tp/fp 변화량) 을 미리 계산."""
    min_overlap = MIN_OVERLAP[cls]
    num_valid = np.zeros(len(all_gts))
    tp_img, tp_sc = [], []
    per_image = []
    for i, (gts, dets) in enumerate(zip(all_gts, all_dets)):
        nv, ig_gt, ig_dt, dc = clean_data(gts, dets, cls, DIFF)
        overlaps = [[box_overlap(d["bbox"], g["bbox"], -1) for g in gts] for d in dets]
        num_valid[i] = nv
        _, _, _, scores = compute_statistics(overlaps, gts, dets, ig_gt, ig_dt, dc, min_overlap, 0.0, False)
        tp_img += [i] * len(scores)
        tp_sc += scores
        per_image.append((overlaps, gts, dets, ig_gt, ig_dt, dc))
    tp_img, tp_sc = np.array(tp_img, dtype=int), np.array(tp_sc)
    lo = tp_sc.min() if len(tp_sc) else np.inf   # 기준값은 언제나 어떤 tp 점수라서 이보다 낮은 점은 필요 없음

    # tp(t), fp(t) 는 t 이상인 탐지만 남기므로 그 사진의 탐지 점수에서만 값이 바뀐다 (계단 함수)
    U, DTP, DFP, IMG = [], [], [], []
    for i, (overlaps, gts, dets, ig_gt, ig_dt, dc) in enumerate(per_image):
        cuts = sorted({d["score"] for d, ig in zip(dets, ig_dt) if ig != -1 and d["score"] >= lo}, reverse=True)
        prev_tp = prev_fp = 0
        for u in cuts:
            tp, fp, _, _ = compute_statistics(overlaps, gts, dets, ig_gt, ig_dt, dc, min_overlap, u, True)
            U.append(u); DTP.append(tp - prev_tp); DFP.append(fp - prev_fp); IMG.append(i)
            prev_tp, prev_fp = tp, fp
    return {"num_valid": num_valid, "tp_img": tp_img, "tp_sc": tp_sc,
            "U": np.array(U), "DTP": np.array(DTP, float), "DFP": np.array(DFP, float), "IMG": np.array(IMG, dtype=int)}


def ap_from_weights(p, w):
    """사진별 가중치 w (뽑힌 횟수) 로 Moderate AP40 계산. kitti_eval.eval_class 와 같은 규칙."""
    total_valid = float((p["num_valid"] * w).sum())
    if total_valid == 0:
        return float("nan")
    scores = np.repeat(p["tp_sc"], w[p["tp_img"]])
    thresholds = np.array(get_thresholds(list(scores), total_valid))
    precision = np.zeros(N_SAMPLE_PTS)
    if len(thresholds):
        keep = p["U"][None, :] >= thresholds[:, None]
        wi = w[p["IMG"]]
        tp = (keep * (wi * p["DTP"])).sum(1)
        fp = (keep * (wi * p["DFP"])).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        precision[:len(thresholds)] = prec
        for i in range(len(thresholds)):
            precision[i] = precision[i:].max()
    return precision[1:].sum() / 40 * 100


def run(pred_dirs, label_dir, ids, n=200, seed=0, check=True):
    """pred_dirs: {이름: 예측 폴더}. 반환: {이름: {클래스/mAP: (원래 점수, 부트스트랩 점수 배열)}}"""
    label_dir = Path(label_dir)
    gts = [read_kitti_file(label_dir / f"{i}.txt", False) for i in ids]
    rng = np.random.default_rng(seed)
    weights = [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(n)]
    ones = np.ones(len(ids), dtype=int)
    out = {}
    for name, pred_dir in pred_dirs.items():
        dets = [read_kitti_file(Path(pred_dir) / f"{i}.txt", True) for i in ids]
        res = {}
        for cls in CLASSES:
            p = prepare_class(gts, dets, cls)
            full = ap_from_weights(p, ones)
            if check:
                ref = eval_class(gts, dets, cls, DIFF)
                assert abs(full - ref) < 1e-6, f"{name} {cls}: 빠른 계산 {full} != kitti_eval {ref}"
            res[cls] = (full, np.array([ap_from_weights(p, w) for w in weights]))
        res["mAP"] = (float(np.mean([res[c][0] for c in CLASSES])),
                      np.mean([res[c][1] for c in CLASSES], axis=0))
        out[name] = res
        print(f"  {name}: 채점 끝")
    return out


def report(out):
    keys = CLASSES + ["mAP"]
    names = list(out)
    print("\n[dev Moderate AP40: 원래 점수 (부트스트랩 95% 구간, ±표준편차)]")
    for name in names:
        cells = []
        for k in keys:
            full, b = out[name][k]
            lo, hi = np.percentile(b, [2.5, 97.5])
            cells.append(f"{k} {full:.2f} ({lo:.2f}~{hi:.2f}, ±{b.std():.2f})")
        print(f"- {name}\n    " + "\n    ".join(cells))
    if len(names) > 1:
        base = names[0]
        print(f"\n[차이: 모델 − {base} (같은 가상 dev 끼리 비교)]")
        for name in names[1:]:
            print(f"- {name}")
            for k in keys:
                d = out[name][k][1] - out[base][k][1]
                lo, hi = np.percentile(d, [2.5, 97.5])
                verdict = "구분 안 됨" if lo <= 0 <= hi else ("좋아짐" if lo > 0 else "나빠짐")
                print(f"    {k:<10} {out[name][k][0] - out[base][k][0]:+.2f}  (95% 구간 {lo:+.2f}~{hi:+.2f}, "
                      f"좋아졌을 확률 {(d > 0).mean() * 100:.0f}%)  → {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ids", required=True, help="사진 id 목록 txt (한 줄에 하나)")
    ap.add_argument("--pred", action="append", required=True, help="이름=예측폴더 (여러 번). 첫 번째가 기준")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ids = [Path(l.strip()).stem for l in Path(a.ids).read_text().splitlines() if l.strip()]
    pred_dirs = dict(p.split("=", 1) for p in a.pred)
    report(run(pred_dirs, a.label, ids, a.n, a.seed))


if __name__ == "__main__":
    main()
