"""자전거(Cyclist) 오류를 나눠 보고, 사람·자전거 헷갈림을 세고, 헷갈림을 줄이는 후처리를 만들어 본다. dev 사진만 쓴다.

1. 점수 손실 나누기 (explain_ped.py 의 자전거판): 오류 종류 하나씩을 '완벽하게 고쳤다고 치고' 자전거 Moderate AP 를 다시 계산한다.
2. 사람·자전거 헷갈림 세기 (기준 점수 이상 탐지만):
   - 자전거 정답 위에 '사람' 탐지가 있는 경우 (탄 사람만 사람으로 봄) → 자전거도 같이 찾았는지 / 못 찾았는지
   - 사람 정답 위에 '자전거' 탐지가 있는 경우
3. 사람·자전거 사이 NMS: 사람 박스가 자기보다 점수 높은 자전거 박스 안에 거의 다 들어가 있으면 지운다.
   (자전거 박스 = 사람 + 자전거라서 IoU 보다 '사람 박스가 얼마나 안에 들어가 있나'로 잰다)
   겹침 기준값마다 예측 폴더를 따로 만들어서, 03 노트북에서 부트스트랩으로 비교한다.

사용법:
    python scripts/explain_cyc.py --pred-dir /content/preds_dev/A/fp32 --labels /content/kitti/training/label_2 \
        --dev-list /content/kitti_yolo/dev.txt --out-dir <결과 폴더> --xcls-dir /content/preds_dev/A
"""

import argparse
import json
from pathlib import Path

import kitti_eval
from analyze_ped import analyze, best_iou, height, iou
from kitti_eval import MAX_OCCLUSION, MAX_TRUNCATION, MIN_HEIGHT, box_overlap, read_kitti_file

MODERATE = 1
CLS = "Cyclist"
FIXES = [
    ("loc", "박스 위치를 정확하게"),
    ("rank", "점수 순서를 정확하게 (맞는 박스가 틀린 박스보다 위)"),
    ("dup", "같은 자전거 중복 박스 지우기"),
    ("near_ign", "채점 제외 자전거 근처 박스 지우기"),
    ("on_ped", "사람을 자전거로 본 박스 지우기"),
    ("other_cls", "다른 물체를 자전거로 본 박스 지우기"),
    ("bg", "배경 오탐 지우기"),
    ("missed", "완전히 놓친 자전거 추가"),
]
XCLS_THRS = [0.6, 0.7, 0.8, 0.9]   # 사람 박스가 자전거 박스 안에 들어간 비율 기준


def is_target(g):
    return (g["name"] == CLS and g["occluded"] <= MAX_OCCLUSION[MODERATE]
            and g["truncated"] <= MAX_TRUNCATION[MODERATE] and height(g["bbox"]) > MIN_HEIGHT[MODERATE])


def classify(gts, dets):
    """자전거 탐지 하나하나를 (종류, 정답 번호)로 나눈다. 점수 높은 탐지부터 정답을 차지한다."""
    targets = [g for g in gts if is_target(g)]
    ignored = [g["bbox"] for g in gts if g["name"] == CLS and not is_target(g)]
    dontcare = [g["bbox"] for g in gts if g["name"] == "DontCare"]
    peds = [g["bbox"] for g in gts if g["name"] in ("Pedestrian", "Person_sitting")]
    others = [g["bbox"] for g in gts if g["name"] in ("Car", "Van", "Truck", "Tram", "Misc")]
    order = sorted((j for j, d in enumerate(dets) if d["name"] == CLS), key=lambda j: -dets[j]["score"])
    labels, taken = {}, set()
    for j in order:
        box = dets[j]["bbox"]
        if height(box) < MIN_HEIGHT[MODERATE]:
            continue
        ov, i = max(((iou(box, g["bbox"]), i) for i, g in enumerate(targets)), default=(0.0, -1))
        if ov > 0.5:
            labels[j] = ("dup", i) if i in taken else ("tp", i)
            taken.add(i)
        elif best_iou(box, ignored) > 0.5 or any(box_overlap(box, b, 0) > 0.5 for b in dontcare):
            continue
        elif ov >= 0.1:
            labels[j] = ("loc", i)
        elif best_iou(box, ignored) >= 0.1:
            labels[j] = ("near_ign", -1)
        elif best_iou(box, peds) >= 0.3:
            labels[j] = ("on_ped", -1)
        elif best_iou(box, others) >= 0.3:
            labels[j] = ("other_cls", -1)
        else:
            labels[j] = ("bg", -1)
    near_any = lambda g: any(iou(dets[j]["bbox"], g["bbox"]) >= 0.1 for j in order)
    missed = [g["bbox"] for i, g in enumerate(targets) if i not in taken and not near_any(g)]
    return targets, labels, taken, missed


def apply_fixes(all_gts, all_dets, kinds):
    out = []
    for gts, dets in zip(all_gts, all_dets):
        targets, labels, taken, missed = classify(gts, dets)
        new, snapped = [], set()
        for j, d in enumerate(dets):
            kind, i = labels.get(j, ("keep", -1))
            if kind == "loc" and "loc" in kinds:
                if i in taken or i in snapped:
                    continue
                snapped.add(i)
                d = {**d, "bbox": list(targets[i]["bbox"])}
            elif kind == "tp" and "rank" in kinds:
                d = {**d, "score": d["score"] + 1.0}
            elif kind in kinds and kind in ("dup", "near_ign", "on_ped", "other_cls", "bg"):
                continue
            new.append(d)
        if "missed" in kinds:
            new += [{"name": CLS, "bbox": list(b), "score": 2.0, "truncated": -1, "occluded": -1} for b in missed]
        out.append(new)
    return out


def cyc_ap(all_gts, all_dets):
    return kitti_eval.eval_class(all_gts, all_dets, CLS, MODERATE)


def best_f1_threshold(all_gts, all_dets):
    """자전거 탐지의 기준 점수: F1 이 가장 높은 점수 (analyze_ped 는 사람용이라 같은 방식으로 따로 고른다)."""
    def f1(thr):
        tp = fp = fn = 0
        for gts, dets in zip(all_gts, all_dets):
            kept = [{**d} for d in dets if d["score"] >= thr]
            targets, labels, taken, _ = classify(gts, kept)
            tp += len(taken)
            fp += sum(k not in ("tp",) for k, _ in labels.values())
            fn += len(targets) - len(taken)
        return 2 * tp / max(2 * tp + fp + fn, 1)
    return max((round(0.05 * k, 2) for k in range(1, 19)), key=f1)


def confusion(all_gts, all_dets, thr):
    """기준 점수 이상 탐지로 사람·자전거 헷갈림을 센다."""
    c = {"자전거 정답 수": 0, "자전거 위 사람 탐지 (자전거도 찾음)": 0, "자전거 위 사람 탐지 (자전거는 못 찾음)": 0,
         "사람 정답 위 자전거 탐지": 0}
    for gts, dets in zip(all_gts, all_dets):
        kept = [d for d in dets if d["score"] >= thr and height(d["bbox"]) >= MIN_HEIGHT[MODERATE]]
        ped_d = [d["bbox"] for d in kept if d["name"] == "Pedestrian"]
        cyc_d = [d["bbox"] for d in kept if d["name"] == CLS]
        for g in gts:
            if is_target(g):
                c["자전거 정답 수"] += 1
                if any(box_overlap(p, g["bbox"], 0) > 0.7 for p in ped_d):
                    found = best_iou(g["bbox"], cyc_d) > 0.5
                    c["자전거 위 사람 탐지 (자전거도 찾음)" if found else "자전거 위 사람 탐지 (자전거는 못 찾음)"] += 1
            elif g["name"] == "Pedestrian" and best_iou(g["bbox"], cyc_d) > 0.3:
                c["사람 정답 위 자전거 탐지"] += 1
    return c


def suppress_peds(dets, thr):
    """사람 박스가 점수가 더 높은 자전거 박스 안에 thr 이상 들어가 있으면 지운다."""
    cycs = [d for d in dets if d["name"] == CLS]
    return [d for d in dets if not (d["name"] == "Pedestrian" and any(
        c["score"] >= d["score"] and box_overlap(d["bbox"], c["bbox"], 0) >= thr for c in cycs))]


def write_dir(ids, all_dets, out):
    out.mkdir(parents=True, exist_ok=True)
    for image_id, dets in zip(ids, all_dets):
        (out / f"{image_id}.txt").write_text("".join(
            f"{d['name']} -1 -1 -10 {d['bbox'][0]:.2f} {d['bbox'][1]:.2f} {d['bbox'][2]:.2f} {d['bbox'][3]:.2f} "
            f"-1 -1 -1 -1000 -1000 -1000 -10 {d['score']:.6f}\n" for d in dets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", required=True, help="dev 예측 폴더 (KITTI 형식)")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--dev-list", required=True)
    parser.add_argument("--out-dir", required=True, help="결과 json 폴더")
    parser.add_argument("--xcls-dir", required=True, help="사람·자전거 사이 NMS 예측 폴더를 만들 곳 (xcls0.7 처럼 하위 폴더)")
    args = parser.parse_args()

    ids = [Path(l.strip()).stem for l in Path(args.dev_list).read_text().splitlines() if l.strip()]
    labels, pred = Path(args.labels), Path(args.pred_dir)
    all_gts = [read_kitti_file(labels / f"{i}.txt", False) for i in ids]
    all_dets = [read_kitti_file(pred / f"{i}.txt", True) for i in ids]

    base = cyc_ap(all_gts, all_dets)
    rows = [{"고친 것": text, "자전거 AP": round(ap, 2), "오르는 점수": round(ap - base, 2)}
            for kind, text in FIXES for ap in [cyc_ap(all_gts, apply_fixes(all_gts, all_dets, {kind}))]]
    every = cyc_ap(all_gts, apply_fixes(all_gts, all_dets, {k for k, _ in FIXES}))
    rows.append({"고친 것": "전부", "자전거 AP": round(every, 2), "오르는 점수": round(every - base, 2)})
    print(f"[1. 점수 손실 나누기] 지금 dev 자전거 AP {base:.2f}")
    width = max(len(r["고친 것"]) for r in rows)
    for r in rows:
        print(f"  {r['고친 것']:<{width}}  {r['자전거 AP']:7.2f}  {r['오르는 점수']:+6.2f}")

    thr = best_f1_threshold(all_gts, all_dets)
    conf = confusion(all_gts, all_dets, thr)
    ped_side = analyze(all_gts, all_dets)
    conf["사람 오탐 중 '자전거를 사람으로' (사람 기준 점수)"] = ped_side["fp_causes"]["자전거를 사람으로"]
    conf["놓친 사람 중 '자전거로 착각' (사람 기준 점수)"] = sum(r["자전거로 착각"] for r in ped_side["table"][:1])
    print(f"\n[2. 사람·자전거 헷갈림] 자전거 기준 점수 {thr}, 사람 기준 점수 {ped_side['threshold']}")
    for k, v in conf.items():
        print(f"  {k}: {v}")

    made = {}
    for t in XCLS_THRS:
        d = Path(args.xcls_dir) / f"xcls{t}"
        new = [suppress_peds(dets, t) for dets in all_dets]
        write_dir(ids, new, d)
        made[f"xcls{t}"] = str(d)
        removed = sum(len(a) - len(b) for a, b in zip(all_dets, new))
        print(f"  사람·자전거 사이 NMS {t}: 사람 박스 {removed}개 지움 → {d}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cyc_explain.json").write_text(json.dumps(
        {"base": base, "fixes": rows, "threshold": thr, "confusion": conf, "xcls_dirs": made},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
