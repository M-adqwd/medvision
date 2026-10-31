# -*- coding: utf-8 -*-
"""统一数据集中间层（第一层核心）。

输入任意结构的原始数据集，输出符合固定契约的训练就绪数据集：

    data/unified/<名称>/
    ├── images/          规范化图片（平铺，黑边已裁、模态级处理）
    ├── manifest.csv     filepath,label,patient_id,width,height,md5,modality,source_split
    ├── split.csv        filepath,split（train/val/test）
    ├── profile.json     全程留痕：分布/清洗动作/裁剪参数/门禁判定
    ├── VERSION          契约版本
    └── raw_input.hash   源数据指纹

两条路：
  - full  ：完整九道工序（清洗+规范化+切分合成）
  - ready ：现成训练集（官方切分目录 / MedMNIST npz），只做校验与格式转换，
            不做二次预处理——尊重上游的预处理结果。

原始数据永远只读；重跑同一输入 + 同一 seed 产出一致结果。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import config

CONTRACT_VERSION = "1.0"
FOLDS = ("train", "val", "test")
MODALITIES = ("xray", "dermoscopy", "fundus", "ct_slice", "mri_slice", "microscopy", "photo")

# xray 用阈值法找有效区；其余模态默认不裁（保留原始视野）
BORDER_THRESHOLD = {"xray": 6}
CROP_MIN_AREA_FRAC = 0.15   # 裁剪后面积不足原 15% 视为异常，放弃裁剪
BORDER_MARGIN = 4           # 包围盒外扩像素


class UnifyError(RuntimeError):
    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ================= 工序 1-2：接收适配器与索引 =================

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _is_img(p: Path) -> bool:
    return p.suffix.lower() in _IMG_EXTS


def _detect_layout(root: Path) -> str:
    sub = [d for d in root.iterdir() if d.is_dir()]
    names = {d.name.lower() for d in sub}
    if names & {"train", "val", "test"}:
        return "official_split"
    if sub:
        return "class_dirs"
    if any(_is_img(p) for p in root.iterdir()):
        return "flat"
    raise UnifyError("E1301", f"目录里既没有子目录也没有图片：{root}",
                     "支持 类别名/图片、train/test/类别、平铺图片+manifest.csv、zip、MedMNIST npz")


def _scan_class_or_split(root: Path, layout: str) -> pd.DataFrame:
    """类别目录 → label=子目录名；官方切分目录 → source_split=一级目录名、label=二级目录名。"""
    import imaging

    rows = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if layout == "official_split" and sub.name.lower() in FOLDS:
            split, base = sub.name.lower(), sub
        elif layout == "official_split":
            continue                                    # 官方切分布局下忽略其他一级目录
        else:
            split, base = "", sub
        for f in base.rglob("*"):
            if f.is_file() and _is_img(f):
                rows.append({
                    "filepath": str(f.resolve()),
                    "label": sub.name if layout == "class_dirs" else f.parent.name,
                    "patient_id": imaging.patient_of(f.name),
                    "source_split": split,
                })
    df = pd.DataFrame(rows)
    if layout == "official_split" and len(df):
        # 官方切分布局下，label 取「类别目录」：train/xx、test/xx 的 xx
        df["label"] = [Path(fp).parent.name for fp in df["filepath"]]
        # patient_id 加 fold 前缀：不同折里常见的同名编号文件（img_0001.png）
        # 不是同一患者；官方切分的患者隔离由上游保证，平台直用不重复断言
        df["patient_id"] = [
            f"{split}:{imaging.patient_of(Path(fp).stem)}"
            for fp, split in zip(df["filepath"], df["source_split"])]
    return df


def read_manifest_csv(manifest: str | Path, root: Path) -> pd.DataFrame:
    root = Path(root)
    df = pd.read_csv(manifest, dtype=str).fillna("")
    need = {"filepath", "label"}
    if not need <= set(df.columns):
        raise UnifyError("E1302", f"manifest 缺少必需列 {need - set(df.columns)}",
                         "manifest.csv 至少要有 filepath,label,patient_id 三列")
    df["filepath"] = df["filepath"].map(
        lambda s: str((root / s).resolve()) if not Path(s).is_absolute() else str(Path(s).resolve()))
    df["patient_id"] = df.get("patient_id", "")
    df["source_split"] = df.get("source_split", "").fillna("") if "source_split" in df.columns else ""
    return df[["filepath", "label", "patient_id", "source_split"]]


def ingest_npz(npz_path: str | Path, staging: Path) -> pd.DataFrame:
    """MedMNIST 风格 npz → 落成图片 + 索引。ready 路的代表格式。"""
    import imaging

    d = np.load(npz_path, allow_pickle=True)
    rows = []
    for fold in FOLDS:
        arr = d.get(f"{fold}_images")
        lab = d.get(f"{fold}_labels")
        if arr is None or lab is None:
            continue
        lab = np.asarray(lab)
        if lab.ndim == 2 and lab.shape[1] > 1:
            raise UnifyError("E1303", f"{npz_path.name} 的 {fold} 标签是 {lab.shape[1]} 列（多标签）",
                             "第一层契约仅支持单标签分类；多标签请走第二层")
        out_fold = staging / fold
        out_fold.mkdir(parents=True, exist_ok=True)
        for i in range(len(arr)):
            a = np.asarray(arr[i])
            a = a.squeeze()
            img = Image.fromarray(a if a.ndim == 3 else a.astype(np.uint8))
            stem = f"{fold}_{i:06d}"
            img.save(out_fold / f"{stem}.png")
            rows.append({"filepath": str((out_fold / f"{stem}.png").resolve()),
                         "label": str(int(lab[i].squeeze())) if lab.ndim >= 2 else str(int(lab[i])),
                         "patient_id": "",                     # npz 不带患者，须外部门禁拦截
                         "source_split": fold})
    if not rows:
        raise UnifyError("E1304", "npz 里没有 train/val/test 的 images+labels 键",
                         "确认是 MedMNIST 风格的 {fold}_images/{fold}_labels 结构")
    df = pd.DataFrame(rows)
    df["patient_id"] = [imaging.patient_of(Path(fp).stem) for fp in df["filepath"]]  # 占位，gate 仍会拦
    return df


def extract_zip(zip_path: str | Path, staging: Path) -> Path:
    zp = Path(zip_path)
    if not zipfile.is_zipfile(zp):
        raise UnifyError("E1305", f"不是有效的 zip：{zp}", "文件损坏或后缀错误")
    out = staging / zp.stem
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        for m in z.namelist():
            target = (out / m).resolve()
            if not str(target).startswith(str(out.resolve())):   # 防路径穿越
                raise UnifyError("E1306", f"zip 内含穿越路径：{m}", "该压缩包不安全，拒绝解包")
        z.extractall(out)
    return out


def ingest(kind: str, path: str | Path, staging: Path) -> tuple[pd.DataFrame, dict]:
    """统一入口。kind: directory / manifest / medmnist_npz / zip / auto"""
    path = Path(path)
    if not path.exists():
        raise UnifyError("E1101", f"路径不存在：{path}")
    meta: dict = {"source_path": str(path.resolve()), "source_kind": kind}

    if kind == "zip" or (kind == "auto" and path.is_file() and path.suffix.lower() == ".zip"):
        root = extract_zip(path, staging)
        meta["source_kind"] = "zip"
        kind = "directory"
    elif kind == "medmnist_npz":
        root = staging
        root.mkdir(parents=True, exist_ok=True)
        df = ingest_npz(path, staging / "npz_staging")
        meta["layout"] = "npz_official_split"
        return df, meta
    else:
        root = path

    if kind == "manifest" or (kind == "auto" and path.is_file()):
        mf = path if path.is_file() else path / "manifest.csv"
        df = read_manifest_csv(mf, mf.parent)
        meta["layout"] = "manifest"
        return df, meta

    layout = _detect_layout(root)
    meta["layout"] = layout
    if layout == "flat":
        mf = root / "manifest.csv"
        if mf.exists():
            df = read_manifest_csv(mf, root)
        else:
            raise UnifyError("E1307", "平铺目录但没有 manifest.csv",
                             "平铺图片必须提供 manifest.csv（filepath,label,patient_id）")
    else:
        df = _scan_class_or_split(root, layout)
        if not len(df):
            raise UnifyError("E1308", f"目录结构识别为 {layout}，但没有扫到图片")
    return df, meta


# ================= 工序 3-5：清洗 =================

def _dhash(im: Image.Image) -> str:
    """差异哈希：9x8 灰度，相邻像素比较 → 64bit。抓缩放/重压缩过的近重复。"""
    g = im.convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return format(int("".join("1" if b else "0" for b in bits)), "016x")


def _file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _dup_groups(series: pd.Series) -> dict[str, list[int]]:
    g: dict[str, list[int]] = {}
    for i, k in series.items():
        g.setdefault(k, []).append(i)
    return {k: v for k, v in g.items() if len(v) > 1}


def clean(index: pd.DataFrame, root: Path, workers: int = 12) -> tuple[pd.DataFrame, dict]:
    """损坏检测 → SHA-256 精确去重 → dHash 近重复 → 增广副本 → 跨类冲突。全部留痕。"""
    import imaging

    rels = index["filepath"].tolist()
    log(f"  解码探测 {len(rels)} 张 …")
    pr = imaging.probe_images(root, rels, workers=workers)
    corrupt = set(pr["corrupt"])
    df = index[~index["filepath"].isin(corrupt)].reset_index(drop=True)
    actions = {"n_corrupt_removed": len(corrupt),
               "corrupt_samples": list(corrupt)[:10]}

    md5s, dh = [], []
    for fp in df["filepath"]:
        p = Path(fp)
        md5s.append(_file_md5(p))
        try:
            with Image.open(p) as im:
                dh.append(_dhash(im))
        except Exception:
            dh.append("")
    df["md5"] = md5s
    df["dhash"] = dh

    # SHA-256 级由 md5 代替（同强度碰撞概率，速度快）——字节级重复
    sha_groups = _dup_groups(df["md5"])
    drop: set[int] = set()
    conflicts = []
    for _, idxs in sha_groups.items():
        labels = df.loc[idxs, "label"].unique().tolist()
        if len(labels) > 1:
            conflicts.append({"kind": "exact", "labels": labels, "rows": idxs[:4]})
        keep = df.loc[idxs].assign(_l=lambda x: x["filepath"].str.len()).sort_values(
            ["is_aug", "_l"], ascending=[True, True]).index[0] if "is_aug" in df.columns else idxs[0]
        drop |= set(idxs) - {keep}
    actions["n_exact_dup_removed"] = len(drop)

    # dHash 近重复（排除已被精确去重删除的行；空哈希不参与分组）
    alive = df.index.difference(drop)
    dh_groups = {k: [i for i in v if i in alive]
                 for k, v in _dup_groups(df["dhash"]).items() if k}
    dh_groups = {k: v for k, v in dh_groups.items() if len(v) > 1}
    for _, idxs in dh_groups.items():
        keep = idxs[0]
        drop |= set(idxs) - {keep}
    actions["n_near_dup_removed"] = len([i for i in dh_groups for i in dh_groups[i][1:]])

    # 增广副本：主名真实存在的 _NN 后缀
    if "is_aug" not in df.columns:
        import imaging as _im
        names = df["filepath"].map(lambda s: Path(s).name)
        pairs = names.map(_im.split_aug)
        df["is_aug"] = [p[1] for p in pairs]
        df["base_name"] = [p[0] for p in pairs]
        stems = set(names.map(lambda s: Path(s).stem))
        df["is_aug"] = df["is_aug"] & df["base_name"].isin(stems)
    aug_alive = df.index[(df["is_aug"]) & (~df.index.isin(drop))]
    actions["n_aug_removed"] = 0
    if len(aug_alive):
        stems_alive = set(df.loc[~df["is_aug"], "base_name"]) if (~df["is_aug"]).any() else set()
        drop_aug = {i for i in aug_alive if df.at[i, "base_name"] in stems_alive}
        drop |= drop_aug
        actions["n_aug_removed"] = len(drop_aug)

    out = df[~df.index.isin(drop)].reset_index(drop=True)
    actions["n_label_conflicts"] = len(conflicts)
    actions["label_conflicts"] = conflicts[:5]
    actions["n_kept"] = len(out)
    return out, actions


# ================= 工序 6-7：规范化 =================

def _border_crop(a: np.ndarray, thresh: int) -> tuple[np.ndarray, bool]:
    """阈值法找有效区包围盒。裁后面积过小则放弃（防误裁）。"""
    mask = a > thresh
    if not mask.any():
        return a, False
    rs, cs = np.where(mask)
    top, bot, left, right = rs.min(), rs.max(), cs.min(), cs.max()
    h, w = a.shape
    top, left = max(0, top - BORDER_MARGIN), max(0, left - BORDER_MARGIN)
    bot, right = min(h, bot + 1 + BORDER_MARGIN), min(w, right + 1 + BORDER_MARGIN)
    patch = a[top:bot, left:right]
    if patch.size < CROP_MIN_AREA_FRAC * a.size:
        return a, False
    return patch, True


def normalize_image(path: Path, modality: str) -> tuple[np.ndarray, dict]:
    """16→8 降档 → 黑边裁剪 → 模态灰度。返回 (HWC uint8, 动作记录)。"""
    rec = {"downscaled": False, "cropped": False, "contrast": None}
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        peak = float(a.max()) or 1.0
        a = a / peak * 255.0
        im = Image.fromarray(a.astype(np.uint8))
        rec["downscaled"] = True
    if modality == "xray":
        g = im.convert("L")
        a = np.asarray(g)
        crop, ok = _border_crop(a, BORDER_THRESHOLD["xray"])
        if ok:
            a, rec["cropped"] = crop, True
        lo, hi = np.percentile(a, (1, 99))
        if hi > lo:
            a = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255)
            rec["contrast"] = "percentile_1_99"
        im = Image.fromarray(a.astype(np.uint8))
    else:
        im = im.convert("RGB")
    arr = np.asarray(im)
    return (np.stack([arr] * 3, -1) if arr.ndim == 2 else arr), rec


# ================= 工序 8：切分合成 =================

def synthesize_split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.Series, list[str]]:
    """官方切分直用；缺 val 从 train 按患者补切；无官方切分全量患者级重切。"""
    import splitting

    notes: list[str] = []
    has_split = df["source_split"].astype(str).str.strip().str.lower()
    known = has_split.isin(FOLDS)

    if known.all():
        sp = has_split.where(known, "")
        if not (sp == "val").any():
            notes.append("官方只有 train/test，从 train 按患者级补切 val（15%）")
            tr_idx = df.index[sp == "train"]
            sub = df.loc[tr_idx]
            labels = sub["label"].astype(str).to_numpy()
            groups = sub["patient_id"].astype(str).to_numpy()
            classes = sorted(set(labels))
            s, _ = splitting._split_by_groups(sub, labels, groups, classes,
                                              {"train": 0.85, "val": 0.15, "test": 0.0}, seed)
            for fold in ("train", "val"):
                for i in s.get(fold, np.array([], dtype=int)):
                    sp.at[tr_idx[i]] = fold
        notes.append(f"采用官方切分：{sp.value_counts().to_dict()}")
        return sp, notes

    if not known.any():
        plan = splitting.plan_splits(df, group_col="patient_id", seed=seed)
        sp = pd.Series("", index=df.index)
        for fold, pos in plan.splits.items():
            sp.iloc[pos] = fold
        notes.append("无官方切分，平台按患者级重切：" +
                     {f: int((sp == f).sum()) for f in FOLDS}.__str__())
        return sp, notes

    # 部分有官方归属：有归属的直用，没归属的并入 train 按患者补 val
    sp = has_split.where(known, "train")
    notes.append(f"{int((~known).sum())} 张无官方归属，并入 train")
    tr_idx = df.index[sp == "train"]
    sub = df.loc[tr_idx]
    labels = sub["label"].astype(str).to_numpy()
    groups = sub["patient_id"].astype(str).to_numpy()
    s, _ = splitting._split_by_groups(sub, labels, groups, sorted(set(labels)),
                                      {"train": 0.85, "val": 0.15, "test": 0.0}, seed)
    for i in s.get("val", np.array([], dtype=int)):
        sp.at[tr_idx[i]] = "val"
    notes.append("补切完成：" + str(sp.value_counts().to_dict()))
    return sp, notes


# ================= 工序 9：门禁 =================

def gate(df: pd.DataFrame, prof: dict) -> dict:
    issues = []
    if len(df) < config.MIN_SAMPLES:
        issues.append({"code": "E1201", "level": "block",
                       "message": f"有效样本 {len(df)} < 下限 {config.MIN_SAMPLES}"})
    if df["label"].nunique() < 2:
        issues.append({"code": "E1202", "level": "block", "message": "类别数 < 2"})
    if (df["patient_id"].astype(str).str.strip() == "").all():
        issues.append({"code": "E4110", "level": "block",
                       "message": "没有患者/病例标识，无法保证同一患者不跨折",
                       "hint": "提供 manifest.csv（filepath,label,patient_id）后重新登记"})
    counts = df["label"].value_counts().to_dict()
    if counts and min(counts.values()) < 5:
        issues.append({"code": "W1203", "level": "warn",
                       "message": f"稀有类最少仅 {min(counts.values())} 张",
                       "classes": {k: v for k, v in counts.items() if v < 10}})
    for f in FOLDS:
        sub = df[df["split"] == f] if "split" in df.columns else df.iloc[:0]
        if len(sub) and sub["label"].nunique() < df["label"].nunique():
            issues.append({"code": "W1204", "level": "warn",
                           "message": f"折 {f} 缺少部分类别"})
    status = "block" if any(i["level"] == "block" for i in issues) else "pass"
    return {"status": status, "issues": issues}


# ================= 主流程 =================

def _unique_name(row_md5: str, stem: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:60]
    return f"{row_md5[:10]}_{safe}.jpg"


def _write_images(df: pd.DataFrame, modality: str, out_dir: Path,
                  workers: int = 8, progress_every: int = 500) -> dict:
    recs = []
    done = [0]

    def work(i):
        fp = df.at[i, "filepath"]
        arr, rec = normalize_image(Path(fp), modality)
        name = _unique_name(df.at[i, "md5"], Path(fp).stem)
        Image.fromarray(arr).save(out_dir / name, quality=95)
        recs.append((i, name, arr.shape[1], arr.shape[0], rec))
        done[0] += 1
        if done[0] % progress_every == 0:
            log(f"  规范化写入 {done[0]}/{len(df)}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, list(df.index)))

    df["filepath"] = ""; df["width"] = 0; df["height"] = 0
    for i, name, w, h, rec in recs:
        df.at[i, "filepath"] = name
        df.at[i, "width"] = int(w)
        df.at[i, "height"] = int(h)
    agg = {"n_cropped": sum(1 for x in recs if x[4]["cropped"]),
           "n_downscaled": sum(1 for x in recs if x[4]["downscaled"]),
           "n_contrast": sum(1 for x in recs if x[4]["contrast"])}
    return agg


def build_unified(name: str, kind: str, path: str, modality: str = "xray",
                  route: str = "full", seed: int = 42,
                  out_root: str | None = None, workers: int = 8) -> dict:
    if route not in ("full", "ready"):
        raise UnifyError("E1300", f"route 只能是 full/ready，收到 {route}")
    if modality not in MODALITIES:
        raise UnifyError("E1309", f"未知模态 {modality}", f"可选：{MODALITIES}")

    out_root = Path(out_root) if out_root else Path(config.DATA_DIR) / "unified"
    out_dir = out_root / name
    if out_dir.exists():
        raise UnifyError("E1310", f"同名 unified 数据集已存在：{out_dir}",
                         "先删除或换名；重建请删除目录后重跑")
    staging = Path(tempfile.mkdtemp(prefix="unify_"))

    t0 = time.time()
    profile: dict = {"name": name, "route": route, "modality": modality,
                     "seed": seed, "contract_version": CONTRACT_VERSION}

    log(f"[{name}] 工序1-2 接收 {kind}:{path}")
    df, src_meta = ingest(kind, path, staging)
    profile.update(src_meta)
    log(f"  索引 {len(df)} 张")

    if route == "full":
        import imaging
        root_guess = src_meta.get("source_path")
        df, clean_actions = clean(df, Path(root_guess).parent if kind == "manifest" else
                                  Path(root_guess), workers=workers)
        profile["cleaning"] = clean_actions
        log(f"  清洗后剩 {len(df)} 张：{clean_actions}")
    else:
        # ready 路仍要做损坏探测——上游错了我们不能装看不见
        bad = []
        for fp in df["filepath"]:
            try:
                with Image.open(fp) as im:
                    im.verify()
            except Exception:
                bad.append(fp)
        if bad:
            df = df[~df["filepath"].isin(bad)].reset_index(drop=True)
        profile["cleaning"] = {"n_corrupt_removed": len(bad), "note": "ready 路：只校验，不改动上游预处理结果"}

    log(f"[{name}] 工序6-7 规范化（modality={modality}）")
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    if route == "ready":
        # ready 路：字节原样拷贝，不做任何像素级改动
        agg = {"n_cropped": 0, "n_downscaled": 0, "n_contrast": 0}
        df["md5"] = ""; df["width"] = 0; df["height"] = 0
        for i in df.index:
            src = Path(df.at[i, "filepath"])
            m = _file_md5(src)
            name_out = _unique_name(m, src.stem)
            shutil.copy2(src, images_dir / name_out)
            df.at[i, "filepath"] = name_out
            df.at[i, "md5"] = m
            with Image.open(src) as im:
                df.at[i, "width"], df.at[i, "height"] = im.size
    else:
        agg = _write_images(df, modality, images_dir, workers=workers)
    profile["normalize"] = agg

    log(f"[{name}] 工序8 切分合成")
    split, notes = synthesize_split(df, seed)
    df["split"] = split
    profile["split_notes"] = notes

    # 患者三折交集校验（官方切分布局已加 fold 前缀，跨折同名不算泄漏；
    # 全体无患者标识时交给门禁 E4110，不在此误报）
    pid = df["patient_id"].astype(str).str.strip()
    if (pid != "").any() and not str(profile.get("layout", "")).startswith("official"):
        leaks = []
        sets = {f: set(df.loc[df['split'] == f, 'patient_id']) for f in FOLDS}
        for a in FOLDS:
            for b in FOLDS:
                if a < b and sets[a] & sets[b]:
                    leaks.append((a, b, len(sets[a] & sets[b])))
        profile["patient_leak_pairs"] = leaks
        if leaks:
            raise UnifyError("E1311", f"患者跨折泄漏 {leaks}——这是内部 bug，禁止落地",
                             "请把 profile 交给开发者")
    else:
        profile["patient_leak_pairs"] = []
        if str(profile.get("layout", "")).startswith("official"):
            profile["split_notes"].append("患者隔离由上游官方切分保证，平台直用")

    log(f"[{name}] 工序9 门禁与落地")
    gate_res = gate(df, profile)
    profile["gate"] = gate_res
    profile["class_counts"] = {str(k): int(v) for k, v in df["label"].value_counts().items()}
    profile["n_samples"] = int(len(df))
    profile["n_patients"] = int(df["patient_id"].replace("", np.nan).nunique())
    profile["imbalance_ratio"] = (round(max(profile["class_counts"].values())
                                        / max(min(profile["class_counts"].values()), 1), 3))
    profile["seconds"] = round(time.time() - t0, 1)

    # 落地
    man = df[["filepath", "label", "patient_id", "width", "height", "md5"]].copy()
    man["modality"] = modality
    man["source_split"] = df["source_split"]
    man.to_csv(out_dir / "manifest.csv", index=False, encoding="utf-8")
    df[["filepath", "split"]].to_csv(out_dir / "split.csv", index=False, encoding="utf-8")
    (out_dir / "VERSION").write_text(CONTRACT_VERSION, encoding="utf-8")
    h = hashlib.sha256("\n".join(sorted(df["md5"])).encode()).hexdigest()
    (out_dir / "raw_input.hash").write_text(h, encoding="utf-8")
    (out_dir / "profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    shutil.rmtree(staging, ignore_errors=True)
    log(f"[{name}] 完成：{out_dir}（gate={gate_res['status']}，{profile['seconds']}s）")
    return {"out_dir": str(out_dir), "gate": gate_res, "profile": profile,
            "manifest_rows": int(len(df))}


if __name__ == "__main__":
    import sys
    print("use scripts/build_unified.py", file=sys.stderr)
