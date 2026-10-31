"""图像数据层：扫描 → 索引 → 预检 → 画像。

这一层要回答三个问题，答不清就不许进入训练：
1. 这份数据到底是什么（几类、多少张、每类多少、多大尺寸、几个患者）
2. 有没有会让指标虚高的东西（同一患者跨折、原图与增广副本跨折、完全重复文件）
3. 能不能切成三折（每类每折够不够）

关于「增广副本」：
Kermany 原始 CXR 是 5863 张，本数据集 11712 张，多出来的是 `原文件名_数字.jpeg`
形式的离线增广副本。它们和原图共享同一个患者，若分到不同折，模型会在测试集上
遇到"训练时见过的同一张图稍微变了点"，准确率就不是真实泛化能力。
因此索引里显式标记 is_aug 与 base_name，切分时按 patient_id 分组即可一并隔离。
"""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_DIRS = {"__MACOSX", ".ipynb_checkpoints", "$RECYCLE.BIN"}

# 患者标识：Kermany 命名 NORMAL=IM-0001-0001 / NORMAL2-IM-0007-0001 /
# PNEUMONIA=person1_bacteria_1，其他公开数据集常见 PATIENT_xxx / case_xxx
# 注意顺序：NORMAL2-IM-xxx 必须排在 IM-xxx 之前，否则前缀会被截断，
# 两个来源的不同患者会被并成同一个（或反过来拆成两个）。
_PATTERNS = [
    re.compile(r"^(NORMAL\d*-IM-\d+)", re.I),
    re.compile(r"^(IM-\d+)", re.I),
    re.compile(r"^(person\d+)", re.I),
    re.compile(r"^(patient[\-_]?\d+)", re.I),
    re.compile(r"^(case[\-_]?\d+)", re.I),
    re.compile(r"^([A-Z]{2,}[\-_]\d{3,})"),
]


class ScanError(RuntimeError):
    """扫描阶段的确定性错误，属于 E1xxx 段。"""

    def __init__(self, code: str, message: str, hint: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def patient_of(filename: str) -> str:
    """从文件名推患者标识；推不出就用文件名本身（即每张图独立成组）。"""
    stem = Path(filename).stem
    for p in _PATTERNS:
        m = p.match(stem)
        if m:
            return m.group(1)
    return stem


def split_aug(filename: str) -> tuple[str, bool]:
    """识别「原图_数字」形式的离线增广副本，返回 (原始主名, 是否副本)。"""
    p = Path(filename)
    m = re.match(r"^(.+?)_(\d{2,})$", p.stem)
    if m:
        return m.group(1), True
    return p.stem, False


# ---------------- 扫描 ----------------
def _walk(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in filenames:
            if Path(fn).suffix.lower() in IMG_EXTS:
                out.append(Path(dirpath) / fn)
    return out


def scan_directory(root: Path) -> pd.DataFrame:
    """按「类别子目录」模式扫描，生成 filepath/label 两列索引。

    也兼容扁平目录 + 文件名含类别的情况（此时 label 取父目录名，父目录即根则报错）。
    """
    root = Path(root)
    if not root.exists():
        raise ScanError("E1101", f"目录不存在：{root}", "确认路径或重新上传")

    files = _walk(root)
    if not files:
        raise ScanError("E1102", "目录内没有可识别的图像文件",
                        "支持 jpg/jpeg/png/bmp/tif/webp")

    rows = []
    for f in files:
        rel = f.relative_to(root).as_posix()
        parent = f.parent.name
        label = parent if f.parent != root else "unlabeled"
        rows.append({"filepath": rel, "label": label})

    df = pd.DataFrame(rows)
    if (df["label"] == "unlabeled").all():
        raise ScanError(
            "E1103", "所有图像都在同一层目录，无法判断类别",
            "请按「类别名/图片」的目录结构组织，或提供 labels.csv")
    df = df[df["label"] != "unlabeled"].reset_index(drop=True)
    return df


def scan_zip(zip_path: Path, extract_to: Path) -> pd.DataFrame:
    """解包 zip（保留目录结构）后按目录扫描。"""
    zip_path, extract_to = Path(zip_path), Path(extract_to)
    if not zipfile.is_zipfile(zip_path):
        raise ScanError("E1104", "文件不是有效的 zip", "请重新打包上传")
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            raise ScanError("E1105", f"压缩包内文件损坏：{bad}", "重新打包")
        for name in z.namelist():
            target = (extract_to / name).resolve()
            if not str(target).startswith(str(extract_to.resolve())):
                raise ScanError("E1106", f"压缩包含目录穿越路径：{name}", "重新打包")
        z.extractall(extract_to)
    return scan_directory(extract_to)


def build_index(df: pd.DataFrame) -> pd.DataFrame:
    """补上 patient_id / base_name / is_aug 三列。

    is_aug 不能只看「有没有 _数字 后缀」：`person157_bacteria_735` 里的 735 是
    样本编号，不是副本序号。只有「去掉序号后的主名确实也在索引里」才算副本，
    否则会把一半原始图误标成增广，后续去重和统计全错。
    """
    out = df.copy()
    names = out["filepath"].map(lambda s: Path(s).name)
    out["filename"] = names
    out["patient_id"] = names.map(patient_of)
    # manifest 里已经给了 patient_id 的，以 manifest 为准：
    # 文件名推断只是兜底，公开数据集的患者/病灶标识往往只在元数据里
    if "patient_id" in df.columns:
        given = df["patient_id"].astype(str).str.strip()
        ok = ~given.isin(["", "nan", "None", "NaN"])
        out.loc[ok, "patient_id"] = given[ok]
    pairs = names.map(split_aug)
    out["base_name"] = [p[0] for p in pairs]
    looks_aug = pd.Series([p[1] for p in pairs], index=out.index)
    stems = set(names.map(lambda s: Path(s).stem))
    out["is_aug"] = looks_aug & out["base_name"].isin(stems)
    return out


def dedup(index: pd.DataFrame, dup_info: dict) -> tuple[pd.DataFrame, dict]:
    """内容完全相同的文件只保留一张，并报告跨类别冲突。

    跨类别冲突（同一张图既标 NORMAL 又标 PNEUMONIA）是标注错误，
    必须单独报出来——静默保留任意一张会让模型学到矛盾标签。
    """
    drop: set[str] = set()
    conflicts: list[dict] = []
    for g in dup_info.get("groups", []):
        files = [f for f in g["files"] if f in set(index["filepath"])]
        if len(files) <= 1:
            continue
        sub = index[index["filepath"].isin(files)]
        labels = sub["label"].unique().tolist()
        if len(labels) > 1:
            conflicts.append({"hash": g["hash"], "labels": labels, "files": files[:4]})
        # 优先保留：非增广副本 > 路径短的
        order = sub.assign(_len=sub["filepath"].str.len()).sort_values(
            ["is_aug", "_len"], ascending=[True, True])
        keep = order.iloc[0]["filepath"]
        drop |= set(files) - {keep}
    out = index[~index["filepath"].isin(drop)].reset_index(drop=True)
    return out, {"n_dropped": len(drop), "label_conflicts": conflicts}


# ---------------- 预检与画像 ----------------
def _probe_one(path: Path) -> tuple[int, int, str, str | None]:
    try:
        with Image.open(path) as im:
            return im.width, im.height, im.mode, None
    except Exception as e:  # noqa: BLE001
        return 0, 0, "", f"{type(e).__name__}: {e}"


def probe_images(root: Path, rels: list[str], workers: int = 12) -> dict:
    """读文件头拿尺寸/通道，不解码像素（11712 张约 10 秒）。

    顺带把打不开的文件记为损坏——这是最常见也最容易被忽略的上传问题。
    """
    root = Path(root)

    def job(rel: str):
        w, h, mode, err = _probe_one(root / rel)
        return rel, w, h, mode, err

    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(job, rels))

    corrupt = [r[0] for r in res if r[4]]
    sizes = Counter((r[1], r[2]) for r in res if not r[4])
    modes = Counter(r[3] for r in res if not r[4])
    sides = [min(r[1], r[2]) for r in res if not r[4] and r[1] and r[2]]
    return {
        "corrupt": corrupt,
        "sizes": sizes,
        "modes": modes,
        "min_side": min(sides) if sides else 0,
        "median_side": int(pd.Series(sides).median()) if sides else 0,
        "max_side": max(sides) if sides else 0,
        "n_probed": len(res),
    }


def _file_hash(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def detect_duplicates(root: Path, rels: list[str]) -> dict:
    """精确重复检测：先按文件大小分组，只对同尺寸组内做哈希。

    11712 张里若大量文件大小相同（增广副本常常是），仍会算哈希，
    但按大小预筛能把绝大多数唯一文件排除在 IO 之外。
    """
    root = Path(root)
    by_size: dict[int, list[str]] = defaultdict(list)
    for rel in rels:
        try:
            by_size[(root / rel).stat().st_size].append(rel)
        except OSError:
            continue

    groups, hashed = [], 0
    for size, items in by_size.items():
        if len(items) < 2:
            continue
        seen: dict[str, list[str]] = defaultdict(list)
        for rel in items:
            try:
                seen[_file_hash(root / rel)].append(rel)
                hashed += 1
            except OSError:
                continue
        for h, same in seen.items():
            if len(same) > 1:
                groups.append({"hash": h, "files": same, "size": size})
    return {
        "groups": groups,
        "n_dup_files": sum(len(g["files"]) - 1 for g in groups),
        "n_hashed": hashed,
    }


def profile(root: Path, index: pd.DataFrame, check_dups: bool = True,
            probed: dict | None = None, dups: dict | None = None) -> dict:
    """完整画像：类别、尺寸、损坏、重复、患者、增广副本、失衡程度。

    probed / dups 可由调用方预先算好传入，避免同一份数据被解码两遍。
    """
    root = Path(root)
    rels = index["filepath"].tolist()
    pr = probed or probe_images(root, rels)

    corrupt_set = set(pr["corrupt"])
    clean = index[~index["filepath"].isin(corrupt_set)]

    counts = clean["label"].value_counts().to_dict()
    counts = {str(k): int(v) for k, v in counts.items()}
    vals = [v for v in counts.values() if v > 0]
    ratio = (max(vals) / min(vals)) if vals and min(vals) > 0 else None

    patients = clean.groupby("label")["patient_id"].nunique().to_dict()
    patients = {str(k): int(v) for k, v in patients.items()}

    dup = dups or (detect_duplicates(root, rels) if check_dups
                   else {"groups": [], "n_dup_files": 0, "n_hashed": 0})

    # 增广副本：base_name 在索引中出现多次且至少一个是 is_aug
    base_counts = clean["base_name"].value_counts()
    aug_bases = set(clean.loc[clean["is_aug"], "base_name"])
    multi = {b for b in aug_bases if base_counts.get(b, 0) > 1}

    sizes = [{"w": w, "h": h, "n": n} for (w, h), n in pr["sizes"].most_common(8)]
    modes = [{"mode": m, "n": n} for m, n in pr["modes"].most_common()]

    return {
        "n_samples": int(len(clean)),
        "n_classes": int(len(counts)),
        "class_counts": counts,
        "imbalance_ratio": round(ratio, 3) if ratio else None,
        "n_patients": int(clean["patient_id"].nunique()),
        "patients_per_class": patients,
        "modes": modes,
        "top_sizes": sizes,
        "min_side": pr["min_side"],
        "median_side": pr["median_side"],
        "max_side": pr["max_side"],
        "n_corrupt": len(corrupt_set),
        "corrupt_ratio": round(len(corrupt_set) / max(len(index), 1), 4),
        "corrupt_samples": pr["corrupt"][:10],
        "n_duplicate_files": dup["n_dup_files"],
        "duplicate_groups": len(dup["groups"]),
        "duplicate_samples": [g["files"][:4] for g in dup["groups"][:5]],
        "n_augmented": int(clean["is_aug"].sum()),
        "n_aug_bases_multi": len(multi),
    }


def gate(prof: dict) -> dict:
    """数据门禁（G0+G1）：只判「能不能进训练」，不判好坏。"""
    issues: list[dict] = []

    if prof["n_samples"] < config.MIN_SAMPLES:
        issues.append({"code": "E1201", "level": "block",
                       "message": f"有效样本仅 {prof['n_samples']} 张，少于下限 {config.MIN_SAMPLES}",
                       "hint": "补充数据，或用数据增强/迁移学习在更大数据集上预训练"})
    if prof["n_classes"] < 2:
        issues.append({"code": "E1202", "level": "block",
                       "message": f"只有 {prof['n_classes']} 个类别，无法训练分类模型",
                       "hint": "至少需要两类（如 正常/异常）"})

    small = {k: v for k, v in prof["class_counts"].items() if v < config.MIN_PER_CLASS}
    if small:
        issues.append({"code": "E1203", "level": "block",
                       "message": f"以下类别样本不足 {config.MIN_PER_CLASS}：{small}",
                       "hint": "合并同类或补充数据；稀有类在三折里无法同时出现，指标不可信"})

    if prof["corrupt_ratio"] > config.MAX_CORRUPT_RATIO:
        issues.append({"code": "E1204", "level": "block",
                       "message": f"损坏图像 {prof['n_corrupt']} 张（{prof['corrupt_ratio']:.1%}），超过上限 {config.MAX_CORRUPT_RATIO:.0%}",
                       "hint": "删除损坏文件后重新索引，示例见 corrupt_samples"})
    elif prof["n_corrupt"]:
        issues.append({"code": "W1204", "level": "warn",
                       "message": f"损坏图像 {prof['n_corrupt']} 张，已自动排除",
                       "hint": "建议清理源数据"})

    if prof["min_side"] and prof["min_side"] < config.MIN_SIDE:
        issues.append({"code": "W1205", "level": "warn",
                       "message": f"最小图像短边 {prof['min_side']}px，低于 {config.MIN_SIDE}px",
                       "hint": "过小的图会丢失病灶细节，考虑放大或剔除"})

    if prof["n_duplicate_files"]:
        issues.append({"code": "W1206", "level": "warn",
                       "message": f"存在 {prof['n_duplicate_files']} 个内容完全重复的文件（{prof['duplicate_groups']} 组）",
                       "hint": "重复文件若跨折会造成泄漏，切分时已按患者分组隔离；建议去重"})

    conflicts = (prof.get("dedup") or {}).get("label_conflicts") or []
    if conflicts:
        issues.append({"code": "E1211", "level": "block",
                       "message": f"{len(conflicts)} 组相同图像被标成了不同类别，标注存在冲突",
                       "hint": "同一张片子不可能既是正常又是肺炎，需人工裁定后重新索引"})

    dropped = (prof.get("dedup") or {}).get("n_dropped") or 0
    if dropped:
        issues.append({"code": "I1212", "level": "info",
                       "message": f"已自动去掉 {dropped} 个内容完全重复的文件，索引保留 {prof['n_samples']} 张",
                       "hint": "去重只删索引记录，源文件未改动"})

    if prof["n_augmented"]:
        issues.append({"code": "I1207", "level": "info",
                       "message": f"检测到 {prof['n_augmented']} 张疑似离线增广副本（原文件名+序号）",
                       "hint": "已按患者分组隔离，不会跨折；若要纯净指标可在训练时排除副本"})

    ratio = prof["imbalance_ratio"]
    if ratio and ratio >= config.IMBALANCE_SEVERE_RATIO:
        issues.append({"code": "W1208", "level": "warn",
                       "message": f"类别失衡比 {ratio:.1f}:1，严重失衡",
                       "hint": "主指标自动切换为 macro-F1；训练启用类别权重；报告必须并列多数类基线"})
    elif ratio and ratio >= config.IMBALANCE_WARN_RATIO:
        issues.append({"code": "I1209", "level": "info",
                       "message": f"类别失衡比 {ratio:.1f}:1",
                       "hint": "已启用类别权重"})

    if prof["n_patients"] <= prof["n_samples"] * 0.5 and prof["n_patients"] > 1:
        issues.append({"code": "I1210", "level": "info",
                       "message": f"识别到 {prof['n_patients']} 个患者，样本/患者比 {prof['n_samples'] / prof['n_patients']:.1f}",
                       "hint": "将按患者分组切分，避免同一患者跨折造成指标虚高"})

    blocks = [i for i in issues if i["level"] == "block"]
    warns = [i for i in issues if i["level"] == "warn"]
    status = "needs_fix" if blocks else ("warn" if warns else "pass")
    return {"status": status, "issues": issues, "codes": [i["code"] for i in issues]}


def read_manifest(manifest: str | Path, root: Path) -> pd.DataFrame:
    """读 manifest.csv → 索引原始表。

    约定三列：filepath（相对 root 或绝对路径）、label、patient_id。
    patient_id 缺失就当作没提供——切分时会被门禁挡住，这是故意的。
    """
    p = Path(manifest)
    if not p.exists():
        raise ScanError("E1107", f"manifest 不存在：{p}", "检查路径")
    try:
        df = pd.read_csv(p, dtype=str)
    except Exception as e:  # noqa: BLE001
        raise ScanError("E1108", f"manifest 解析失败：{e}", "确认是 UTF-8 编码的 CSV") from e
    cols = {c.strip().lower(): c for c in df.columns}
    if "filepath" not in cols or "label" not in cols:
        raise ScanError("E1109", "manifest 缺少 filepath 或 label 列",
                        f"当前列：{list(df.columns)}")
    out = pd.DataFrame({
        "filepath": df[cols["filepath"]].fillna("").str.strip(),
        "label": df[cols["label"]].fillna("").str.strip(),
    })
    pid_col = cols.get("patient_id") or cols.get("patient") or cols.get("lesion_id")
    if pid_col:
        out["patient_id"] = df[pid_col].fillna("").astype(str).str.strip()
    out = out[(out["filepath"] != "") & (out["label"] != "")].reset_index(drop=True)

    # 路径统一成相对 root 的形式，索引换机器也能用
    def rel(s: str) -> str:
        f = Path(s)
        if f.is_absolute():
            try:
                return f.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                return f.as_posix()
        return s.replace("\\", "/").lstrip("./")

    out["filepath"] = out["filepath"].map(rel)
    missing = [f for f in out["filepath"] if not (root / f).exists()]
    if missing:
        raise ScanError("E1110",
                        f"{len(missing)} 个文件在 {root} 下找不到（示例：{missing[:3]}）",
                        "manifest 的 filepath 需相对图像根目录")
    return out


def register(name: str, root: str | Path, task: str = "image_classification",
             notes: str = "", deduplicate: bool = True,
             manifest: str | Path | None = None) -> dict:
    """一站式：扫描 → 建索引 → 解码探测 → 重复检测 → 去重 → 画像 → 门禁 → 落库。

    两条入口：目录扫描（类别名/图片，患者标识从文件名推）或 manifest.csv
    （filepath,label,patient_id，患者标识以文件为准）。
    """
    import db

    root = Path(root)
    raw = read_manifest(manifest, root) if manifest else scan_directory(root)
    index = build_index(raw)

    probed = probe_images(root, index["filepath"].tolist())
    dups = detect_duplicates(root, index["filepath"].tolist())

    dedup_info = {"n_dropped": 0, "label_conflicts": []}
    if deduplicate:
        index, dedup_info = dedup(index, dups)

    prof = profile(root, index, probed=probed, dups=dups)
    prof["dedup"] = dedup_info
    prof["n_scanned"] = int(len(raw))
    g = gate(prof)

    ds_dir = config.DATA_DIR / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    did = db.new_id("ds")
    index_path = ds_dir / f"{did}_index.csv"
    index.to_csv(index_path, index=False)

    rec = db.insert_dataset({
        "id": did,
        "name": name,
        "task": task,
        "modality": "X-ray" if re.search(r"cxr|chest", str(root), re.I) else None,
        "source_path": str(root),
        "image_root": str(root),
        "index_path": str(index_path),
        "n_samples": prof["n_samples"],
        "n_classes": prof["n_classes"],
        "class_counts": prof["class_counts"],
        "profile": prof,
        "gate_status": g["status"],
        "gate_codes": g["codes"],
        "notes": notes or g["status"],
    })
    db.audit("system", "dataset.register", "dataset", did,
             {"name": name, "n_samples": prof["n_samples"], "gate": g["status"]})
    rec["gate"] = g
    return rec


def load_index(ds: dict) -> pd.DataFrame:
    return pd.read_csv(ds["index_path"])
