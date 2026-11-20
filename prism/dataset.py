"""Index of the PoliMeme "Israel Palestine memes" offensiveness task.

Images live in a folder hierarchy whose path below offensive_images is the label
(e.g. Offensive/Directed/Community). Duplicate images are joined by content hash;
meme_id is the first 12 hex digits of the image's md5. Duplicates with different
labels are kept with a blank label and the labels listed in offensive_conflict.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from PIL import Image, ImageFile
from pydantic import BaseModel

if TYPE_CHECKING:
    from prism.settings import ImageConfig

IMG_EXT = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
INDEX_COLUMNS = ["meme_id", "md5", "image_path", "offensive", "offensive_directed", "offensive_target", "offensive_label_raw", "offensive_conflict", "n_duplicates"]


class Meme(BaseModel):
    meme_id: str
    image_path: str
    offensive_label_raw: str
    offensive: int | None
    direction: str
    target: str


def _md5(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def build_index(root_dir: str, out: str) -> None:
    img_base = os.path.join(root_dir, "Israel Palestine memes", "offensive_content", "offensive_images")
    if not os.path.isdir(img_base):
        raise FileNotFoundError(f"PoliMeme images not found at {img_base}")
    by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for dp, _, fs in os.walk(img_base):
        for f in sorted(fs):
            p = os.path.join(dp, f)
            if os.path.splitext(p)[1].lower() in IMG_EXT:
                label = os.path.relpath(dp, img_base).replace("\\", "/")
                by_hash[_md5(p)].append((p, label))

    rows = []
    for h, items in by_hash.items():
        labels = sorted({label for _, label in items})
        label = labels[0] if len(labels) == 1 else ""
        parts = label.split("/") if label else []
        rows.append({
            "meme_id": h[:12],
            "md5": h,
            "image_path": os.path.relpath(items[0][0]).replace("\\", "/"),
            "offensive": {"Offensive": 1, "Non_Offensive": 0}.get(parts[0], "") if parts else "",
            "offensive_directed": parts[1] if len(parts) > 1 else "",
            "offensive_target": parts[2] if len(parts) > 2 else "",
            "offensive_label_raw": label,
            "offensive_conflict": " | ".join(labels) if len(labels) > 1 else "",
            "n_duplicates": len(items),
        })
    rows.sort(key=lambda r: r["meme_id"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    labelled = sum(bool(r["offensive_label_raw"]) for r in rows)
    print(f"unique images: {len(rows)}  labelled: {labelled}  conflicting labels: {sum(bool(r['offensive_conflict']) for r in rows)}")
    print("labels:", Counter(r["offensive_label_raw"] for r in rows).most_common())
    print(f"wrote {out}")


def load_index(path: str, include_conflict: bool = False) -> list[Meme]:
    df = pd.read_csv(path, keep_default_na=True)
    memes: list[Meme] = []
    for row in df.to_dict(orient="records"):
        label = row.get("offensive_label_raw")
        if not isinstance(label, str) or not label.strip():
            if not (include_conflict and isinstance(row.get("offensive_conflict"), str)):
                continue
            label = ""
        offensive = row.get("offensive")
        memes.append(
            Meme(
                meme_id=str(row["meme_id"]),
                image_path=str(row["image_path"]),
                offensive_label_raw=label,
                offensive=None if pd.isna(offensive) else int(offensive),
                direction="" if pd.isna(row.get("offensive_directed")) else str(row["offensive_directed"]),
                target="" if pd.isna(row.get("offensive_target")) else str(row["offensive_target"]),
            )
        )
    return memes


def image_data_url(meme: Meme, image_cfg: "ImageConfig", cache_dir: str) -> str:
    src = Path(meme.image_path)
    raw = src.read_bytes()
    digest = hashlib.md5(raw).hexdigest()
    ext = image_cfg.format.lower()
    cache_path = Path(cache_dir) / f"{digest}.{ext}"
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        truncated, ImageFile.LOAD_TRUNCATED_IMAGES = ImageFile.LOAD_TRUNCATED_IMAGES, True  # one PoliMeme image is truncated by a few bytes
        try:
            img = Image.open(src).convert("RGB")
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = truncated
        long_edge = max(img.size)
        if long_edge > image_cfg.max_long_edge:
            scale = image_cfg.max_long_edge / long_edge
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        img.save(cache_path, format=image_cfg.format, quality=image_cfg.quality)
    b64 = base64.b64encode(cache_path.read_bytes()).decode()
    mime = "image/jpeg" if ext == "jpg" else f"image/{ext}"
    return f"data:{mime};base64,{b64}"
