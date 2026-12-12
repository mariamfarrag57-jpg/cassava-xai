"""Audit the unmodified TFDS source before defining our own holdout."""

import hashlib, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
from .utils import save_json, load_json

URL = "https://storage.googleapis.com/emcassavadata/cassavaleafdata.zip"
SHA = "8ae63d2ef7dee0899d252a748523e603f97e2ae7022f103f92fc42a9fce74d95"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(directory):
    import requests

    p = Path(directory or "data") / "cassavaleafdata.zip"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        tmp = p.with_suffix(".part")
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset >= 1354096203:
            offset = 0
        with requests.get(
            URL,
            headers={"Range": f"bytes={offset}-"} if offset else {},
            stream=True,
            timeout=120,
        ) as r:
            r.raise_for_status()
            with tmp.open("ab" if r.status_code == 206 else "wb") as f:
                for chunk in r.iter_content(2**20):
                    f.write(chunk)
        if digest(tmp) != SHA:
            raise ValueError(f"Bad archive checksum. Quarantine {tmp} before retrying")
        tmp.replace(p)
    elif digest(p) != SHA:
        raise ValueError(f"Bad cache checksum: {p}")
    return p


def inspect_image(raw):
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        rgb = im.convert("RGB")
        small = rgb.resize((32, 32), Image.Resampling.LANCZOS)
        gray = np.asarray(small.convert("L"))
        freq = dctn(gray, norm="ortho")[:8, :8].flatten()[1:]
        return dict(
            width=im.width,
            height=im.height,
            channels=len(im.getbands()),
            mode=im.mode,
            brightness=round(float(gray.mean()), 3),
            contrast=round(float(gray.std()), 3),
            sha256=hashlib.sha256(str(im.size).encode() + rgb.tobytes()).hexdigest(),
            phash=np.packbits(freq > np.median(freq)).tobytes().hex(),
        )


def groups(df, limit=5):
    # Six disjoint bands guarantee a shared band within five bit flips.
    parent = list(range(len(df)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets = {}
    pairs = []
    hashes = [int(v, 16) for v in df.phash]
    for i, h in enumerate(hashes):
        seen = set()
        keys = [("exact", df.sha256.iat[i])]
        keys.extend((k, (h >> k) & 1023) for k in range(0, 64, 10))
        for key in keys:
            bucket = buckets.setdefault(key, [])
            seen.update(bucket)
            bucket.append(i)
        for j in sorted(seen):
            dist = (h ^ hashes[j]).bit_count()
            exact = df.sha256.iat[i] == df.sha256.iat[j]
            if exact or dist <= limit:
                parent[root(i)] = root(j)
                pairs.append([j, i, dist, exact, df.label.iat[i] != df.label.iat[j]])
    return [root(i) for i in range(len(df))], pd.DataFrame(
        pairs, columns=["left", "right", "distance", "exact", "conflict"]
    )


def check(df):
    if (
        df.id.duplicated().any()
        or df.split.isna().any()
        or set(df.split) != {"train", "val", "test"}
    ):
        raise ValueError("Invalid coverage")
    for col in ("group", "sha256", "phash"):
        if df.groupby(col).split.nunique().max() != 1:
            raise ValueError("Leakage: " + col)
    if (pd.crosstab(df.label, df.split) == 0).any().any():
        raise ValueError("Missing class in split")


def partition(df, d):
    rng = np.random.default_rng(d["split_seed"])
    v, t = d["val_frac"], d["test_frac"]
    fractions = np.array([1 - v - t, v, t])
    counts = pd.crosstab(df.group, df.label)
    target = fractions[:, None] * counts.sum().to_numpy()
    actual = np.zeros_like(target)
    mapping = {}
    for g, row in (
        counts.sample(frac=1, random_state=int(rng.integers(2**31)))
        .sort_index(key=lambda idx: -counts.loc[idx].sum(axis=1), kind="stable")
        .iterrows()
    ):
        a = row.to_numpy()
        cost = (((actual + a - target) ** 2 - (actual - target) ** 2) / target).sum(
            axis=1
        )
        k = int(cost.argmin())
        mapping[g] = ["train", "val", "test"][k]
        actual[k] += a
    df["split"] = df.group.map(mapping)
    check(df)
    if np.abs(actual.sum(1) / len(df) - fractions).max() > 0.02:
        raise ValueError("Grouped split far from requested ratios")


def audit(records, names, out):
    rows = []
    for key, lab, raw in records:
        row = dict(
            id=key,
            label=lab,
            missing=not lab,
            invalid=bool(lab and lab not in names),
            corrupt=False,
        )
        try:
            row.update(inspect_image(raw))
        except (OSError, ValueError) as exc:
            row.update(corrupt=True, error=str(exc))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "audit.csv", index=False)
    issues = df[["missing", "invalid", "corrupt"]].sum().to_dict()
    save_json(dict(total=len(df), **issues), out / "issues.json")
    if any(issues.values()):
        raise ValueError(f"Inspect audit.csv: {issues}")
    df["group"], pairs = groups(df)
    df["conflict_group"] = df.groupby("group").label.transform("nunique") > 1
    pairs.to_csv(out / "duplicates.csv", index=False)
    df.to_csv(out / "audit.csv", index=False)
    df[["width", "height", "channels", "brightness", "contrast"]].describe().to_csv(
        out / "resolution.csv"
    )
    counts = df.label.value_counts()
    counts.rename("count").to_frame().assign(percent=100 * counts / len(df)).to_csv(
        out / "distribution.csv"
    )
    save_json(
        dict(
            **issues,
            total=len(df),
            labeled=len(df),
            unlabeled=int(issues["missing"]),
            imbalance=float(counts.max() / counts.min()),
            exact_pairs=int(pairs.exact.sum()),
            near_pairs=int((~pairs.exact).sum()),
            conflicting_pairs=int(pairs.conflict.sum()),
            conflict_group_images=int(df.conflict_group.sum()),
            identifiers="Source paths only. Plant, farm, subject and capture IDs unavailable.",
        ),
        out / "audit.json",
    )
    return df


def prepare(cfg, out):
    import tensorflow_datasets as tfds
    import matplotlib.pyplot as plt
    from .pipeline import plot_samples, plot_class_distribution

    d = cfg["data"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = d["class_names"]
    builder = tfds.builder(d["tfds_name"])
    if (
        builder.name != "cassava"
        or str(builder.version) != "0.1.0"
        or list(builder.info.features["label"].names) != names
    ):
        raise ValueError("TFDS schema changed")
    cache = Path(d.get("data_dir") or "data")
    path = archive(cache)
    with zipfile.ZipFile(path) as z:
        ids = sorted(
            k
            for k in z.namelist()
            if k.startswith("cassavaleafdata/") and k.endswith(".jpg")
        )
        if len(ids) != 9430:
            raise ValueError("Unexpected TFDS count")
        # Establish the full split before drawing the smoke sample. A dry run
        # must never train on any eventual held-out photograph or related group.
        import shutil

        split_key = hashlib.sha256(
            (
                SHA
                + digest(Path(__file__))
                + str(d["split_seed"])
                + str(d["val_frac"])
                + str(d["test_frac"])
            ).encode()
        ).hexdigest()
        pool = cache / split_key
        pool.mkdir(exist_ok=True)
        master = pool / "manifest.csv"
        if not master.exists():
            df = audit(((k, k.split("/")[-2], z.read(k)) for k in ids), names, pool)
            partition(df, d)
            tmp = master.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            save_json(dict(sha256=digest(tmp)), pool / "digest.json")
            tmp.replace(master)
        if digest(master) != load_json(pool / "digest.json")["sha256"]:
            raise ValueError("Master split checksum failure")
        df = pd.read_csv(master, dtype={"phash": str})
        if df.id.tolist() != ids:
            raise ValueError("Master split IDs differ")
        check(df)
        # Keep smoke groups intact even when a connecting photograph is absent.
        master_groups = df.set_index("id").group
        if cfg["mode"] == "smoke":
            rng = np.random.default_rng(42)
            ids = sorted(
                str(i)
                for c, n in zip(names, [16, 51, 27, 94, 12])
                for i in rng.choice(
                    df.loc[(df.split == "train") & (df.label == c), "id"],
                    n,
                    replace=False,
                )
            )
        key = dict(
            config=cfg,
            archive=SHA,
            version=str(builder.version),
            source=hashlib.sha256(
                b"".join(
                    f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py"))
                )
            ).hexdigest(),
        )
        lock = out / "protocol.json"
        if lock.exists() and load_json(lock) != key:
            raise ValueError("Protocol changed. Use a separate output folder.")
        save_json(key, lock)
        manifest = out / "manifest.csv"
        if manifest.exists():
            if digest(manifest) != load_json(out / "split.json")["sha256"]:
                raise ValueError("Changed manifest")
            df = pd.read_csv(manifest, dtype={"phash": str})
            if df.id.tolist() != ids:
                raise ValueError("Dataset changed")
            check(df)
        else:
            if cfg["mode"] == "smoke":
                df = audit(((k, k.split("/")[-2], z.read(k)) for k in ids), names, out)
                df["group"] = df.id.map(master_groups)
                df["conflict_group"] = (
                    df.groupby("group").label.transform("nunique") > 1
                )
                df.to_csv(out / "audit.csv", index=False)
                partition(df, d)
            else:
                for file in [
                    "audit.csv",
                    "audit.json",
                    "duplicates.csv",
                    "distribution.csv",
                    "issues.json",
                    "resolution.csv",
                ]:
                    shutil.copyfile(pool / file, out / file)
            tmp = manifest.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            save_json(
                dict(
                    sha256=digest(tmp),
                    seed=d["split_seed"],
                    version=str(builder.version),
                ),
                out / "split.json",
            )
            tmp.replace(manifest)
        if not np.array_equal(df.group, df.id.map(master_groups)):
            raise ValueError("Split inconsistent with master duplicate components")
        size = d["image_size"]
        data = dict(class_names=names, split=digest(manifest))
        for part in ("train", "val", "test"):
            sub = df[df.split == part]
            fp = cache / f"{data['split']}_{size}_{part}.npy"
            checksum = fp.with_suffix(".sha256")
            if not fp.exists() or not checksum.exists():
                x = np.empty((len(sub), size, size, 3), np.uint8)
                for i, k in enumerate(sub.id):
                    with Image.open(io.BytesIO(z.read(k))) as im:
                        x[i] = im.convert("RGB").resize(
                            (size, size), Image.Resampling.BILINEAR
                        )
                with fp.with_suffix(".tmp").open("wb") as f:
                    np.save(f, x)
                fp.with_suffix(".tmp").replace(fp)
                del x
                checksum.write_text(digest(fp), encoding="ascii")
            elif digest(fp) != checksum.read_text(encoding="ascii"):
                raise ValueError(f"Corrupt resize cache. Move {fp} aside and rerun.")
            data["x_" + part] = np.load(fp, mmap_mode="r")
            data["y_" + part] = np.array([names.index(c) for c in sub.label])
    counts = pd.crosstab(df.label, df.split).reindex(names)
    counts["total"] = counts.sum(1)
    counts.loc["Total"] = counts.sum()
    counts.to_csv(out / "class_counts.csv")
    data["counts"] = counts
    plt.close(plot_samples(data, out / "samples.png"))
    plt.close(plot_class_distribution(data, out / "distribution.png"))
    df.plot.scatter("width", "height", alpha=0.2)
    plt.savefig(out / "resolution.png")
    plt.close()
    return data
