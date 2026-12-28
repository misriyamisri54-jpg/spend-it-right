"""Cuts the public YouNiverse dataset down to a small, anonymous set we can train on.

Download these three files first (the Colab notebook does it for you):
  df_channels_en.tsv.gz, df_timeseries_en.tsv.gz, yt_metadata_en.jsonl.gz
from https://zenodo.org/records/4650046

  python -m pipeline.prepare_youniverse --raw data/raw --channels 1500
"""
import argparse, glob, gzip, json, re
from collections import Counter
from pathlib import Path
import pandas as pd
from pipeline.topics import label

START, END = "2018-01-01", "2019-09-30"   # END is a month before the crawl, so every view count had time to settle


def one(raw, pattern):
    hits = glob.glob(str(Path(raw) / pattern))
    if not hits:
        raise SystemExit(f"Could not find {pattern} in {raw}")
    return hits[0]


def read_videos(path, wanted, partial):
    """Reads the big file line by line and keeps only the channels we want."""
    find_id = re.compile(rb'"channel_id":\s*"([^"]+)"')
    rows, seen, n = [], Counter(), 0
    with gzip.open(path, "rb") as f:
        while True:
            try:
                line = f.readline()
            except EOFError:                 # a cut-off file ends here
                if partial:
                    break
                raise SystemExit("The video file is incomplete. Run the download again.")
            if not line:
                break
            n += 1
            if n % 2_000_000 == 0:
                print(f"{n:,} videos read, {len(rows):,} kept", flush=True)
            m = find_id.search(line)
            if not m or m.group(1) not in wanted:
                continue
            try:
                v = json.loads(line)
            except ValueError:               # half a line at the cut
                continue
            seen[v["channel_id"]] += 1
            day = (v.get("upload_date") or "")[:10]
            if not START <= day <= END or v.get("view_count") is None:
                continue
            topic, fmt = label(v.get("title"), v.get("tags"))
            rows.append((v["channel_id"], day, topic, fmt, v.get("duration") or 0, v["view_count"], v.get("like_count") or 0))
    return rows, seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--channels", type=int, default=1500)
    ap.add_argument("--category", default="Howto & Style")
    ap.add_argument("--partial", action="store_true", help="the video file is only the first part of the real one")
    a = ap.parse_args()
    out = Path(a.out); (out / "private").mkdir(parents=True, exist_ok=True)

    ch = pd.read_csv(one(a.raw, "df_channels_en*"), sep="\t")
    ch = ch[ch.category_cc == a.category]
    if ch.empty:
        raise SystemExit(f"No channels in category {a.category!r}")
    wanted = {k.encode() for k in ch.channel}
    if not a.partial:
        ch = ch.sample(min(a.channels, len(ch)), random_state=7)
        wanted = {k.encode() for k in ch.channel}

    rows, seen = read_videos(one(a.raw, "yt_metadata_en*"), wanted, a.partial)
    if a.partial:
        # Keep a creator only if this part of the file holds most of their videos
        share = ch.channel.map(seen).fillna(0) / ch.videos_cc.clip(lower=1)
        ch = ch[share >= .6]
        print(f"{len(ch):,} creators are (almost) complete in this part of the file")
        if len(ch) < 100:
            raise SystemExit("Too few complete creators. Use a bigger part, or the full notebook.")
        ch = ch.sample(min(a.channels, len(ch)), random_state=7)
    ch = ch.reset_index(drop=True)
    ch["creator"] = [f"Creator {i+1:04d}" for i in range(len(ch))]
    alias = dict(zip(ch.channel, ch.creator))
    # The real ids stay on your machine: data/private is in .gitignore
    ch[["creator", "channel"]].to_csv(out / "private" / "who_is_who.csv", index=False)

    weekly = []
    for part in pd.read_csv(one(a.raw, "df_timeseries_en*"), sep="\t", chunksize=1_000_000,
                            usecols=["channel", "datetime", "delta_views", "subs", "delta_subs"]):
        weekly.append(part[part.channel.isin(alias)])
    w = pd.concat(weekly)
    w["creator"] = w.channel.map(alias)
    w["week"] = pd.to_datetime(w.datetime).dt.normalize()
    w = w[w.week >= "2017-10-01"].drop_duplicates(["creator", "week"])
    w[["creator", "week", "delta_views", "subs", "delta_subs"]].to_parquet(out / "weekly.parquet", index=False)

    rows = [(alias[r[0]], *r[1:]) for r in rows if r[0] in alias]
    # Titles are used to find the topic and then dropped, because a title can identify a creator
    p = pd.DataFrame(rows, columns=["creator", "date", "topic", "format", "duration", "views", "likes"])
    p["date"] = pd.to_datetime(p.date)
    p.sort_values(["creator", "date"]).to_parquet(out / "posts.parquet", index=False)
    json.dump({"kind": "real", "name": "YouNiverse (YouTube, 2018-2019)" + (", first part of the file only" if a.partial else ""), "url": "https://zenodo.org/records/4650046"},
              open(out / "source.json", "w"), indent=1)
    print(f"Done: {len(p):,} posts from {p.creator.nunique():,} creators")


if __name__ == "__main__":
    main()
