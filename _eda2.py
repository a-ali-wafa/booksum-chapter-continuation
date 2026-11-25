import json, urllib.request, fsspec, pyarrow.parquet as pq, collections, statistics as st
us=json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/kmfoda/booksum/parquet/default/train",timeout=60))
cnt=collections.Counter(); agg=collections.Counter(); paths=[]
for u in us:
    with fsspec.open(u,"rb") as f:
        t=pq.ParquetFile(f).read(columns=["book_id","is_aggregate"])
    for b,a in zip(t["book_id"].to_pylist(), t["is_aggregate"].to_pylist()):
        cnt[b]+=1
per=sorted(cnt.values(), reverse=True)
print("train rows", sum(per), "train books", len(cnt), flush=True)
print("rows/book: max", per[0], "mean %.2f"%st.mean(per), "median", st.median(per), flush=True)
h=collections.Counter(per)
print("dist rows/book", dict(sorted(h.items()))[:20] if False else {k:h[k] for k in sorted(h)}, flush=True)
print("books >=2 rows:", sum(1 for v in per if v>=2), " => pasangan berurut mungkin: ", sum(v-1 for v in per if v>=2), flush=True)
