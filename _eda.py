import json, urllib.request, statistics as st, fsspec, pyarrow.parquet as pq, sys
def urls(split):
    u=f"https://huggingface.co/api/datasets/kmfoda/booksum/parquet/default/{split}"
    return json.load(urllib.request.urlopen(u, timeout=60))
books=set(); srcs={}; clens=[]; slens=[]; agg=0; nrows=0; nshard=0
for split in ["train","validation","test"]:
    us=urls(split)
    for u in us:
        with fsspec.open(u,"rb") as f:
            t=pq.ParquetFile(f).read(columns=["book_id","source","chapter_length","summary_length","is_aggregate"])
        nshard+=1; nrows+=t.num_rows
        books.update(t["book_id"].to_pylist())
        for s in t["source"].to_pylist(): srcs[s]=srcs.get(s,0)+1
        clens.extend([x for x in t["chapter_length"].to_pylist() if x is not None])
        slens.extend([x for x in t["summary_length"].to_pylist() if x is not None])
        agg+=sum(1 for x in t["is_aggregate"].to_pylist() if x)
    print("done",split,flush=True)
print("rows",nrows,"shards",nshard,flush=True)
print("distinct book_id",len(books),flush=True)
print("sources",srcs,flush=True)
print("is_aggregate true",agg,"(%.1f%%)"%(100*agg/nrows),flush=True)
print("chapter_len mean %.0f median %.0f min %d max %d"%(st.mean(clens),st.median(clens),min(clens),max(clens)),flush=True)
print("summary_len mean %.0f median %.0f min %d max %d"%(st.mean(slens),st.median(slens),min(slens),max(slens)),flush=True)
