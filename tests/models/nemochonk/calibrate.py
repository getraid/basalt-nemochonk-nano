"""Build a public-input routing profile and compare cold placements on unseen prompts.

See docs/models/nemochonk.md for exact data revisions. Only the first user turn
and its tool schemas are retained. Nano generates all the continuations locally.
No tool call is executed. The profile contains rankings only.
"""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT),str(ROOT/"tools")]
from batch_identity import Engine
from model_file import ModelFile
from serve.models import dialect_for
from tokenizer import Tokenizer


def prepare(model, work):
    tokenizer = Tokenizer.from_metadata(json.loads(ModelFile(str(model)).read("meta"))["gguf_kv"])
    template = dialect_for("nemochonk").template("")
    ranks = {int(i):base64.b64decode(b) for b,i in
             (line.split() for line in (work/"tiktoken.model").read_bytes().splitlines())}
    special = json.loads((work/"tokenizer_config.json").read_bytes())["added_tokens_decoder"]
    ranks.update({int(i):item["content"].encode() for i,item in special.items()})
    pools = collections.defaultdict(list)
    unique = set()
    for line in (work/"cal-source.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        key = row["id"]
        group = key.split("-")[0]
        if group == "long":
            continue
        text = b"".join(ranks[i] for i in row["ids"]).decode(errors="replace")
        turn = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>",text,re.S)
        if not turn or turn[1] in unique:
            continue
        tools = None
        if group == "tools":
            definitions = re.search(r"<tools>\s*(.*?)\s*</tools>",text,re.S)
            if not definitions:
                continue
            tools = [json.loads(tool)["function"] for tool in definitions[1].splitlines()]
        rendered, plain, cuts = template.render_spans([{"role":"user","content":turn[1]}],tools,
                                                       reasoning_effort="low",enable_thinking=False)
        ids = tokenizer.encode(rendered,parse_special=True,plain=plain,cuts=cuts)
        if len(ids) > 1024:
            continue
        pools[group].append((key,ids))
        unique.add(turn[1])

    rng = random.Random(574)
    cal, held = [], []
    for group,n,m in [("chat",14,4),("code",12,4),("reason",11,3),("multi",17,3),("tools",10,2)]:
        pool = sorted(pools[group])
        rng.shuffle(pool)
        if group == "multi":
            # Cover each available language before sampling any a second time.
            seen = set()
            first, rest = [], []
            for item in pool:
                lang = item[0].rsplit("-",1)[0]
                (rest if lang in seen else first).append(item)
                seen.add(lang)
            pool = first + rest
        assert len(pool) >= n+m, group
        cal.extend(pool[:n])
        held.extend(pool[n:n+m])
    rng.shuffle(cal)
    rng.shuffle(held)
    assert not ({x[0] for x in cal} & {x[0] for x in held})
    for name,rows in [("calibration",cal),("heldout",held)]:
        data = json.dumps(rows,separators=(",",":")).encode()
        (work/(name+".json")).write_bytes(data)
        print(name,len(rows),"prompts,",sum(len(ids) for _,ids in rows),"tokens",hashlib.sha256(data).hexdigest())


def check_profile(path):
    raw = path.read_bytes()
    version, layers, experts, slots, count = struct.unpack_from("<5I",raw)
    assert (version,layers,experts,slots,count) == (1,28,512,14336,14336)
    assert len(raw) == 20+8*count
    pairs = list(struct.iter_unpack("<HH",raw[20:20+4*count]))
    table = struct.unpack_from(f"<{count}i",raw,20+4*count)
    assert sorted(pairs) == [(l,e) for l in range(layers) for e in range(experts)]
    assert all(table[l*experts+e]==r for r,(l,e) in enumerate(pairs))
    print("Validated",count,"pairs and inverse ranks",hashlib.sha256(raw).hexdigest())


def original(path):
    # The no-profile placement orders all layers' expert zero first, then one, etc.
    order = [(l,e) for e in range(512) for l in range(28)]
    ranks = [0]*len(order)
    for r,(l,e) in enumerate(order):
        ranks[l*512+e] = r
    with path.open("wb") as f:
        f.write(struct.pack("<5I",1,28,512,len(order),len(order)))
        for pair in order:
            f.write(struct.pack("<HH",*pair))
        f.write(struct.pack(f"<{len(ranks)}i",*ranks))


def run(args):
    work = args.work
    learn = args.step=="learn"
    rows = json.loads((work/("calibration.json" if learn else "heldout.json")).read_bytes())
    profile = work/"nano.prof"
    opts = [str(args.engine.resolve()),"--serve","--model",str(args.model.resolve()),"--spec",str(args.spec),
            "--prompt-cache","0","--max-context","2048","--diag-tier-vram",str(args.slots)]
    if not args.adapt:
        opts += ["--diag-tier-frozen"]
    if learn:
        if profile.exists():
            raise FileExistsError(profile)
        opts += ["--expert-profile-save",str(profile.resolve()),"--expert-profile-save-every","0"]
    if args.step=="prior":
        original(work/"prior.prof")
        opts += ["--expert-profile",str((work/"prior.prof").resolve())]
    if args.step=="profile":
        opts += ["--expert-profile",str(profile.resolve())]
    log = work/(args.name+".log")
    start = time.perf_counter()
    engine = Engine(opts,log)
    startup = time.perf_counter()-start
    print(args.name,"ready in",round(startup,2),"s",flush=True)
    records = []
    try:
        for i,(name,ids) in enumerate(rows):
            digest = hashlib.sha256()
            engine.send(f"GEN {96 if learn else 48} temperature=0 "+",".join(map(str,ids)))
            while True:
                line = engine.read()
                if line.startswith("ERR"):
                    raise RuntimeError(line)
                if line.startswith("T "):
                    digest.update(struct.pack("<i",int(line.split()[1])))
                if line.startswith("DONE "):
                    f = line.split()
                    assert int(f[2])==len(ids) and int(f[1]) > 0 and int(f[8])==0 and int(f[10])>0, line
                    records.append(dict(name=name,tokens=int(f[1]),prompt=len(ids),prompt_ms=float(f[3]),
                                        decode_ms=float(f[4]),hits=int(f[9]),lookups=int(f[10]),
                                        generated_sha256=digest.hexdigest()))
                    print(f"{i+1}/{len(rows)}",name,f[1],f[9]+"/"+f[10],flush=True)
                    break
    finally:
        engine.stop()
    if learn:
        check_profile(profile)
    if args.step=="auto":
        assert "loaded 14336 expert ranks" in log.read_text(encoding="utf-8",errors="replace")
    totals = {k:sum(r[k] for r in records) for k in ("hits","lookups","tokens","prompt","decode_ms","prompt_ms")}
    totals.update(hit_rate=totals["hits"]/totals["lookups"],decode_tps=1000*totals["tokens"]/totals["decode_ms"],
                  load_s=startup,slots_per_layer=args.slots,adaptive=args.adapt,spec=args.spec)
    report = {"summary":totals,"requests":records}
    (work/(args.name+".results.json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--engine",type=Path,default=ROOT/"bin"/("basalt.exe" if sys.platform=="win32" else "basalt"))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--slots",type=int,default=160)
    p.add_argument("--spec",type=int,choices=(0,2,3,4),default=0)
    p.add_argument("--adapt",action="store_true")
    p.add_argument("--name")
    p.add_argument("step",choices=("prepare","learn","prior","profile","auto"))
    a=p.parse_args()
    if a.step=="prepare":
        prepare(a.model,a.work)
    else:
        a.name = a.name or a.step
        run(a)
