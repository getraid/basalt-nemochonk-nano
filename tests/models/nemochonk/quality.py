"""Reproduce the full-vocabulary ds4 comparison. See docs/precision/nemochonk.md.

The holdout and extra prompts and the paired test design are by danil-van:
https://huggingface.co/danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF#quality
Use freshly computed ds4 and Basalt logits. Do not import published prediction scores.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import numpy as np

VOCAB = 262144
GENERAL = {
    "de": "Wenn der letzte Zug um 22:15 Uhr abfährt und die Fahrt 47 Minuten dauert, um wie viel Uhr kommt er an?",
    "fr": "Le lendemain matin, le boulanger a ouvert la fenêtre et a senti une odeur de pluie sur les pavés de la rue.",
    "es": "Para guardar el documento en otro formato, selecciona el menú Archivo y elige la opción Guardar como.",
    "ja": "毎朝駅まで歩いて行きます。今日は雨が降っているので、青い傘を持って出かけました。",
    "zh": "图书馆本周六上午九点开放，下午五点关门。请在离开前把书放回原来的位置。",
    "math": "A rectangle is 14 cm wide and 9 cm tall. Its area is 14 times 9, which equals 126 square centimeters.",
    "sql": "SELECT city, COUNT(*) AS n FROM customers WHERE active = 1 GROUP BY city ORDER BY n DESC LIMIT 10;",
    "tool": "{\"name\":\"search_catalog\",\"arguments\":{\"q\":\"green tea\",\"tags\":[\"loose\",\"organic\"],\"limit\":4,\"in_stock\":true}}"
}
SETS = {"holdout": ("danil-holdout.json", 125), "extra": ("danil-extra.json", 62)}


def prompts(work):
    """Use public test inputs only, never the other model's predictions or scores."""
    result = {"general-"+k: (v, None) for k,v in GENERAL.items()}
    for group, (filename, count) in SETS.items():
        data = json.loads((work / filename).read_bytes())
        assert data["positions"] == count
        for label, item in data["breakdown"].items():
            result[group+"-"+label] = item["prompt"], item["positions"]
    return dict(sorted(result.items()))


def token_rows(work):
    for name, (text, expected) in prompts(work).items():
        if (work / (name+".txt")).read_bytes() != text.encode():
            raise ValueError(f"{name}: input text mismatch")
        ids = json.loads((work/(name+".ids")).read_bytes())
        if not ids or not all(type(i) is int and 0 <= i < VOCAB for i in ids):
            raise ValueError(f"{name}: invalid token row")
        if expected is not None and len(ids) != expected:
            raise ValueError(f"{name}: ds4 tokenizer has {len(ids)} positions, expected {expected}")
        yield name, ids


def manifest(work):
    return "".join(" ".join(map(str, ids))+"\n" for _, ids in token_rows(work)).encode()


def reference(args):
    work = args.work.resolve()
    cmd = [str(args.ds4.resolve()),"--cpu","--ctx","128","-t","1","-m",str(args.gguf.resolve()),"--raw-prompt"]
    for name, (text, _) in prompts(work).items():
        path = work/(name+".txt")
        path.write_bytes(text.encode())
        dump = subprocess.check_output(cmd+["--dump-tokens","--prompt-file",str(path)])
        (work/(name+".ids")).write_bytes(dump.splitlines()[0])
    (work/"tokens.tsv").write_bytes(manifest(work))

    def run(row):
        name, ids = row
        target = work/(name+".ref.f32")
        env = dict(os.environ,DS4_M5_FT_TOKENS=",".join(map(str,ids)),DS4_M5_FT_OUT=str(target),
                   DS4_LOCK_FILE=str(work/(name+".lock")))
        with (work/(name+".ref.log")).open("wb") as log:
            subprocess.run(cmd+["--first-token-test","--prompt-file",str(work/(name+".txt"))],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        if target.stat().st_size != len(ids)*VOCAB*4:
            raise ValueError(f"{name}: incomplete reference")
        print(name,len(ids),flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run,token_rows(work)))


def log_probs(values):
    x = values.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite logits")
    x -= x.max(axis=1,keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1,keepdims=True))


def summarize(rows):
    kld = np.array([r["kl"] for r in rows])
    matched = sum(r["ref_id"] == r["test_id"] for r in rows)
    return {"positions":len(rows),"matches":matched,"top1_agreement":matched/len(rows),
            "mean_kld_nats":float(kld.mean()),"median_kld":float(np.median(kld)),
            "p95_kld":float(np.percentile(kld,95)),"max_kld":float(kld.max())}


def score(args):
    work = args.work
    tokens = manifest(work)
    if (work/"tokens.tsv").read_bytes().splitlines() != tokens.splitlines():
        raise ValueError("token order or inputs changed")
    n = sum(len(ids) for _,ids in token_rows(work))
    if args.logits.stat().st_size != n*VOCAB*4:
        raise ValueError("wrong number of Basalt logits")
    test = np.memmap(args.logits,dtype="<f4",mode="r",shape=(n,VOCAB))
    rows, by_prompt, ref_sha = [], {}, hashlib.sha256()
    for name, ids in token_rows(work):
        ref = np.fromfile(work/(name+".ref.f32"),dtype="<f4").reshape(len(ids),VOCAB)
        ref_sha.update(ref)
        start = len(rows)
        for t in range(0,len(ids),8):
            part = ref[t:t+8]
            p = log_probs(part)
            q = log_probs(test[start+t:start+t+len(part)])
            kl = np.sum(np.exp(p)*(p-q),axis=1)
            if np.any(kl < -1e-10):
                raise ValueError("negative divergence")
            for j, v in enumerate(kl):
                rows.append({"prompt":name,"position":t+j,"ref_id":int(p[j].argmax()),
                             "test_id":int(q[j].argmax()),"kl":float(max(0,v))})
        by_prompt[name] = summarize(rows[start:])
    result = {"metric":"KL(ds4 || Basalt) in nats","vocabulary":VOCAB,"tokens_sha256":hashlib.sha256(tokens).hexdigest(),
              "reference_logits_sha256":ref_sha.hexdigest(),"candidate_logits_sha256":hashlib.sha256(test).hexdigest(),
              "groups":{},"breakdown":by_prompt,"rows":rows}
    for group in (*SETS,"general","all"):
        subset = [r for r in rows if group == "all" or r["prompt"].startswith(group+"-")]
        result["groups"][group] = summarize(subset)
        print(group, result["groups"][group])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    sub = cli.add_subparsers(dest="step",required=True)
    make = sub.add_parser("reference")
    make.add_argument("--ds4", type=Path, required=True)
    make.add_argument("--gguf", type=Path, required=True)
    make.add_argument("--jobs", type=int, default=1)
    measure = sub.add_parser("score")
    measure.add_argument("--logits",type=Path,required=True)
    measure.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    (reference if args.step == "reference" else score)(args)
