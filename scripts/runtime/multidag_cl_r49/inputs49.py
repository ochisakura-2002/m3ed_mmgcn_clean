"""Pinned Train/Dev-only input audits. No use of original mixed containers."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import csv
import io
import json
import unicodedata
from tables import LABELS, check, describe, sha
from history_check import R19

R19_REL="outputs/20261224/merc_seed_study/analysis/batches/seed_study_2026/seed_study_2026.zip"
WORK="m3ed_mmgcn_meld_r30"
CLEAN="m3ed_mmgcn_clean"
MELD_PIN="984d798e1a622b73549dc2131fd34c954559b08ee2395678f4891af987025159"
CSV_PINS={"train":"d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db",
          "dev":"2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c"}


def raw(p, limit=128<<20):
    check(p.is_absolute() and p.resolve()==p and not p.is_symlink(),"noncanonical_path")
    if not p.is_file():
        raise FileNotFoundError("file_missing")
    check(0 < p.stat().st_size <= limit, "size_limit")
    return p.read_bytes()


def receipt(root,audit):
    for repo in (CLEAN,WORK):
        try:
            data=raw(root/repo/R19_REL,64<<20)
        except (FileNotFoundError,ValueError):
            continue
        if sha(data)!=R19:
            continue
        with ZipFile(io.BytesIO(data)) as z:
            rec=json.loads(z.read("receipt.json"))
        check(not rec["synthetic"] and rec["seed_list"]==[42,100,2024,2026,3407],"receipt")
        audit["R19_archive"]=dict(root=repo,sha256=R19)
        return rec
    raise ValueError("R19_pinned_receipt_missing")


def check_companion(p,ref):
    """Supplemental check. A pinned checkpoint does not depend on optional result.json presence."""
    try:
        b=raw(p.with_name("result.json"))
    except FileNotFoundError:
        return "missing_using_pinned_manifest"
    if ref["train_rule"]=="M":
        check(sha(b)==ref["historical_result_id"],"result_file_hash")
    row=json.loads(b)
    key=row["identity"]
    def digest(x):
        return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
    check((key["dataset"],key["mode"],key["seed"])==(ref["dataset"].lower(),ref["mode"],int(ref["seed"]))
          and row["best_sha256"]==ref["best_pt_sha256"] and row["selected"]==int(ref["selected_epoch"]),"result_identity")
    if ref["train_rule"]=="S":
        check(digest(row)==ref["historical_result_id"],"R19_result_content")
        key=dict(version=ref["original_revision"],binding=key["binding"],dataset=key["dataset"],mode=key["mode"],seed=key["seed"])
    check(digest(key)==ref["config_sha256"],"config_hash")
    return "result_and_config_match"


def csv_alignment(binaries, lookup):
    """MELD speaker collisions and exact normalized-dialogue overlap. No names or texts leave memory."""
    results={}
    sets=[]
    for split in ("train","dev"):
        contents=binaries[split]
        check(sha(contents)==CSV_PINS[split],"unexpected_csv")
        by_id=defaultdict(list)
        offset=1039 if split=="dev" else 0
        for x in csv.DictReader(io.StringIO(contents.decode("utf-8-sig"),newline="")):
            by_id[int(x["Dialogue_ID"])+offset].append(x)
        available=lookup.get(split)
        check(available is None or set(by_id)==set(available),"csv_dialogues")
        speakers_merged=speakers_split=diff=bad=turns=max_names=0
        strings=set()
        for did,block in by_id.items():
            strings.add(tuple(" ".join(unicodedata.normalize("NFKC",r["Utterance"]).casefold().split()) for r in block))
            names={}
            a,b=defaultdict(set),defaultdict(set)
            codes=available[did] if available is not None else None
            check(codes is None or len(codes)==len(block),"csv_length")
            for i,x in enumerate(block):
                turns+=1
                name=x["Speaker"]
                index=names.setdefault(name,len(names))
                if codes is not None:
                    code,y=codes[i]
                    bad+=int(LABELS["MELD"][y]!=x["Emotion"])
                    a[code].add(name)
                    b[name].add(code)
                    diff+=int(code!=index)
            max_names=max(max_names,len(names))
            speakers_merged+=int(any(len(v)>1 for v in a.values()))
            speakers_split+=int(any(len(v)>1 for v in b.values()))
        sets.append(strings)
        results[split]=dict(dialogues=len(by_id),turns=turns,max_distinct_speaker_strings=max_names,
                            checked_projection=available is not None,csv_sha256=CSV_PINS[split])
        if available is not None:
            results[split].update(dialogues_with_different_names_one_code=speakers_merged,
                dialogues_with_same_name_multiple_codes=speakers_split,turns_differ_first_seen_code=diff,
                emotion_disagreements=bad)
    results["NFKC_casefold_whitespace_exact_dialogue_overlap"]=len(sets[0]&sets[1])
    return results


def split_audit(ds,splits,report):
    train,dev="train","dev"
    is_i=ds=="IEMOCAP"
    keys=("text_features","audio_features","visual_features") if is_i else ("text","audio","visual")
    ids,features,actors,utterances=[defaultdict(set) for _ in range(4)]
    lookup={}
    for split in (train,dev):
        turns=0
        lookup[split]={}
        session4=0
        for x in splits[split]:
            d=x["dialogue_id" if is_i else "id"]
            check(d not in ids[split],"duplicate_id")
            ids[split].add(d)
            turns+=len(x["labels"])
            features[split].add(sha(b"".join(x[k].contiguous().cpu().numpy().tobytes() for k in keys)))
            if is_i:
                actors[split].update((str(d)[:5],int(sp)) for sp in x["speaker_ids_int"].tolist())
                utterances[split].update(x["utterance_ids"])
                if str(d).startswith("Ses04"):
                    session4+=len(x["labels"])
            else:
                codes=x["speakers"].tolist()
                check(min(codes)>=0 and max(codes)<9,"9D_speaker_range")
                lookup[split][d]=list(zip(codes,x["labels"].tolist()))
        expect=((100,4830),(20,980)) if is_i else ((1038,9989),(114,1109))
        report[split]=dict(dialogues=len(ids[split]),turns=turns)
        if is_i:
            report[split]["Ses04_turns"]=session4
        check((len(ids[split]),turns)==expect[split==dev],"split_size")
    report["duplicate_dialogue_ids"]=len(ids[train]&ids[dev])
    report["identical_complete_TAV_dialogues"]=len(features[train]&features[dev])
    if is_i:
        report["overlapping_actor_codes"]=len(actors[train]&actors[dev])
        report["duplicate_utterance_ids"]=len(utterances[train]&utterances[dev])
        check(not report["duplicate_utterance_ids"],"duplicate_utterance_ids")
    check(not report["duplicate_dialogue_ids"] and not report["identical_complete_TAV_dialogues"],"cross_split_overlap")
    return lookup


def prepare(root,ds,rec,device,report):
    from scripts.runtime.multidag_cl_supplement import inputs
    from scripts.runtime.multidag_cl_r37 import report as historical
    from scripts.runtime.multidag_cl_paper_validation import training
    check(tuple(historical.LABELS[ds.lower()])==LABELS[ds],"label_order")
    if ds=="IEMOCAP":
        from models.multidag_cl.ta_v0 import LABEL_VOCAB
        check(tuple(LABEL_VOCAB)==LABELS[ds],"IEMOCAP_labels")
        directory=root/"data/IEMOCAP/asymmetric_merc_v1/tav_train_dev_projection_v1"
        for name,h in inputs.PROJECTION_HASHES.items():
            check(sha(raw(directory/name))==h,"iemocap_projection_hash")
        report["projection"]=inputs.PROJECTION_HASHES
        splits,_=inputs.load_projected_train_dev(directory,SimpleNamespace(manifest={"data_identity":rec["data"]}))
    else:
        check(tuple(rec["meld"]["labels"])==LABELS[ds],"MELD_labels")
        directory=root/"data/MELD/r29_train_dev_v1"
        check(sha(raw(directory/"manifest.json"))==MELD_PIN,"meld_projection_hash")
        for split in ("train","dev"):
            p=directory/(split+".npz")
            check(p.resolve()==p and p.is_file(),"missing_npz")
        splits,report["projection"]=inputs._meld(directory,rec["meld"])
        check(report["projection"]["manifest_sha256"]==MELD_PIN,"meld_projection_changed")
    lookup=split_audit(ds,splits,report)
    if ds=="MELD":
        folder=root/WORK/"outputs/20261231/merc_r35/private/input"
        try:
            bins={s:raw(folder/(s+"_sent_emo.csv"),2<<20) for s in CSV_PINS}
        except (FileNotFoundError,ValueError):
            report["speaker_audit_status"]="no_verified_csv"
        else:
            if all(sha(bins[s])==CSV_PINS[s] for s in CSV_PINS):
                result=report["speaker_audit"]=csv_alignment(bins,lookup)
                check(not result["NFKC_casefold_whitespace_exact_dialogue_overlap"],"normalized_dialogue_overlap")
                check(not any(result[s]["emotion_disagreements"] for s in CSV_PINS),"projection_label_conflict")
                report["speaker_audit_status"]="compared_with_CSV_fields_not_physical_identities"
            else:
                report["speaker_audit_status"]="csv_hash_mismatch_no_comparison"
    key=ds.lower()
    rows=[r for r,_ in historical.population(rec,{key:splits},key)]
    meta=describe(ds,rows)
    batches=[]
    labels=[]
    for _,x,y in training.batches(key,splits,rec,device,"dev"):
        batches.append(x)
        labels+=y[y.ge(0)].cpu().tolist()
    check(labels==meta["y"],"batch_target_order")
    report.update(population_sha256=meta["identity"],dev_batches=len(batches),labels=LABELS[ds],
                  strata_sizes={k:len(v) for k,v in meta["idx"].items()})
    return meta,batches
