"""P0 inventory and gated Dev evaluation. No git/network calls, training or mixed data."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import reproduce
from history_check import job_path, prepare as prepare_history
from inputs49 import WORK, raw, receipt, check_companion, prepare
from tables import LABELS, SEEDS, INPUT, check, read, write, dump, sha, compare, strata, counts, summarize

HERE=Path(__file__).resolve().parent
PLAN_SHA="0c379b46f2a7e4a2db8ff0ac6f8e6e13cb4575643a66fa63fa49a44f76845b8f"
REV="4979f35a0e6e2f6644a5f184cc79349d13269533"
NAMES=("jobs.csv","checkpoints.csv","origin.json","git_receipt.json","source_audit.md","README.md",
       "run49.py","history_check.py","tables.py","inputs49.py","switch.py","reproduce.py","plan.json",
       "historical_counts.csv","historical_strata.csv","merc_r49.sh","run_merc_r49.py","collect.py")
OK="PASS"


def reason(e):
    # No paths, row data, tensor contents or identifiers in the return.
    if isinstance(e,ValueError) and re.fullmatch("[a-zA-Z0-9_]+",str(e)):
        return str(e)
    if isinstance(e,FileNotFoundError):
        return "file_missing"
    t=e.__traceback__
    while t.tb_next is not None:
        t=t.tb_next
    return type(e).__name__+"@"+Path(t.tb_frame.f_code.co_filename).name+":"+str(t.tb_lineno)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def inventory(root,refs,offline):
    rows=[]
    for ref in refs:
        seed=int(ref["seed"])
        ds,arm=ref["dataset"],ref["train_rule"]
        origin,path=job_path(ds,arm,seed)
        check(origin==ref["origin"] and path==ref["expected_location"],"path_binding")
        row=dict(ref,actual_sha256="",companion="",file_check="not_in_local_returns" if offline else "",
                 P0="pending_server" if offline else "not_eligible",P1="requires_P0",P2="requires_P1",
                 native_correct="",native_wf1_pct="",native_error_pp="",prediction_match="",opening_differences="",
                 targets="",batch_passes="",individual_checks="",prefix_check="",at_most_one_target_per_dialogue="",
                 stitched_diagnostic="")
        if not offline:
            p=root/path
            try:
                row["actual_sha256"]=sha(raw(p))
                check(row["actual_sha256"]==ref["best_pt_sha256"],"weight_sha256_mismatch")
                row["companion"]=check_companion(p,ref)
                row["file_check"]=OK
            except Exception as e:
                row["file_check"]=reason(e)
        rows.append(row)
    return rows


def model_for(root,row,device):
    import torch
    import switch
    data=raw(root/row["expected_location"])
    check(sha(data)==row["best_pt_sha256"]==row["actual_sha256"],"checkpoint_changed")
    state=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    return switch.build(row["dataset"].lower(),row["train_rule"],int(row["seed"]),state,device)


def evaluate(stage,root,row,prepared,cache,device):
    import switch
    key=(row["dataset"],row["train_rule"],int(row["seed"]))
    ds,tr,seed=key
    opp="M" if tr=="S" else "S"
    meta,batches=prepared
    check(meta["identity"]==row["population_sha256"],"history_mask_or_label_drift")
    model=model_for(root,row,device)
    if stage=="P0":
        logits=switch.native(model,batches)
        pred=[x.index(max(x)) for x in logits]
        res=compare(ds,meta,pred,row)
        row.update(native_correct=res["correct"],native_wf1_pct=res["wf1_pct"],native_error_pp=res["error_pp"],
                   prediction_match=res["prediction_sha256"]==row["historical_prediction_sha256"])
        # A missing historical ZIP cannot turn replays into archived scores.
        # Use the immutable metric and full prediction pins in that case.
        if row.get("native_pin"):
            actual=sha(f"{res['correct']}|{res['wf1_pct']:.8f}".encode())
            check(actual==row["native_pin"],"native_metric_pin_mismatch")
        if res["error_pp"] is None:
            check(row.get("native_pin") and row["prediction_match"],"missing_native_anchor")
        else:
            check(res["correct"]==int(row["expected_native_correct"]) and res["error_pp"]<=1e-6
                  and row["prediction_match"],"historical_replay_mismatch")
        native=counts(ds,seed,"global",tr,tr,meta,pred)
        cache[key]=logits,pred
        return native,[]
    logits,pred=cache[key]
    if stage=="P1":
        exp="global"
        out=switch.cross(model,batches)
    else:
        exp="local"
        info={}
        out=switch.local(model,batches,logits,audit=info)
        row.update(info)
        check(info["targets"]==len(meta["idx"]["return"]) and info["individual_checks"]>0
              and info["prefix_check"]=="exact","local_validation")
    alt=[x.index(max(x)) for x in out]
    check(len(alt)==len(pred),"wrong_dev_size")
    if stage=="P1":
        row["opening_differences"]=sum(pred[i]!=alt[i] for i in meta["idx"]["opening"])
        check(row["opening_differences"]==0,"opening_disagreement")
    else:
        check(all(pred[i]==alt[i] for g in ("opening","later_first","consecutive") for i in meta["idx"][g]),
              "non_target_changed")
    a,b=(pred,alt) if tr=="S" else (alt,pred)
    groups=strata(ds,seed,exp,tr,meta,a,b)
    c=counts(ds,seed,exp,tr,opp,meta,alt)
    if stage=="P2":
        c+=counts(ds,seed,exp,tr,tr,meta,pred)
    return c,groups


def load_plan(path):
    data=path.read_bytes().replace(b"\r\n",b"\n")
    check(sha(data)==PLAN_SHA,"wrong_plan")
    plan=json.loads(data)
    check(plan["base_revision"]==REV and plan["test_policy"]=="HOLD" and plan["fits"]==plan["updates"]==0,
          "wrong_checkout_pin")
    return plan


def apply_pins(refs,plan):
    check([(r["dataset"],int(r["seed"]),r["train_rule"]) for r in refs]==
          [(d,s,r) for d in LABELS for s in SEEDS for r in ("S","M")],"inventory_order")
    for expected,r in zip(plan["checkpoints"],refs):
        check(all(r[k]==v for k,v in expected.items()),"unexpected_identity")
        r["native_pin"]=plan["native_pins"][r["dataset"]][r["seed"]+"_"+r["train_rule"]]


def check_source(root):
    files=load_plan(HERE/"plan.json")["source_files"]
    for rel,expected in files.items():
        p=root/WORK/rel
        if expected==sha(b"") and p.name=="__init__.py":
            check(p.resolve()==p and p.is_file() and p.stat().st_size==0 and sha(p.read_bytes())==expected,"empty_init_mismatch")
        else:
            check(sha(raw(p))==expected,"runtime_source_mismatch")
    return len(files)


def execute(root,ledger,env,events,sources,items,groups):
    datasets={}
    cache={}
    try:
        env["pinned_files_verified"]=check_source(root)
        import torch
        import switch
        torch.set_num_threads(24)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        env.update(torch=str(torch.__version__),cuda=torch.version.cuda,device=str(device),threads=torch.get_num_threads(),
                   cudnn=torch.backends.cudnn.version(),deterministic_cudnn=torch.backends.cudnn.deterministic,
                   cuda_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
        rec=receipt(root,sources)
    except Exception as e:
        sources["blocked"]=reason(e)
        for row in ledger:
            if row["file_check"]==OK:
                row["P0"]="blocked_"+sources["blocked"]
        return
    for ds in LABELS:
        report=sources[ds]={}
        try:
            datasets[ds]=prepare(root,ds,rec,device,report)
            report["status"]=OK
        except Exception as e:
            report["status"]=reason(e)
        print("R49_INPUT",ds,report["status"],flush=True)
    for i,stage in enumerate(("P0","P1","P2")):
        previous=("file_check","P0","P1")[i]
        for row in ledger:
            ds=row["dataset"]
            if row[previous]!=OK:
                continue
            if ds not in datasets:
                row[stage]="blocked_"+sources[ds]["status"]
                continue
            tic=time.monotonic()
            try:
                c,g=evaluate(stage,root,row,datasets[ds],cache,device)
                items.extend(c)
                groups.extend(g)
                row[stage]=OK
            except Exception as e:
                row[stage]=reason(e)
            elapsed=round(time.monotonic()-tic,3)
            events.append(dict(utc=stamp(),stage=stage,dataset=ds,seed=row["seed"],train_rule=row["train_rule"],
                               status=row[stage],seconds=elapsed))
            print("R49",stage,ds,row["train_rule"],row["seed"],row[stage],elapsed,"s",flush=True)


def pack(folder):
    sums="".join(sha(p.read_bytes())+"  "+p.name+"\n" for p in sorted(folder.iterdir()))
    (folder/"SHA256SUMS.txt").write_bytes(sums.encode())
    out=folder.with_suffix(".zip")
    with ZipFile(out,"x",ZIP_DEFLATED,compresslevel=8) as z:
        for f in sorted(folder.iterdir()):
            z.write(f,f.name)
    with ZipFile(out) as z:
        check(z.testzip() is None and all(sha(z.read(s[66:]))==s[:64] for s in sums.splitlines()),"bad_zip")
    digest=sha(out.read_bytes())
    with out.with_suffix(".sha256").open("x",encoding="utf-8") as f:
        f.write(digest+"  "+out.name+"\n")
    return digest


def finish(folder,rows,sources,env,events,items,groups):
    # Source files and aggregate-only evidence are the entire allowlist.
    for name in NAMES:
        (folder/name).write_bytes((HERE/name).read_bytes())
    write(folder/"inventory.csv",rows)
    write(folder/"dialogue_counts.csv",items,INPUT)
    summarize(folder,groups)
    report=reproduce.run(folder)
    dump(folder/"input_checks.json",sources)
    dump(folder/"events.json",events)
    env["end_utc"]=stamp()
    dump(folder/"environment.json",env)
    passed={k:sum(r[k]==OK for r in rows) for k in ("file_check","P0","P1","P2")}
    pending=[{k:r[k] for k in ("dataset","train_rule","seed","selected_epoch","expected_location","file_check","P0","P1","P2")}
             for r in rows if r["P2"]!=OK]
    missing_history = any(s != OK for s in sources.get("history",{}).values())
    status="LOCAL_HISTORY_ONLY" if env["offline"] else ("PARTIAL" if pending or missing_history else "COMPLETE")
    dump(folder/"status.json",dict(status=status,passed=passed,pending=pending,updates=0,test_policy="HOLD"))
    msg=["# R49 后续补实验 · 原划分 Dev", "", "状态为 "+status+"。仅使用 −P 配置，未训练、调参或重选轮。R16 shared 冻结，表 9 留空。","",
         f'本次验收通过的权重有 {passed["file_check"]}/20 份。原规则复现 {passed["P0"]}/20，整段切换 {passed["P1"]}/20，单话轮替换 {passed["P2"]}/20。',
         "历史预测复算单列，不能替代本次固定权重推理。", ""]
    if env["offline"]:
        msg.append("本地历史回传中没有这 20 份正式权重。以下现场状态均待核，不能据此断定服务器缺失。")
    for ds in LABELS:
        data=report["datasets"][ds]
        h=data["historical"]["native"]
        msg+=["","## "+ds,""]
        if "mean_pp" in h:
            msg+=["历史独立训练的原规则 S−M 为 {:+.4f} ± {:.4f} 个百分点，正差 {}/5，条件 95% 区间 [{:+.4f}, {:+.4f}]。".format(
                  h["mean_pp"],h["sd_pp"],h["positive"],*h["ci95_pp"])]
        else:
            msg+=["历史复算档案缺项，原因 "+sources["history"][ds]+"。未以新预测填补，现场复现另核对固定分数和逐句预测摘要。"]
        msg+=[data["conclusion"]]
        if not env["offline"]:
            msg+=["现场输入核查记录为 "+sources.get(ds,{}).get("status",sources.get("blocked","unknown"))+"，详见 input_checks.json。"]
    msg+=["","## 缺项与证据边界","",
          "每行依次给出库、训练规则、种子、历史选中轮、权重核查、原规则、整段切换及独立替换。逐份路径和校验值见 inventory.csv。",""]
    for r in pending:
        msg.append("- {dataset} {train_rule} {seed} E{selected_epoch}　{file_check} / {P0} / {P1} / {P2}".format(**r))
    if not pending:
        msg+=["本次 20 份权重已全部完成三阶段。"]
    msg+=["","原划分 IEMOCAP 存在说话人重叠。不能据此声称说话人独立。上游特征监督、预处理拟合划分及未来上下文仍需来源证明。"
         "单话轮拼接分数只用于诊断。不得将差值归因于单一说话人身份因素，也不得替换为独立评估。"]
    (folder/"00_结果与缺项.md").write_bytes(("\n".join(msg)+"\n").encode())
    digest=pack(folder)
    print("R49_PACKAGE",status,passed,digest,flush=True)


def main():
    from scripts.dev.check_workstream import WORKSTREAMS
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    ap.add_argument("--head",required=True)
    args=ap.parse_args()
    os.umask(0o077)
    root=Path(WORKSTREAMS["multidag"]["ubuntu"]).parent
    folder=args.output.absolute()
    batches=root/WORK/"outputs/20270102/merc_r49/analysis/batches"
    check(Path.cwd()==root/WORK and sys.platform.startswith("linux") and HERE==folder.parent/"kit"
          and folder.name=="r49_supplement" and folder.parent.parent==batches,"incorrect_runtime_directory")
    check(folder.resolve()==folder and not folder.with_suffix(".zip").exists()
          and not folder.with_suffix(".sha256").exists() and not folder.exists(),"output_exists")
    receipt_info=json.loads((HERE/"git_receipt.json").read_bytes())
    check(receipt_info["head"]==args.head and re.fullmatch(r"[a-f0-9]{40}",args.head),"wrong_revision")
    plan=load_plan(HERE/"plan.json")
    env=dict(offline=False,start_utc=stamp(),python=platform.python_version(),numpy=np.__version__,
             platform=platform.system(),runtime_revision=args.head,base_revision=REV,updates=0,training=False,test_policy="HOLD",
             test_forward_count=0,test_evaluation_count=0,test_labels_inspected=0,test_loader_built=0,
             test_checkpoint_selection_count=0,command="bash scripts/workflows/benchmarks/merc_r49.sh "+args.head)
    sources,events={},[]
    sources["history"]=prepare_history(HERE,root,plan)
    print("R49_HISTORY",sources["history"],flush=True)
    refs=read(HERE/"checkpoints.csv")
    apply_pins(refs,plan)
    ledger=inventory(root,refs,False)
    failures=[r for r in ledger if r["file_check"]!=OK]
    for r in failures:
        print("R49_INVENTORY",r["dataset"],r["train_rule"],r["seed"],r["selected_epoch"],r["file_check"],flush=True)
    print("R49_INVENTORY_COMPLETE",len(ledger)-len(failures),"/20",flush=True)
    items=read(HERE/"historical_counts.csv")
    groups=read(HERE/"historical_strata.csv")
    execute(root,ledger,env,events,sources,items,groups)
    folder.mkdir()
    finish(folder,ledger,sources,env,events,items,groups)


if __name__=="__main__":
    main()
