# 独立复核记录

下列为本轮额外运行的审计代码。以仓库根目录、RUNBOOK 中的单线程条件与原环境 python -B - 执行。只针对本机本批受信合成文件，使用静态结果 SHA 及 checkpoint 摘要。仅持 ZIP 时可直接复算末节门禁，将 d 设为解压的审核文档目录即可。禁止把路径换成真实资产。历史失败的临时批无需重启。

## 生成 NUMERICS.json

```python
from scripts.runtime.multidag_cl_v2_ahr.qualification import *
import json,pathlib
r=report()
pathlib.Path('docs/research/merc_v2_ahr/NUMERICS.json').write_text(json.dumps(r,indent=2,allow_nan=False))

```

## 独立回读、OFF 随机带、投影、状态定位

```python
from pathlib import Path
import hashlib, json, sys
import torch
from scripts.workflows.benchmarks import run_merc_v2_ahr as cli
from scripts.runtime.multidag_cl_v2_ahr.runtime import make_runtime, json_identity, training_rng_identity
from scripts.runtime.multidag_cl_v2_ahr.reference import freeze, exact, digest, SOURCES
from scripts.runtime.multidag_cl_deep_integrated_003.history import verify_frozen_source
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_paper_reimplementation.checkpoint import load_checkpoint
from scripts.runtime.multidag_cl_chain04.checks import compare_paths, difference
from models.experimental.v2_ahr.online import AHROnline
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import interventions
D=Path("docs/research/merc_v2_ahr")
home=cli.HOME/"s00calendar01"
desc=cli.read(home/"descriptor.json")
assert freeze(synthetic=True)==desc["binding"]["source"]
assert verify_frozen_source()==cli.read(D/"F0_CHECK.json")["inventory"]
frozen=json.loads(Path("docs/research/merc_chain04/SOURCE_MANIFEST.json").read_bytes())["files"]
closure={}
for name,mod in list(sys.modules.items()):
 f=getattr(mod,"__file__",None)
 if not f or not f.endswith(".py") or not Path(f).is_absolute() or not Path(f).resolve().is_relative_to(cli.ROOT):continue
 key=Path(f).resolve().relative_to(cli.ROOT).as_posix()
 assert key in frozen or key in SOURCES,key
 closure[key]=digest(Path(key).read_bytes())
(D/"IMPORT_CLOSURE.json").write_bytes(cli.analysis.encode(closure))
result=home/"run/result.json"
exact(cli.sha256_file(result),"50a965b7e859005664af2ff3e6fd735eeac1b8ebf43f1e0cc5b7a4ccb2b79eb9")
r=cli.read(result)
native=make_runtime("OFF","calendar",synthetic_only=True,binding="replay")
assert all(v==r["initialization"][k] for k,v in native.initialization.items())
assert native.audit_sampler(epochs=30)==cli.read(home/"sampler_tape.json")
rng=lambda:json_identity(training_rng_identity(torch.device("cpu")))
masks=[]
for i,epoch in enumerate(r["history"],1):
 batches=list(native.loader("train",epoch=i))
 assert [len(batch["labels"]) for batch in batches]==[16]*6+[4]
 for b,step in zip(batches,epoch["steps"]):
  assert rng()==step["rng_before_sha256"]
  shape=[*b["attention_mask"].shape,300]
  assert step["dropout"]==[{"shape":shape,"training":True}]
  mask=native.model.classifier[4](torch.ones(shape))
  masks.append(digest(mask.numpy().tobytes()))
  assert rng()==step["rng_after_sha256"]
assert len(masks)==210
artifacts={}
for name,sha in r["checkpoints"].items():
 p=home/"run/checkpoints"/name
 exact(cli.sha256_file(p),sha)
 artifacts[name]=load_checkpoint(p,torch.device("cpu"))
runtime=make_runtime("AHR","calendar",synthetic_only=True,binding=r["experiment"]["binding"])
best=artifacts["best_model.pt"]
last=artifacts["last_model.pt"]
for checkpoint in (last,best):
 runtime.validate_checkpoint(checkpoint)
assert best["history"]==last["history"][:best["epoch"]]
assert last["history"]==r["history"] and last["epoch"]==30 and best["epoch"]==r["best_epoch"]
model=runtime.model.eval()
model.load_state_dict(best["model_state_dict"])
deploy=model.deployment()
for k,t in deploy.state_dict().items():
 other=artifacts["deploy_state_dict.pt"][k]
 assert torch.equal(t,other) if torch.is_tensor(t) else t==other
deploy.load_state_dict(artifacts["deploy_state_dict.pt"])
online=AHROnline(deploy)
views=[]
pred=[]
for b in runtime.loader("dev"):
 inp=checked_input(b,"cpu")
 checks,raw=compare_paths(AHROnline(model),online,inp)
 valid=inp["attention_mask"]
 z,other=interventions(online,inp)
 pred.extend(raw["dense"][valid].argmax(-1).tolist())
 views.append({"native":checks,"probabilities":{k:difference(raw[k][valid].softmax(-1),raw["dense"][valid].softmax(-1)) for k in ("step","scan")}})
assert pred==[p["predicted_label"] for p in r["Best"]["predictions"]]
report={"scope":"CPU_SYNTHETIC_ONLY","loaded_project_files":len(closure),"F0_recheck":True,"common_init_and_sampler_equal":True,
        "dropout_shapes_rng_before_after_equal":len(masks),"OFF_replay_masks_sha":digest(cli.analysis.encode(masks)),
        "best_epoch":best["epoch"],"last_epoch":last["epoch"],"best_history_is_prefix":True,"deployment_is_exact_projection":True,
        "best_dev_prediction_matches":len(pred),"best_online":views}
(D/"CALENDAR_RECHECK.json").write_bytes(cli.analysis.encode(report))
print(len(closure),len(masks),len(pred),[v["native"]["required_pass"] for v in views],[[d["outside"] for d in v["probabilities"].values()] for v in views])
from scripts.runtime.multidag_cl_v2_ahr.qualification import stats
from scripts.runtime.multidag_cl_chain04.checks import step_rows
@torch.inference_mode()
def drift(adapter, group):
    source, e=adapter.dense(**group,observe=True)
    reference=adapter.details(e)
    first=(e.speaker_slot==0)
    initial=e.h0[...,None,:]*torch.stack((first,(~first)&e.valid),-1)[...,None]
    writing=torch.cat((initial.unsqueeze(3),e.track_states[:,:,:,:3]),3)
    target=writing.transpose(2,3).double().cumsum(1)
    samples={}
    for i,turns in enumerate(step_rows(group)):
        live=adapter.initial_state(track_support=True)
        fixed=adapter.initial_state()
        for j,turn in enumerate(turns):
            z,live,obs=adapter.step(live,**turn,observe=True)
            slot=int(e.speaker_slot[i,j])
            z2,s,tracks,h,c=adapter._step_h0(fixed,e.h0[i,j],slot,observe=True)
            fixed=type(fixed)(s,j+1,live.speakers)
            det=adapter.details(obs)
            def record(name,value,ref):
                samples.setdefault(name,[]).append((value,ref))
            for name in ('U','C','BU','BC','anchor_logits','difference','logits'):
                record(name,det[name],reference[name][i,j])
            for key,mat in (('actual',live.sums),('fixed_x',s)):
                record(key+'_raw',mat,target[i,j])
                record(key+'_normalized',mat.double()/(j+1),target[i,j]/(j+1))
            for key,mixed,history in [('actual',obs.track_states,obs.strict_history),('fixed_x',tracks,h)]:
                for layer in range(4):
                    record(key+'_H'+str(layer+1),history[:,layer],e.strict_history[i,j,:,layer])
                    record(key+'_M'+str(layer+1),mixed[:,layer],e.track_states[i,j,:,layer])
            record('fixed_x_logits',z2,source.logits_ta[i,j])
    return {k:stats(*[torch.stack(g) for g in zip(*v)]) for k,v in samples.items()}
def measure(adapter):
    return [drift(adapter,checked_input(b,"cpu")) for b in runtime.loader("dev")]
more={"synthetic_Best":measure(online),"synthetic_initial":measure(AHROnline(cli.make_runtime("AHR","tiny",synthetic_only=True,binding="audit").model.eval()))}
(D/"STATE_RECHECK.json").write_bytes(cli.analysis.encode(more))
print({k:[{n:v["outside"] for n,v in item.items() if v["outside"]} for item in groups] for k,groups in more.items()})
```

## 汇总门

末节作为额外外部门单独执行，状态已记录在 ONLINE_GATE.json。0 仍需审核原始和告警，2 表示 HOLD。本次退出 2。

```python
from pathlib import Path
import json,sys
d=Path("docs/research/merc_v2_ahr")
load=lambda name:json.loads((d/name).read_bytes())
raw=load("NUMERICS.json")
state=load("STATE_RECHECK.json")
best=load("CALENDAR_RECHECK.json")
output=all(q["output_pass"] for q in raw["online"]) and all(row["native"]["required_pass"] and
       all(s["outside"]==0 for s in row["probabilities"].values()) for row in best["best_online"])
counts={k:sum(group["actual_normalized"]["outside"] for group in values) for k,values in state.items()}
fixed={k:sum(group["fixed_x_normalized"]["outside"] for group in values) for k,values in state.items()}
stress=sum(r["normalized"]["outside"] for r in raw["state_2048"].values())
assert len(state)==2 and all(len(g)==2 for g in state.values())
status="HOLD" if not output or stress or any(counts.values()) or any(fixed.values()) else "REVIEW_RAW_WARN"
record={"scope":"S00_SYNTHETIC_ONLY","final_output":output,"normalized_outside":counts,
        "fixed_x_normalized_outside":fixed,"stress_normalized_outside":stress,
        "stress_raw_outside":sum(r["raw"]["outside"] for r in raw["state_2048"].values()),
        "numerical_gate":status,"deployment_authorized":False,"S01":False}
print(json.dumps(record))
sys.exit(2 if status=="HOLD" else 0)
```
