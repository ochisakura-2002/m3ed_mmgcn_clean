"""R37 Dev-only return. Whitelist tables and omit weights, raw IDs, features and scores."""
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from statistics import mean
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_paper_validation import training as validation
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as mr
from scripts.runtime.multidag_cl_r3_screen.evidence import inside, require
from scripts.runtime.multidag_cl_supplement import bundle, probes
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from . import analysis, history, training

LABELS = {"iemocap": ("hap", "sad", "neu", "ang", "exc", "fru"),
          "meld": ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")}
HEADERS = {
    "classwise.csv": "dataset,split,mode,seed,epoch,class_id,emotion,support,predicted,tp,precision_pct,recall_pct,f1_pct",
    "confusion.csv": "dataset,split,mode,seed,epoch,true_id,pred_id,count",
    "epochs.csv": "dataset,split,mode,seed,epoch,updates,dev_ce,n,correct,weighted_f1_pct,accuracy_pct,macro_f1_pct,uar_pct,is_selected",
    "manifest.csv": "dataset,split,mode,parent_mode,single_change,seed,origin,status,selected_epoch,config_sha256,checkpoint_sha256,feature_set,notes",
    "mask_runs.csv": "dataset,split,mode,seed,epoch,policy,channels,added_missing_pct,masked_turns,mask_id,mask_sha256,weighted_f1_pct,accuracy_pct,macro_f1_pct,uar_pct,drop_pp",
    "mask_summary.csv": "dataset,split,mode,policy,channels,added_missing_pct,seed_count,masks_per_seed,weighted_f1_pct_mean,weighted_f1_pct_sd,drop_pp_mean,drop_pp_sd",
    "paired.csv": "dataset,split,left,right,metric,selection,seed,n_pairs,delta_pp,mean_pp,sd_pp,positive,ties,negative,bootstrap_reps,joint_lo,joint_hi",
    "predictions.csv": "dataset,split,mode,seed,epoch,dialogue_id,utterance_id,turn,speaker_id,true_id,pred_id,visible_A,visible_V,visible_T,reference_turn,eligible,correct",
    "selected.csv": "dataset,split,mode,seed,epoch,n,correct,weighted_f1_pct,accuracy_pct,macro_f1_pct,uar_pct,train_params,deployed_params",
    "strata.csv": "dataset,split,left,right,seed,turn_group,label_change,common_visibility,n,left_only_correct,right_only_correct,both_correct,both_wrong,net_correct,left_reversion_errors,right_reversion_errors,shift_errors_left,shift_errors_right",
    "timing.csv": "dataset,split,mode,seed,device,dtype,batch_size,length_bin,dialogues,warmups,measurements,median_ms,p95_ms,peak_extra_MiB,scope"
}


def csv_bytes(name, rows):
    fields = HEADERS[name].split(",") if name in HEADERS else []
    if rows:
        require(set(fields) <= rows[0].keys(), "missing R37 column in " + name)
        fields.extend(k for k in rows[0] if k not in fields)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def population(rec, data, ds):
    """Derive availability from the same Dev batches as inference, never from error labels."""
    keys = rec[ds]["dev_keys"]
    require(validation.population(ds, data[ds], rec) == keys, "Dev pairing changed")
    visible = []
    for _, args, y in validation.batches(ds, data[ds], rec, torch.device("cpu"), "dev"):
        valid, native = probes._native(ds, args)
        require(torch.equal(valid, y.ge(0)), "Dev validity differs")
        visible.extend(native[valid].long().tolist())
    require(len(visible) == len(keys) == rec[ds]["counts"]["dev"][1], "visibility coverage")
    numbers, seen, local, result = {}, {}, {}, []
    for (did, turn, speaker, true, _, _), (a, v, t) in zip(keys, visible):
        anon = numbers.setdefault(did, f"{ds[0]}{len(numbers)+1:04d}")
        speakers = local.setdefault(did, {})
        code = speakers.setdefault(speaker, len(speakers))
        row = dict(dialogue_id=anon, utterance_id=f"{anon}_{turn:04d}", turn=turn, speaker_id=code,
                   true_id=true, visible_A=a, visible_V=v, visible_T=t)
        result.append((row, seen.get((did, speaker))))
        seen[did, speaker] = turn
    require(len(numbers) == rec[ds]["counts"]["dev"][0], "dialogue count drift")
    return result


def reference(mode, turn, last):
    arm = mode[3:] if mode.startswith("np_") else mode
    if arm == "adjacent":
        return (turn - 1 if turn else None), int(turn > 0)
    if arm == "adjacent_matched":
        return (turn - 1 if last is not None else None), int(last is not None)
    if arm in ("no_change", "no_context"):
        return None, 0
    if arm in ("shared", "no_prototype", "no_tracks", "last_hop", "no_balance",
               "no_product", "no_modulation", "no_aux", "half_delta", "single_delta", "hard_ce"):
        return last, int(last is not None)
    return None, None


def _rates(dev):
    # Dev accuracy for reporting uses the integer numerator and denominator.
    return dict(n=dev["n"], correct=dev["correct"], weighted_f1_pct=100*dev["weighted_f1"],
                accuracy_pct=100*dev["correct"]/dev["n"],
                macro_f1_pct=100*dev["macro_f1"] if dev.get("macro_f1") is not None else None,
                uar_pct=100*mean(dev["recall"]) if dev.get("recall") else None)


def _one(tables, ds, mode, seed, fit, turns):
    ident = dict(dataset=ds, split="Dev", mode=mode, seed=seed)
    selected = fit["selected"]
    fresh = mode in training.MODES
    meta = dict(ident, selected_epoch=selected, config_sha256=fit["config_sha256"],
                checkpoint_sha256=fit["best_sha256"], origin=fit["origin"], status=fit["predictions_status"],
                parent_mode=training.LOSS if fresh else "", single_change=mode[3:] if fresh else "",
                feature_set=ds+"_train_dev", checkpoint_status=fit["checkpoint_status"],
                result_sha256=fit["result_sha256"], version=fit["version"],
                notes="planned_np_control" if fresh else "historical_reuse")
    tables["manifest.csv"].append(meta)
    if fit["best"] is None:
        require(not fresh, "missing new prediction")
        return
    rows = [r for r in fit["history"] if r.get("dev")]
    require(rows and selected == max(rows, key=mr.selection)["epoch"], "selected epoch differs")
    chosen = next(r for r in rows if r["epoch"] == selected)
    for r in rows:
        dev = r["dev"]
        tables["epochs.csv"].append(dict(ident, epoch=r["epoch"], updates=r.get("updates", len(r["steps"])),
                                         dev_ce=dev["loss"], is_selected=int(r["epoch"] == selected),
                                         lr=r["lr"], train_ce=r["fit"].get("loss"), **_rates(dev)))
    pred = [x.index(max(x)) for x in fit["best"]]
    truth = [t["true_id"] for t, _ in turns]
    labels = LABELS[ds]
    actual = validation.metrics(truth, fit["best"], len(labels))
    stored = chosen["dev"]
    require(pred == chosen["predicted"] and actual["confusion"] == stored["confusion"]
            and actual["correct"] == stored["correct"] and all(
                math.isclose(actual[k], stored[k], abs_tol=1e-12)
                for k in ("macro_f1", "weighted_f1", "loss", "accuracy")), "unaligned selected Dev rows")
    key = dict(ident, epoch=selected)
    tables["selected.csv"].append(dict(key, train_params=fit["train_params"], deployed_params=fit["deployed_params"],
                                       dev_ce=actual["loss"], **_rates(actual)))
    for p, (row, last) in zip(pred, turns):
        ref, eligible = reference(mode, row["turn"], last)
        tables["predictions.csv"].append(dict(key, **row, pred_id=p, reference_turn=ref, eligible=eligible,
                                              correct=int(p == row["true_id"])))
    matrix = actual["confusion"]
    for i, label in enumerate(labels):
        n, count = sum(matrix[i]), sum(r[i] for r in matrix)
        hit = matrix[i][i]
        tables["classwise.csv"].append(dict(key, class_id=i, emotion=label, support=n, predicted=count, tp=hit,
                                             precision_pct=100*hit/max(1, count), recall_pct=100*hit/max(1, n),
                                             f1_pct=200*hit/max(1, n+count)))
        for j, value in enumerate(matrix[i]):
            tables["confusion.csv"].append(dict(key, true_id=i, pred_id=j, count=value))


def basic_tables(fits, turns):
    tables = {name+".csv": [] for name in ("manifest", "selected", "epochs", "predictions", "classwise", "confusion")}
    for (ds, mode, seed), fit in sorted(fits.items()):
        _one(tables, ds, mode, seed, fit, turns[ds])
    return tables


def verify(path, digest):
    require(sha256_file(path) == digest, "R37 archive SHA mismatch")
    with ZipFile(path) as z:
        hashes = json.loads(z.read("manifest.json"))
        require(set(hashes) >= HEADERS.keys() and set(z.namelist()) == set(hashes) | {"manifest.json"}
                and len(z.infolist()) == len(hashes)+1, "R37 member list changed")
        for name, h in hashes.items():
            require("/" not in name and "\\" not in name and name.endswith((".csv", ".json", ".md", ".txt"))
                    and sha256(z.read(name)).hexdigest() == h, "R37 member digest mismatch")
        report = json.loads(z.read("report.json"))
        validate_hold(report["hold"])
    return dict(report["counts"], archive=str(path), sha256=digest)


def seal(path, files):
    """Publish once. A crash between the ZIP and sidecar is recoverable."""
    hashes = {k: sha256(v).hexdigest() for k, v in files.items()}
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        part = path.parent / tmp.name
    try:
        with ZipFile(part, "w") as z:
            for k, raw in sorted(dict(files, **{"manifest.json": bundle.as_json(hashes)}).items()):
                z.writestr(ZipInfo(k), raw, compress_type=ZIP_DEFLATED)
        digest = sha256_file(part)
        info = verify(part, digest)
        if path.exists():
            require(sha256_file(path) == digest, "different R37 return already exists")
        else:
            part.replace(path)
        sidecar = inside(path.with_suffix(".sha256"), path.parent)
        line = digest + "  " + path.name + "\n"
        if sidecar.exists():
            require(sidecar.read_text(encoding="ascii") == line, "existing R37 checksum differs")
        else:
            sidecar.write_bytes(line.encode("ascii"))
        return dict(info, archive=str(path))
    finally:
        part.unlink(missing_ok=True)


FEATURES = """# 特征和划分边界

两库沿用既有 Train/Dev 投影与顺序。指纹见 preflight.json。没有解码旧混合包，不使用 Test。
IEMOCAP 使用 Protocol A，训练集 100 段 4,830 句，开发集 20 段 980 句。两个划分共享 Ses04 两位演员，其中训练集含该会话 10 段 532 句。
这项评估存在说话人重叠。T/A/V 为 1024/1582/342 维。文本和语音沿用 AB1，视觉由历史语音行指纹一一对齐，模型按原投影的可见标志处理。
依据为 docs/research/deep_integrated_003/SCIENTIFIC_CONTRACT_AND_METRICS.md 和
docs/research/r2_diagnosis_implementation_005/04_POPULATION_LEAKAGE_PROVENANCE.md。

MELD 使用已核验分包，训练集 1,038 段 9,989 句，开发集 114 段 1,109 句。T/A/V 为 600/300/342 维。
继承 MMGCN 原 9 维说话人编码，以编码相等定义同人，不推断真实个体身份。有效文本可用，语音、视觉按全零行判定缺失。
依据为 scripts/runtime/multidag_cl_parallel_study/meld_data.py 和 scripts/runtime/multidag_cl_supplement/inputs.py。
对两库均无法从现存证据确认全部上游特征的提取版本、监督和归一化范围、池化与未来上下文。时序约束仅限固定输入到当前预测的模型计算。
"""

README = """# R37 · Dev 回传

manifest.csv 的 status 描述预测来源，checkpoint_status 单列权重是否存在且匹配。原始核验和配置见 preflight.json 与 plan.json。
训练种子为 42、100、2024、2026、3407。历史 R18 设计运行只计一次。新增对照仅在 IEMOCAP 使用 no_prototype 的双视图损失，原型系数为 0，推理系数为 0.5。
保持原日程，按完整 Dev 的 W-F1 最大、交叉熵最低、轮次最早选轮。epochs.csv 中 updates 是该轮的更新数，train_ce 和 dev_ce 是评估交叉熵。
类别编号从 0 开始，顺序见 report.json。矩阵行是真值，列是预测。比例 pct 以百分数表示，差值 pp 以百分点表示。类别没有预测时精确率按零计算。
predictions.csv 仅含匿名 Dev 键。话轮和参照位置从 0 开始，speaker_id 只在对话内有效。无参照位置留空，无对应机制的模型不填 eligible。
新增对照与历史分析分开，比较以同种子左减右计算。selected、late5、last 及剔除设计种子的规则分列。同一 Dev 上的事后比较不套用旧 Holm 校正。
配对联合区间按完整对话与训练种子同步有放回抽取 20,000 次，每次先在各个采样种子上重算 W-F1，再取配对均值。区间以当前选中检查点为条件。
旧 no_prototype 对 shared 的区间沿用 R37 S18，未在此重复估计。交叉分层、共同可见性与标签回退均为固定检查点上的事后分析。真实标签不进入模型预测。
遮蔽相对完整输入的降幅为正时表示性能降低。部分遮蔽先在种子内平均 5 个嵌套掩码，再按训练种子计算均值和样本标准差。0% 和 100% 复用完整输入及整路关闭。
计时仅针对通过核验的 IEMOCAP 去原型模型，单卡、FP32、批量 1、设备驻留特征，不含数据加载。按 R29 的预热、同步和测量口径执行，不由参数量推断速度。
ZIP 内 SHA256SUMS.txt 核验结果文件。manifest.json 另记所有成员摘要。权重、特征、逐句 logits 和完整收据保留在服务器。
"""


def collect(path, rec, checks, state, fits, turns, masks):
    validate_hold(rec["hold"])
    tiny = rec["synthetic"]
    plan = rec["r37_training"]
    require(len(fits) == 44*len(rec["seed_list"]) + plan["max_fits"], "unexpected R37 panel")
    tables = basic_tables(fits, turns)
    tables.update(history.probe_tables(masks))
    tables.update(analysis.tables(tables["predictions.csv"], tables["epochs.csv"], tiny=tiny))
    train_rows = [r for r in tables["epochs.csv"] if r["mode"] in training.MODES]
    total = sum(r["updates"] for r in train_rows)
    require(total == plan["max_updates"] and len(train_rows) == plan["max_fits"]*rec["iemocap"]["epochs"],
            "incomplete R37 training")
    counts = dict(synthetic=tiny, historical=len(fits)-plan["max_fits"], fits=plan["max_fits"],
                  updates=total, epochs=len(train_rows), meld_fits=0, mask_rows=len(tables["mask_runs.csv"]),
                  selected=len(tables["selected.csv"]), dev_predictions=len(tables["predictions.csv"]))
    missing = ["# 缺项与协议边界", "", "MELD 新消融按用户选择暂缓。沿用原划分，独立测试保持空白。",
               "历史开关与新增去原型对照分列。旧 P 的计时和既有联合区间不重复估计。缺少原始日志时仅保留可核实的轮次。"]
    if tiny:
        missing.append("仅为合成流程测试，不能引用为研究数据。")
    for row in tables["manifest.csv"]:
        if (row["checkpoint_status"] not in ("ok", "synthetic")
                or row["status"] not in ("verified_result", "synthetic", "new_verified")):
            missing.append(f"- {row['dataset']}/{row['mode']}/{row['seed']}  {row['checkpoint_status']}  {row['status']}")
    for m in masks:
        if m["reason"]:
            missing.append(f"- IEMOCAP no_prototype s{m['seed']}  {m['reason']}")
    lost = sum(not m["rows"] for m in masks)
    if lost:
        missing.append(f"重放缺 {lost} 个种子。先找原件，若需恢复训练，最多另需 {lost*30} 轮、{lost*210} 更新，本批不自动恢复训练。")
    missing.append(f"重启前记录的异常次数为 {len(state['failures'])}。详见 failures.json。")
    files = {name: csv_bytes(name, rows) for name, rows in tables.items() if rows or name in HEADERS}
    files["features.md"] = FEATURES.encode()
    files["missing.md"] = ("\n".join(missing)+"\n").encode()
    files["readme.md"] = README.encode()
    files["failures.json"] = bundle.as_json(state["failures"])
    files["plan.json"] = bundle.as_json(dict(review=rec["r37"], training=plan, original=rec["plan"]))
    files["preflight.json"] = bundle.as_json(dict(checks, inputs=rec["supplement_inputs"]))
    files["sources.json"] = bundle.as_json(rec["sources"])
    files["report.json"] = bundle.as_json(dict(schema="r37_np_dev_v1", head=rec["head"], counts=counts,
                                                hold=rec["hold"], binding=rec["binding_sha256"], labels=LABELS,
                                                table_rows={name: len(rows) for name, rows in tables.items()}))
    files["SHA256SUMS.txt"] = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())).encode()
    return seal(path, files)
