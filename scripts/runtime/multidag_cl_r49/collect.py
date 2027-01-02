"""Join explicitly successful packages, without adding private logs or data."""
import io
import json
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile,ZIP_STORED


def require(value):
    if not value:
        raise ValueError("return_validation_failed")


def digest(b):
    return sha256(b).hexdigest()


def collect(folder,p37,rc37,rc49,frozen=None):
    data={}
    report={"R37_exit":rc37,"R49_exit":rc49,"test_policy":"HOLD","training_updates":0}
    for label,path,rc in (("R37",p37,rc37),("R49",folder/"r49_supplement.zip",rc49)):
        report[label]="FAILED"
        if rc:
            print(label,"FAILED",rc,"see host log")
            continue
        try:
            require(path.resolve()==path and path.is_file() and path.stat().st_size<64<<20)
            side=path.with_suffix(".sha256")
            require(side.resolve()==side and side.is_file())
            b=path.read_bytes()
            h=digest(b)
            require(side.read_text(encoding="utf-8").strip()==h+"  "+path.name)
            with ZipFile(io.BytesIO(b)) as z:
                require(z.testzip() is None)
                names=z.namelist()
                require(len(set(names))==len(names) and all("/" not in n and "\\" not in n for n in names))
                for line in z.read("SHA256SUMS.txt").decode().splitlines():
                    require(digest(z.read(line[66:]))==line[:64])
                if label=="R37":
                    info=json.loads(z.read("report.json"))
                    require(len(names)==39 and info["synthetic"] is False and info["counts"]["fusion_combinations"]==30
                            and info["counts"]["forwards"]==info["counts"]["updates"]==0)
                    report[label]="COMPLETE"
                else:
                    status=json.loads(z.read("status.json"))
                    require(status["status"] in ("COMPLETE","PARTIAL") and status["updates"]==0)
                    report[label]=status["status"]
                    report["R49_passed"]=status["passed"]
            data[path.name]=b
            data[side.name]=side.read_bytes()
        except Exception as e:
            report[label]="VERIFICATION_FAILED"
            print(label,report[label],type(e).__name__)
    if frozen is not None:
        data["frozen_check.json"]=(json.dumps(frozen,indent=2)+"\n").encode()
        report["R16"]=frozen["status"]
    report["complete"]=(frozen is None or frozen["status"]=="PASS") and all(report[k]=="COMPLETE" for k in ("R37","R49"))
    data["status.json"]=(json.dumps(report,indent=2)+"\n").encode()
    data["SHA256SUMS.txt"]="".join(digest(b)+"  "+n+"\n" for n,b in sorted(data.items())).encode()
    target=folder/"R37_R49_return.zip"
    with ZipFile(target,"x",ZIP_STORED) as z:
        for name,b in sorted(data.items()):
            z.writestr(name,b)
    with ZipFile(target) as z:
        require(z.testzip() is None and all(z.read(n)==b for n,b in data.items()))
    outer=digest(target.read_bytes())
    with target.with_suffix(".zip.sha256").open("x",encoding="utf-8") as f:
        f.write(outer+"  "+target.name+"\n")
    print("BOTH_COMPLETE" if report["complete"] else "PARTIAL_RETURN",json.dumps(report),flush=True)
    print("RETURN="+str(target),flush=True)
    print("SHA256="+outer,flush=True)
    return report
