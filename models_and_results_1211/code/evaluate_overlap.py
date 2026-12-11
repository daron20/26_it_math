import os,re,csv,glob,json,sys
import numpy as np, cv2
from ultralytics import YOLO
root=os.getcwd()  # 저장소 루트에서 실행
ds=os.path.abspath(sys.argv[1] if len(sys.argv)>1 else "dataset_mix_1210t"); out=os.path.abspath(r"runs\eval_1210a"); work=out+r"\work"; os.makedirs(work,exist_ok=True)
NAMES=["pet","can","glass","paper","other","vinyl"]
models={"mix_1210a":r"runs\mix_1210a\weights\best.pt","mix_1210t":r"runs\mix_1210t\weights\best.pt","v4b":r"runs\segment\mix_v4b\weights\best.pt"}
subs=["test_cam_1209_crop","test_cam_1130_crop","test_aihub"]
def nlab(p):
    lp=p.replace("\\images\\","\\labels\\").rsplit(".",1)[0]+".txt"
    return len([l for l in open(lp) if l.strip()]),lp
groups={}
for s in subs:
    imgs=sorted(glob.glob(ds+rf"\images\{s}\*.jpg"))
    g={"all":imgs,"overlap":[],"single":[]}
    for p in imgs:
        k,_=nlab(p)
        if s=="test_cam_1209_crop":
            sc=int(re.search(r"_A_s(\d+)",os.path.basename(p)).group(1)); ov= sc>=114
        else: ov= k>=2
        g["overlap" if ov else "single"].append(p)
    groups[s]=g
    for n,l in g.items():
        open(work+rf"\{s}_{n}.txt","w").write("\n".join(l)+"\n")
        open(work+rf"\{s}_{n}.yaml","w",encoding="utf-8").write(f"path: {ds}\ntrain: images/train\nval: images/val\ntest: {work}\\{s}_{n}.txt\nnames:\n"+"".join(f"  {i}: {n_}\n" for i,n_ in enumerate(NAMES)))
print({s:{n:len(l) for n,l in g.items()} for s,g in groups.items()},flush=True)
rows=[]; cls_rows=[]
for mn,mp in models.items():
    model=YOLO(mp)
    for s in subs:
        for n in ["all","overlap","single"]:
            if not groups[s][n]: continue
            m=model.val(data=work+rf"\{s}_{n}.yaml",split="test",imgsz=640,batch=8,plots=False,verbose=False,device=0,workers=0,project=out,name=f"{mn}_{s}_{n}",exist_ok=True)
            sg=m.seg
            rows.append([mn,s,n,len(groups[s][n]),sg.map50,sg.map,sg.mp,sg.mr])
            for i,c in enumerate(sg.ap_class_index):
                cls_rows.append([mn,s,n,NAMES[int(c)],float(sg.ap50[i]),float(sg.ap[i]),float(sg.p[i]),float(sg.r[i])])
            print(mn,s,n,round(sg.map50,3),round(sg.map,3),flush=True)
with open(out+r"\scores_overall.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["model","test","subset","n_imgs","mask_mAP50","mask_mAP50-95","P","R"]); w.writerows(rows)
with open(out+r"\scores_by_class.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["model","test","subset","class","mask_mAP50","mask_mAP50-95","P","R"]); w.writerows(cls_rows)
print("EVAL_DONE",flush=True)


