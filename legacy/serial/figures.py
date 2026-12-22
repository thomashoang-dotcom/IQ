"""Local figures for the three studies. Only completed rows enter the graphics."""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb

INK = "#16344a"
MUTE = "#4c6274"
IQ = "#006f72"
AM = "#ad4819"
LINE = "#d3dfe5"
PALE = "#f4f8fa"
TURNS = [5, 8, 10, 12, 15]
CITIES = ["London", "Dallas", "Denver", "Controlled", "500D", "Concave", "NYC"]
REGIMES = ["linear", "mild", "strong_concave", "strong_convex", "mixed", "nonlinear"]
LABEL = {"500D":"500 features", "NYC":"NYC sales", "strong_concave":"Strong concave",
         "strong_convex":"Strong convex", "mild":"Mild curvature", "mixed":"Mixed", 
         "linear":"Linear", "nonlinear":"Nonlinear"}
WIDTH = 14.2


def _name(s):
    return LABEL.get(str(s), str(s).replace("_"," ").title())


def _order(key):
    city, regime = key[:2]
    return (CITIES.index(city) if city in CITIES else 99, city,
            REGIMES.index(regime) if regime in REGIMES else 99, regime)


def _color(color, amount):
    return 1.0 - np.clip(amount, 0., 1.) * (1.0 - np.array(to_rgb(color)))


def _v(row, name):
    if row is None:
        return np.nan
    value = row.get(name)
    return float(value) if value is not None and pd.notna(value) else np.nan


def _pct(value):
    return "—" if not np.isfinite(value) else f"{value*100:.1f}"


class _Page:
    """Fixed physical type and spacing across partial and full runs."""
    def __init__(self, height, tag, title, subtitle):
        self.h = height
        self.fig = Figure(figsize=(WIDTH, height), facecolor="white")
        FigureCanvasAgg(self.fig)
        self.ax = self.fig.add_axes([0,0,1,1], xlim=(0,WIDTH), ylim=(height,0))
        self.ax.axis("off")
        self.txt(.32,.29,tag,9,IQ,True)
        self.txt(.32,.64,title,18,INK,True)
        self.txt(.32,.99,subtitle,10,MUTE)

    def txt(self,x,y,s,size=9,color=INK,bold=False,align="left"):
        self.ax.text(x,y,str(s),fontsize=size,ha=align,va="center",color=color,
                     fontfamily="DejaVu Sans",weight="bold" if bold else "normal")

    def line(self,x1,x2,y,color=LINE):
        self.ax.plot([x1,x2],[y,y],lw=.66,color=color,zorder=0)

    def rect(self,x,y,w,h,c):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor="none",zorder=-1))

    def save(self,dest,footer):
        self.line(.32,WIDTH-.32,self.h-.52)
        self.txt(.32,self.h-.27,footer,8.8,MUTE)
        self.fig.savefig(dest,format="png",dpi=148,facecolor="white")
        self.fig.clear()
        return dest.name


def _number(row, key):
    val = _v(row,key)
    return str(int(val)) if np.isfinite(val) else "—"


def _rows(frame, index, key):
    """Separate, precomputed strata. Never combine subgroup means or alpha."""
    for name, group in frame.groupby(index,sort=False):
        if group[key].duplicated().any():
            raise ValueError(f"Ambiguous plot rows for {name}. Check grouping fields.")
        yield name, {r[key]: r for _,r in group.iterrows()}


def _a_budget(dest,rows,label):
    h=.60
    page = _Page(2.69+h*len(rows), "A     /     RESPONSE BUDGET     •     "+label,
                 "How much does IQ recover with fewer responses?",
                 "Point estimates at ε = 0.05. IQ spends one response on the power range. AMPLe uses all 15 responses for pairwise choices.")
    page.txt(.32,1.34,"Catalog",9,MUTE,True)
    page.txt(1.61,1.34,"Utility",9,MUTE,True)
    page.txt(2.89,1.34,"Pairs",9,MUTE,True,"right")
    cols = ("precision", "recall", "full")
    titles = ("Precision", "Recall", "Full coverage")
    def value(r,side,col):
        if r is None or _v(r,"eligible")<=0:
            return np.nan
        y=_v(r,side+"_"+col)
        return y / _v(r,"eligible") if col=="full" else y
    for j,title in enumerate(titles):
        x=3.24+j*3.62
        page.txt(x,1.34,title+" (%)",11,INK,True)
        page.txt(x+2.17,1.34,"At 15 turns",8,MUTE)
        for k,t in enumerate(TURNS):
            page.txt(x+1.91*(t-5)/10,1.67,t,8,MUTE,False,"center")
        page.txt(x+2.49,1.67,"IQ",8.3,IQ,True,"right")
        page.txt(x+3.26,1.67,"AMPLe",8.3,AM,True,"right")
    y0=1.86
    for i,((city,truth),by) in enumerate(rows):
        y=y0+h*i
        if i%2==0: page.rect(.22,y,WIDTH-.44,h,PALE)
        if i==0 or rows[i-1][0][0]!=city:
            page.line(.22,WIDTH-.22,y)
        page.txt(.32,y+h/2,_name(city),9.3,INK,True)
        page.txt(1.61,y+h/2,_name(truth),8.7,MUTE)
        counts=[int(_v(r,"eligible")) for r in by.values() if np.isfinite(_v(r,"eligible"))]
        caption = "—" if not counts else (str(max(counts)) if len(set(counts))==1 else f"{min(counts)}–{max(counts)}")
        page.txt(2.89,y+h/2,caption,9,MUTE,False,"right")
        for j,col in enumerate(cols):
            x=3.24+j*3.62
            xs=x+1.91*(np.array(TURNS)-5)/10
            page.line(x,x+1.91,y+.10)
            page.line(x,x+1.91,y+h-.10)
            for side,c,dx in (("ref",AM,3.26),("iq",IQ,2.49)):
                vs=np.array([value(by.get(t),side,col) for t in TURNS])
                yy=y+h-.10-(h-.20)*vs
                page.ax.plot(xs,yy,ls="--" if side=="ref" else "-",color=c,lw=1.55,
                             marker="s" if side=="ref" else "o",ms=3.6,
                             mfc="white" if side=="ref" else c,mew=1.0)
                page.txt(x+dx,y+h/2,_pct(vs[-1]),8.9,c,True,"right")
    page.txt(.32,page.h-.67,"●  IQ at the indicated total",9,IQ,True)
    page.txt(3.37,page.h-.67,"□  AMPLe at 15",9,AM,True)
    page.txt(6.1,page.h-.67,"Horizontal axis = IQ responses. Every strip spans 0–100%. Gaps indicate missing budgets.",8.5,MUTE)
    return page.save(dest,"Full coverage counts the share of pairs retaining every target. Counts refer to completed pairs. Nested sizes, profiles and views can recur.")


def _a_alpha(dest,rows,label):
    h=.61
    page = _Page(2.39+h*len(rows), "A     /     ADDITIVE SLACK     •     "+label,
                 "Difference in mean α for fully covered point sets",
                 "Each cell shows IQ minus AMPLe at 15, then jointly covered / eligible pairs. A dash means that no comparison is available.")
    page.txt(.32,1.38,"Catalog",9,MUTE,True)
    page.txt(1.75,1.38,"Utility",9,MUTE,True)
    for j,t in enumerate(TURNS):
        page.txt(3.95+2.18*j,1.38,f"IQ at {t}",10,INK,True,"center")
    for i,((city,truth),by) in enumerate(rows):
        y=1.59+h*i
        if i==0 or rows[i-1][0][0]!=city:
            page.line(.28,WIDTH-.28,y-.012)
        page.txt(.32,y+h/2,_name(city),9.4,INK,True)
        page.txt(1.75,y+h/2,_name(truth),9,MUTE)
        for j,t in enumerate(TURNS):
            x=3.95+2.18*j
            r=by.get(t)
            diff=_v(r,"iq_alpha")-_v(r,"ref_alpha")
            valid=_v(r,"joint")>0 and np.isfinite(diff)
            c=(IQ if diff < -1e-12 else AM if diff>1e-12 else INK) if valid else MUTE
            page.rect(x-1.05,y,2.10,h-.032,_color(c,.125) if valid else PALE)
            number="—"
            if valid:
                number="0.0000" if abs(diff)<=1e-12 else f"{diff:+.4f}" if abs(diff)>=.00005 else f"{diff:+.1e}"
            page.txt(x,y+.19,number,10,c,True,"center")
            if r is not None:
                page.txt(x,y+.42,_number(r,"joint")+" / "+_number(r,"eligible"),8,MUTE,False,"center")
    page.txt(.32,page.h-.66,"Negative favors IQ",9,IQ,True)
    page.txt(2.98,page.h-.66,"Positive favors AMPLe",9,AM,True)
    page.txt(6.22,page.h-.66,"The subset can change with budget. Read these cells alongside full coverage.",8.7,MUTE)
    return page.save(dest,"α is defined only if all targets are retained. No missed case contributes zero. Signs use an absolute tolerance of 10⁻¹² before display rounding.")


def _b_models(dest,rows,label):
    arms=("IQ-Full","IQ-Shared","IQ-Linear","AMPLe")
    h=.35
    page=_Page(2.52+h*len(rows),"B     /     MODEL COMPARISON     •     "+label,
               "Utility models at 15 total responses",
               "Point estimates at ε = 0.05. Each method runs its own adaptive trajectory. Darker cells indicate higher percentages.")
    page.txt(.32,1.58,"Catalog",9,MUTE,True)
    page.txt(1.61,1.58,"Regime",9,MUTE,True)
    metrics=(("precision","Precision"),("recall","Recall"),("full","Full coverage"))
    for j,(_,heading) in enumerate(metrics):
        x=3.49+3.49*j
        page.txt(x+1.22,1.32,heading+" (%)",10.6,INK,True,"center")
        for k,title in enumerate(("Full","Shared","Linear","AMPLe")):
            page.txt(x+.81*k,1.62,title,8.4,MUTE,True,"center")
    for i,((city,regime),by) in enumerate(rows):
        y=1.80+h*i
        if i==0 or rows[i-1][0][0]!=city:
            page.line(.22,WIDTH-.22,y-.01)
            page.txt(.32,y+h*.47,_name(city),9.1,INK,True)
        page.txt(1.61,y+h*.47,_name(regime),8.4,MUTE)
        for j,(metric,_) in enumerate(metrics):
            for k,arm in enumerate(arms):
                x=3.49+3.49*j+.81*k
                r=by.get(arm)
                a=_v(r,metric)
                n=_v(r,"cases")
                if not (n>0 and np.isfinite(a)):a=np.nan
                elif metric=="full":a/=n
                page.rect(x-.39,y,.78,h-.022,_color(IQ,.05+.90*a) if np.isfinite(a) else PALE)
                page.txt(x,y+h*.46,_pct(a),8.6,"white" if a>=.68 else INK,False,"center")
    return page.save(dest,"Full, Shared and Linear are IQ variants. A dash marks a missing arm. During partial runs, counts can differ across methods. See B_models.csv for counts.")


def _runtime(dest,c,label):
    data=[]
    for (city,truth,opening), g in c.groupby(["city","truth","opening"],sort=False,dropna=False):
        pair=g[["qwen_seconds","bypass_seconds"]].apply(pd.to_numeric,errors="coerce")
        ok=np.isfinite(pair).all(axis=1)&(pair>0).all(axis=1)
        passed=g["decision_parity"].astype(str).str.lower().isin({"true","1","1.0"})
        if ok.any():
            q,b=pair.loc[ok].median()
            data.append((city,truth,opening,q,b,int(passed.sum()),len(g)))
    if not data:return None
    data.sort(key=_order)
    h=.43
    page=_Page(2.53+h*len(data),"C     /     OPENING COST     •     "+label,
               "Warm runtime and decision agreement",
               "Median time to a point set, in seconds on a logarithmic axis. Agreement counts paired sessions passing the decision checks.")
    times=np.asarray([r[3:5] for r in data])
    lower=math.floor(np.log10(times.min()))
    upper=max(lower+1,math.ceil(np.log10(times.max())))
    def xpos(x):return 4.22+5.20*(np.log10(x)-lower)/(upper-lower)
    for x,t in [(.32,"Catalog"),(1.55,"Utility"),(2.77,"Opening")]:
        page.txt(x,1.52,t,8.8,MUTE,True)
    for x,t,col in [(10.72,"Qwen (s)",AM),(12.17,"Bypass (s)",IQ),(13.81,"Agreement",INK)]:
        page.txt(x,1.52,t,8.9,col,True,"right")
    for i in range(lower,upper+1,max(1,math.ceil((upper-lower)/7))):
        x=xpos(10.**i)
        page.txt(x,1.52,f"{10.**i:g}",8.8,MUTE,False,"center")
        page.ax.plot([x,x],[1.72,1.72+h*len(data)],lw=.65,color=LINE,zorder=0)
    for i,(city,truth,opening,q,b,agree,n) in enumerate(data):
        y=1.72+i*h
        if i%2==0: page.rect(.22,y,WIDTH-.44,h,PALE)
        mid=y+h/2
        page.txt(.32,mid,_name(city),9,INK,True)
        page.txt(1.55,mid,_name(truth),8.5,MUTE)
        page.txt(2.77,mid,_name(opening),8.3,MUTE)
        page.ax.plot([xpos(q),xpos(b)],[mid,mid],lw=2,color="#b9cad3")
        page.ax.plot(xpos(q),mid,marker="s",mfc="white",mec=AM,ms=5.6,mew=1.4)
        page.ax.plot(xpos(b),mid,marker="o",color=IQ,ms=4.6)
        page.txt(10.72,mid,f"{q:.3g}",9,AM,True,"right")
        page.txt(12.17,mid,f"{b:.3g}",9,IQ,True,"right")
        page.txt(13.81,mid,f"{agree} / {n}",9,INK if agree==n else AM,True,"right")
    note="Both arms process volunteered preferences through Qwen." if (c.opening=="volunteered").any() else "Bypass skips Qwen for the neutral opening."
    if "epoch" in c and c.epoch.nunique()>1:
        note+=" Runs span multiple execution sessions. See C_runtime_pairs.csv for individual times."
    return page.save(dest,note)


def plot(report_dir:Path, a:pd.DataFrame, b:pd.DataFrame, c:pd.DataFrame):
    """Save publication PNGs. Return the names produced in this invocation."""
    root=Path(report_dir)
    root.mkdir(exist_ok=True,parents=True)
    names=[]
    if a is not None and not a.empty:
        aa=a.loc[(a.output=="point")&(a.ref_turns==15)&(a.ref=="AMPLe")&a.iq_turns.isin(TURNS)]
        for protocol in ("serial","nyc"):
            d=aa[aa.protocol==protocol]
            if d.empty: continue
            # A given summary can contain both an anchored and equal-turn
            # view at IQ 15. Select the anchored comparison across budgets.
            if "view" in d:
                choices=d.groupby("view").iq_turns.nunique()
                d=d[d["view"]==("vs15" if "vs15" in choices.index else choices.idxmax())]
            rows=sorted(_rows(d,["city","truth"],"iq_turns"),key=lambda row:_order(row[0]))
            label="SERIAL CATALOGS" if protocol=="serial" else "NYC SALES"
            suffix="_nyc" if protocol=="nyc" and "A_budget.png" in names else ""
            names.extend([_a_budget(root/f"A_budget{suffix}.png",rows,label),
                          _a_alpha(root/f"A_alpha{suffix}.png",rows,label)])
    if b is not None and not b.empty:
        bb=b[(b.output=="point")&(b.charged_turns==15)]
        for group in ("stress","serial","nyc"):
            d=bb[bb.protocol==group]
            if group=="stress" and not d.empty:
                subsets=[(d[d.city!="NYC"],"CURVATURE STUDY",""),
                         (d[d.city=="NYC"],"NYC CURVATURE STUDY","_stress_nyc")]
            else:
                subsets=[(d, "SERIAL CATALOGS" if group=="serial" else "NYC SALES", "_nyc" if group=="nyc" else "_serial")]
            for sub,label,suffix in subsets:
                if sub.empty: continue
                rows=sorted(_rows(sub,["city","regime"],"method"),key=lambda row:_order(row[0]))
                fname="B_models" + (suffix if "B_models.png" in names else "") + ".png"
                names.append(_b_models(root/fname,rows,label))
    if c is not None and not c.empty:
        for protocol,d in c.groupby("protocol",sort=False):
            suffix="" if "C_runtime.png" not in names else "_"+"".join(ch for ch in str(protocol) if ch.isalnum())
            name=_runtime(root/f"C_runtime{suffix}.png",d,str(protocol).upper()+" SESSIONS")
            if name: names.append(name)
    return names
