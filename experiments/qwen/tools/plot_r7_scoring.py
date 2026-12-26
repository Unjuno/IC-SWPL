"""Render the R7 development diagnostic directly from the two checked score reports."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1] / "results/qwen3-4b-r7-minimum-local-eval-2026-12-12"
ARMS = {"frozen": "Frozen Qwen", "swpl_corr": "IC-SWPL, correlated",
        "swpl_corr_ind_eval": "Decorrelation", "swpl_corr_mean_eval": "Expected weights"}
COLUMNS = [("protocol", "Protocol", "#14615c"), ("recorded", "Historical", "#506785"),
           ("markdown_sensitivity", "Post hoc", "#a34b19")]


def figure(scores, paired):
    records = {r["arm"]: r for r in scores["records"]}
    if (scores["scope"] != "development_only" or paired["scope"] != "development_only"
            or len(scores["records"]) != 4 or set(records) != set(ARMS)
            or paired["seeds"] != [101]
            or any(r["seed"] != 101 or r["log_sha256"] != paired["input_log_sha256"][a+"_101"]
                   for a,r in records.items())):
        raise ValueError("expected matched R7 dev records")
    draws = sum(t["draws"] for v in records.values() for t in v["tasks"].values())
    if draws != 384:
        raise ValueError("incomplete R7 measurements")
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 744",
                     width="1120", height="744", role="img", **{"aria-labelledby":"title desc"})
    ET.SubElement(svg, "title", id="title").text = "Qwen3-4B development results under three scoring rules"
    ET.SubElement(svg, "desc", id="desc").text = (
        "All four arms scored zero for strict accuracy and 35.94 percent for historical accuracy. "
        "Only the exploratory rule separates the arms. Each exploratory interval includes zero.")
    def rect(x,y,w,h,fill):
        ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=fill)
    def text(x,y,s,size=16,weight=400,color="#1e3142",anchor="start"):
        ET.SubElement(svg,"text",x=str(x),y=str(y),fill=color,**{"font-size":str(size),
            "font-weight":str(weight),"text-anchor":anchor,
            "font-family":"Arial, Helvetica, sans-serif"}).text=s
    rect(0,0,1120,744,"#ffffff")
    text(38,39,"IC-SWPL    /    QWEN3-4B    /    R7 DEVELOPMENT",15,700,"#14615c")
    text(38,83,"How the scoring rule changes measured accuracy",31,700)
    text(38,115,f"10 updates   •   Training seed 101   •   32 ARC and 32 GSM8K items   •   {draws} individually scored requests",17)
    rect(38,138,1044,1,"#bdcbd6")
    text(38,170,"Macro accuracy",19,700)
    for col,(key,label,color) in enumerate(COLUMNS):
        x=284+269*col
        text(x,170,label,19,700,color)
        text(x+221,170,"0–100%",13,400,"#506785","end")
        for i,arm in enumerate(ARMS):
            y=203+i*46
            a=records[arm]["macro_accuracy"][key]
            if not 0<=a<=1:
                raise ValueError("score outside unit interval")
            if col==0:
                text(38,y+5,ARMS[arm],17,700 if arm=="swpl_corr" else 400)
            rect(x,y-6,145,12,"#e9eef2")
            rect(x,y-6,145*a,12,color)
            text(x+222,y+5,f"{100*a:.2f}%",16,700,color,"end")
    text(38,386,"Protocol requires a bare label or number. Historical scores allow some explanations. Post hoc scores also accept bold final answers.",15)
    rect(38,411,1044,1,"#bdcbd6")
    text(38,449,"Post hoc sensitivity only",23,700,"#934617")
    text(38,479,"Paired differences in percentage points, correlated IC-SWPL minus each control",17)
    center=565
    for value in (-6,-3,0,3,6):
        x=center+value*34
        rect(x,510,2 if value==0 else 1,140,"#516575" if value==0 else "#d3dde4")
        text(x,503,str(value),14,400,"#506785","middle")
    for i,h in enumerate(("H-F1","H-F2","H-F3")):
        contrast=paired["comparisons"][h]
        arm=contrast["control"]
        d=contrast["rules"]["markdown_sensitivity"]
        effect=100*d["effect"]
        lo,hi=[v*100 for v in d["ci"]]
        if not -7.5 <= lo <= effect <= hi <= 7.5:
            raise ValueError("interval outside plot range")
        y=534+i*47
        text(38,y+5,h+"   "+ARMS[arm],16,600)
        rect(center+lo*34,y-1.5,(hi-lo)*34,3,"#a34b19")
        for edge in (lo,hi):
            rect(center+edge*34-1,y-7,2,14,"#a34b19")
        ET.SubElement(svg,"circle",cx=str(center+effect*34),cy=str(y),r="7",fill="#a34b19")
        text(1080,y+5,f"{effect:+.2f}   [{lo:.2f}, {hi:.2f}]   {d['confidence']*100:g}% CI",16,600,anchor="end")
    rect(38,671,1044,1,"#bdcbd6")
    text(38,701,"All three intervals include zero. A single trained controller cannot measure variation across training seeds.",16,700)
    text(38,726,"Intervals resample examples within task. Strict and historical effects had zero bootstrap spread, which cannot establish equivalence.",15)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")+"\n"


if __name__=="__main__":
    def load(stem):
        return json.loads((ROOT/(stem+".json")).read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    chart = figure(load("scoring_diagnostic"),load("paired_scoring"))
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(chart)
