"""Model diagram and workflow drawn as draw.io (diagrams.net) XML, editable in draw.io:
    results/diagrams/fig00_model_diagram.drawio   (compartments, flows, controls)
    results/diagrams/fig11_workflow.drawio        (architecture of the comparison)
Export to vector PDF with the draw.io desktop command line, then PNG from the PDF:
    xvfb-run -a drawio --no-sandbox -x -f pdf --crop -o X.pdf X.drawio
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape
HERE = Path(__file__).resolve().parent; PROJ = HERE.parent
SCH = PROJ / "results" / "diagrams"; FIGA = PROJ / "figures"
SCH.mkdir(parents=True, exist_ok=True)
FONT = "fontFamily=Helvetica;"


class Diagram:
    def __init__(s): s.c, s.n = [], 2
    def _id(s): s.n += 1; return f"c{s.n}"
    def box(s, x, y, w, h, txt, style):
        i = s._id(); s.c.append(f'<mxCell id="{i}" value="{escape(txt, {chr(34): "&quot;"})}" style="{style}" vertex="1" parent="1">'
                                 f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'); return i
    def edge(s, a, b, style, txt="", pts=(), lab=None):
        i = s._id(); geo = '<mxGeometry relative="1" as="geometry">'
        if pts: geo += "<Array as=\"points\">" + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts) + "</Array>"
        geo += "</mxGeometry>"
        s.c.append(f'<mxCell id="{i}" value="{escape(txt, {chr(34): "&quot;"})}" style="{style}" edge="1" parent="1" source="{a}" target="{b}">{geo}</mxCell>')
        return i
    def write_out(s, item_name):
        xml = ('<mxfile host="drawio"><diagram name="' + item_name + '"><mxGraphModel dx="1200" dy="800" grid="0" page="0" math="0" '
               'shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(s.c) + "</root></mxGraphModel></diagram></mxfile>")
        f = SCH / f"{item_name}.drawio"; f.write_text(xml, encoding="utf-8"); return f


def export(f, item_name):
    """Vector PDF exported by draw.io, then PNG rendered from the PDF (pdftoppm)."""
    pdf = FIGA / f"{item_name}.pdf"
    subprocess.run(["xvfb-run", "-a", "drawio", "--no-sandbox", "-x", "-f", "pdf", "--crop", "-o", str(pdf), str(f)],
                   check=True, capture_output=True)
    subprocess.run(["pdftoppm", "-r", "1200", "-png", "-singlefile", str(pdf), str(FIGA / item_name)], check=True)
    print("  ", item_name)


# ----------------------------- model diagram -----------------------------
D = Diagram()
def comp(x, y, sym, item_name, fill, grad, line_style):
    return D.box(x, y, 150, 72, f"<b><font style=\"font-size:20px\">{sym}</font></b><br><font style=\"font-size:13px\">{item_name}</font>",
                   f"rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor={fill};gradientColor={grad};strokeColor={line_style};"
                   f"strokeWidth=2;fontColor=#ffffff;shadow=1;{FONT}")
S = comp(40, 70, "S", "susceptible", "#5aa5ff", "#1f5fd0", "#174a9e")
SD = comp(40, 300, "S<sup>D</sup>", "drug users", "#b98af5", "#6a30c2", "#52249a")
I = comp(330, 185, "I", "offenders", "#ff9468", "#df4527", "#b5341b")
P = comp(620, 70, "P", "prisoners", "#8a9bb3", "#3a4962", "#2c374b")
R = comp(620, 300, "R", "rehabilitated", "#58d895", "#149552", "#0f7540")
GREEN, RED, GREY = "#0e9f8e", "#d62839", "#3d4a5c"
def fl(a, b, col, ext, ent, pts=(), dash=False):
    st = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=blockThin;endFill=1;endSize=7;strokeWidth=2.2;strokeColor={col};"
          f"exitX={ext[0]};exitY={ext[1]};exitDx=0;exitDy=0;entryX={ent[0]};entryY={ent[1]};entryDx=0;entryDy=0;" + ("dashed=1;dashPattern=6 4;" if dash else ""))
    return D.edge(a, b, st, pts=pts)
def lab(x, y, txt, col, w=118):
    D.box(x, y, w, 26, txt, f"rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={col};fontColor={col};fontSize=13;"
                              f"fontStyle=2;{FONT}")
def ctrl(x, y, t):
    D.box(x, y, 26, 26, f"<b>{t}</b>", f"ellipse;whiteSpace=wrap;html=1;fillColor=#f4a300;strokeColor=#ffffff;strokeWidth=2;"
                                         f"fontColor=#ffffff;fontSize=13;shadow=1;{FONT}")
fl(S, SD, GREY, (0.3, 1), (0.3, 0)); lab(-40, 200, "θ S S<sup>D</sup>", GREY, 90)
fl(SD, S, GREEN, (0.7, 0), (0.7, 1)); lab(160, 200, "u S<sup>D</sup>", GREEN, 70); ctrl(132, 230, "u")
fl(S, I, GREEN, (1, 0.5), (0, 0.3), pts=[(260, 106), (260, 207)]); lab(196, 72, "(1−w) α<sub>1</sub> S I", GREEN, 128); ctrl(247, 140, "w")
fl(SD, I, GREEN, (1, 0.5), (0, 0.7), pts=[(260, 336), (260, 235)]); lab(196, 350, "(1−w) α<sub>2</sub> S<sup>D</sup> I", GREEN, 136); ctrl(247, 268, "w")
fl(I, P, GREY, (1, 0.3), (0, 0.5), pts=[(560, 207), (560, 106)]); lab(510, 125, "β I", GREY, 50)
fl(P, R, GREY, (0.5, 1), (0.5, 0)); lab(705, 200, "γ P", GREY, 50)
fl(I, R, GREY, (1, 0.7), (0, 0.3), pts=[(530, 235), (530, 322)]); lab(470, 262, "λ I", GREY, 50)
fl(R, I, RED, (0, 0.75), (0.5, 1), pts=[(405, 354)], dash=True); lab(435, 365, "(1−v) ρ R", RED, 100); ctrl(560, 341, "v")
fl(R, S, GREY, (1, 0.5), (0.5, 0), pts=[(810, 336), (810, 20), (115, 20)]); lab(400, 7, "δ<sub>1</sub> R", GREY, 60)
fl(R, SD, GREEN, (0.5, 1), (0.5, 1), pts=[(695, 430), (115, 430)]); lab(360, 417, "(1−v) δ<sub>2</sub> R", GREEN, 118); ctrl(500, 417, "v")
leg = ("<span style=\"color:#0e9f8e\">━━</span> controlled flow &nbsp;&nbsp; <span style=\"color:#d62839\">╍╍</span> reoffending flow (added) "
       "&nbsp;&nbsp; <span style=\"color:#3d4a5c\">━━</span> uncontrolled flow &nbsp;&nbsp; <span style=\"color:#f4a300\">●</span> "
       "control: <i>u</i> treatment, <i>v</i> reintegration, <i>w</i> prevention")
D.box(-80, 470, 900, 26, leg, f"text;html=1;align=center;verticalAlign=middle;fontSize=12;fontColor=#333333;{FONT}")
export(D.write_out("fig00_model_diagram"), "fig00_model_diagram")

# ----------------------------- workflow -----------------------------
D = Diagram()
COLORS = {"data": ("#e8f1fb", "#1f5fd0"), "calib": ("#f1eafc", "#6a30c2"), "pmp": ("#fdecea", "#c0392b"),
        "appr": ("#e6f7f0", "#149552"), "eval": ("#fff4e0", "#d68400"), "out": ("#eef0f3", "#3a4962")}
def lane(y, h, title, k):
    f, t = COLORS[k]
    i = D.box(0, y, 960, h, "", f"rounded=1;arcSize=4;html=1;fillColor={f};strokeColor={t};strokeWidth=1.2;{FONT}")
    D.box(10, y + 6, 150, h - 12, f"<b>{title}</b>", f"text;html=1;whiteSpace=wrap;align=left;verticalAlign=middle;fontSize=14;fontColor={t};{FONT}")
    return i
def block(x, y, w, h, title, detail, k):
    f, t = COLORS[k]
    return D.box(x, y, w, h, f"<b>{title}</b>", f"rounded=1;arcSize=14;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={t};strokeWidth=1.6;"
                                    f"fontSize=13;fontColor=#1d2733;shadow=1;spacing=4;{FONT}")
FL = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=blockThin;endFill=1;strokeWidth=1.6;strokeColor=#4a5568;"
SPINE = "html=1;endArrow=blockThin;endFill=1;endSize=8;strokeWidth=3;strokeColor=#4a5568;exitX=0.09;exitY=1;entryX=0.09;entryY=0;exitDx=0;exitDy=0;entryDx=0;entryDy=0;"
# vertical stretch so that the figure fills a page (centres x 1.45, boxes x 1.25)
KY = 1.45
_box0 = D.box
def _box_stretched(x, y, w, h, txt, style):
    h2 = h * (KY if h >= 85 else 1.25)
    return _box0(x, round((y + h / 2) * KY - h2 / 2), w, round(h2), txt, style.replace("fontSize=13;", "fontSize=15;").replace("fontSize=14;", "fontSize=16;"))
D.box = _box_stretched
_edge0 = D.edge
D.edge = lambda a, b, style, txt="", pts=(), lab=None: _edge0(a, b, style, txt, [(x, round(y * KY)) for x, y in pts], lab)
H = 50
L1 = lane(0, 100, "1. Data", "data")
src = block(175, 25, 360, H, "International crime and drug statistics", "", "data")
pan = block(580, 25, 360, H, "Country-year panel", "", "data")
D.edge(src, pan, FL)
L2 = lane(130, 100, "2. Calibration", "calib")
mapc = block(175, 155, 230, H, "Maximum a posteriori", "", "calib")
mcmc = block(442, 155, 230, H, "Bayesian posterior", "", "calib")
prop = block(710, 155, 230, H, "Model properties", "", "calib")
D.edge(mapc, mcmc, FL); D.edge(mcmc, prop, FL)

# --- 3. two trees: Pontryagin family and learning family ---
COLORS["meth"] = ("#f6f7f9", "#3a4962")
L3 = lane(260, 330, "3. Control methods", "meth")
D.box(166, 272, 386, 306, "", "rounded=1;arcSize=5;html=1;fillColor=#fdecea;strokeColor=#e3a29b;strokeWidth=1;")
D.box(570, 272, 372, 306, "", "rounded=1;arcSize=5;html=1;fillColor=#e6f7f0;strokeColor=#8fd1b0;strokeWidth=1;")
def root(x, y, w, h, txt, k):
    f, t = COLORS[k]
    return D.box(x, y, w, h, f"<b>{txt}</b>", f"rounded=1;arcSize=18;whiteSpace=wrap;html=1;fillColor={t};strokeColor={t};"
                   f"fontColor=#ffffff;fontSize=14;shadow=1;{FONT}")
TREE = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=blockThin;endFill=1;strokeWidth=1.6;"
       "exitX=0.5;exitY=1;entryX=0.5;entryY=0;exitDx=0;exitDy=0;entryDx=0;entryDy=0;")
# light panels behind the two trees
rp = root(235, 285, 250, 52, "Pontryagin maximum principle", "pmp")
pmp = block(175, 420, 115, 60, "Open-loop PMP", "", "pmp")
mpc = block(302, 420, 115, 60, "PMP-MPC", "", "pmp")
rob = block(430, 420, 115, 60, "Robust open loop", "", "pmp")
for b_ in (pmp, mpc, rob): D.edge(rp, b_, TREE + "strokeColor=#c0392b;")
ra = root(630, 285, 250, 52, "Learning methods", "appr")
dl = block(590, 420, 150, 60, "Differentiable policy", "", "appr")
ppo = block(775, 420, 150, 60, "Model-free RL", "", "appr")
law = block(590, 515, 150, 52, "Explicit law", "", "appr")
for b_ in (dl, ppo): D.edge(ra, b_, TREE + "strokeColor=#149552;")
D.edge(dl, law, TREE + "strokeColor=#149552;")
# bridge: the Pontryagin adjoint is the training gradient
D.edge(rp, dl, "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;dashed=1;endArrow=blockThin;endFill=1;strokeWidth=1.8;"
       "strokeColor=#7a3e9d;fontColor=#7a3e9d;fontSize=12;fontStyle=2;labelBackgroundColor=#f6f7f9;"
       "exitX=1;exitY=0.5;entryX=0.2;entryY=0;exitDx=0;exitDy=0;entryDx=0;entryDy=0;",
       txt="adjoint gradient", pts=[(560, 311), (560, 398), (620, 398)])

L4 = lane(620, 100, "4. Evaluation", "eval")
sc = block(175, 645, 230, H, "Realistic scenarios", "", "eval")
orc = block(442, 645, 230, H, "Pontryagin oracle", "", "eval")
met = block(710, 645, 230, H, "Criteria", "", "eval")
D.edge(sc, orc, FL); D.edge(orc, met, FL)
L5 = lane(750, 100, "5. Synthesis", "out")
fig = block(175, 775, 230, H, "Paired comparison", "", "out")
tab = block(442, 775, 230, H, "Case studies", "", "out")
manual_map = block(710, 775, 230, H, "Role of Pontryagin's principle", "", "out")
D.edge(fig, tab, FL); D.edge(tab, manual_map, FL)
for a_, b_ in [(L1, L2), (L2, L3), (L3, L4), (L4, L5)]: D.edge(a_, b_, SPINE)
export(D.write_out("fig11_workflow"), "fig11_workflow")
