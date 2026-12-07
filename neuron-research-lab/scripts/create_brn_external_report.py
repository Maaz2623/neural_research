"""Build the presentation-ready BRN v0.11 research report from preserved runs."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp" / "report_build"
TMP.mkdir(parents=True, exist_ok=True)
FINAL_DOCX = ROOT / "docs" / "BRN_v0_11_external_research_report.docx"
BASE_DOCX = TMP / "BRN_v0_11_external_research_report_base.docx"
FIGS = TMP

FILES = {
    "v20": ROOT / "results/raw/M03-BRN-SPARSE-ADAPTIVE-V20_20261203_115056.json",
    "v21": ROOT / "results/raw/M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21_20261203_115533.json",
    "v22": ROOT / "results/raw/M03-BRN-NOISY-KEY-STRESS-V22_20261203_121301.json",
    "v23": ROOT / "results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V23_20261203_122207.json",
    "v24": ROOT / "results/raw/M03-NOISY-KEY-NEURAL-BASELINES-V24_20261203_123005.json",
}
DATA = {k: json.loads(v.read_text(encoding="utf-8")) for k, v in FILES.items()}


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    tc_pr.append(shade)


def set_cell_margins(cell, top=80, start=90, bottom=80, end=90) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for edge, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def keep_with_next(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    el = OxmlElement("w:keepNext")
    p_pr.append(el)


def add_field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = instruction
    separate = OxmlElement("w:fldChar"); separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t"); text.text = "1"
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(text)


def add_picture(doc: Document, path: Path, width: float, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_together = True
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def add_table(doc: Document, headers, rows, widths=None, font_size=8.5, numeric_cols=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False
    header = table.rows[0]
    repeat_table_header(header)
    numeric_cols = set(numeric_cols or [])
    for i, label in enumerate(headers):
        cell = header.cells[i]
        cell.text = str(label)
        set_cell_shading(cell, "DCE6F1")
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
            for run in p.runs:
                run.bold = True; run.font.name = "Times New Roman"; run.font.size = Pt(font_size)
    for row_data in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row_data):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cells[i])
            if len(table.rows) % 2 == 1:
                set_cell_shading(cells[i], "F5F7FA")
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if i in numeric_cols else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.name = "Times New Roman"; run.font.size = Pt(font_size)
        if widths:
            for i, width in enumerate(widths):
                cells[i].width = Inches(width)
    if widths:
        for i, width in enumerate(widths):
            table.columns[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def heading(doc, text, level=1):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    keep_with_next(p)
    return p


def para(doc, text="", style=None):
    p = doc.add_paragraph(style=style)
    p.add_run(text)
    return p


def bullet(doc, label, text):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(label); r.bold = True
    p.add_run(text)
    return p


def pct(stat):
    return f"{stat['mean']*100:.2f}% +/- {stat['std']*100:.2f}%"


def memory_summary_rows(data, names):
    rows=[]
    for key, label in names:
        x=data["summary"][key]
        rows.append([label, pct(x["accuracy"]), f"{x['state_bytes']['mean']:,.0f} B", f"{x['processing_seconds_per_episode']['mean']:.6f}"])
    return rows


def exact_seed_mean(data, family, name):
    runs=data[family][name]
    return {r["seed"]:r["accuracy"]["mean"] if "mean" in r["accuracy"] else r["accuracy"] for r in runs}


def setup_document() -> Document:
    doc=Document()
    section=doc.sections[0]
    section.page_width=Inches(8.5); section.page_height=Inches(11)
    section.top_margin=Inches(.78); section.bottom_margin=Inches(.78)
    section.left_margin=Inches(.85); section.right_margin=Inches(.85)
    styles=doc.styles
    normal=styles["Normal"]; normal.font.name="Times New Roman"; normal.font.size=Pt(10.5)
    normal.paragraph_format.line_spacing=1.08; normal.paragraph_format.space_after=Pt(5)
    for style_name, size in (("Title",19),("Subtitle",12),("Heading 1",15),("Heading 2",12),("Heading 3",11)):
        s=styles[style_name];s.font.name="Times New Roman";s.font.size=Pt(size);s.font.color.rgb=RGBColor(0,0,0)
        if style_name.startswith("Heading"):s.font.bold=True;s.paragraph_format.space_before=Pt(11);s.paragraph_format.space_after=Pt(5)
    title_style=styles["Title"]
    for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"),"nil")
    styles["Caption"].font.name="Times New Roman";styles["Caption"].font.size=Pt(9);styles["Caption"].font.italic=True
    # Header and page-number footer.
    h=section.header.paragraphs[0];h.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    rr=h.add_run("NEURAL REPRESENTATION RESEARCH LAB  |  TECHNICAL REPORT");rr.font.name="Times New Roman";rr.font.size=Pt(8);rr.font.color.rgb=RGBColor(90,100,110)
    f=section.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.LEFT
    f.add_run("BRN v0.11 research report")
    f.paragraph_format.tab_stops.add_tab_stop(Inches(6.75), WD_TAB_ALIGNMENT.RIGHT)
    f.add_run("\tPage ");add_field(f,"PAGE")
    for r in f.runs:r.font.name="Times New Roman";r.font.size=Pt(8);r.font.color.rgb=RGBColor(90,100,110)
    return doc


def build():
    v20,v21,v22,v23,v24=(DATA[x] for x in ("v20","v21","v22","v23","v24"))
    doc=setup_document()

    # Cover and decision summary.
    p=doc.add_paragraph(style="Title");p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Sparse Bayesian Relational Neuron v0.11")
    p=doc.add_paragraph(style="Subtitle");p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Experimental findings, benchmark evidence, and the path toward language-model integration")
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run("Research report for technical review\n3 December 2026\nNeural Representation Research Lab")
    r.font.name="Times New Roman";r.font.size=Pt(10)
    heading(doc,"Executive summary",1)
    para(doc,"BRN v0.11 is a compact, online relational-memory prototype. For each known relation key, it stores probabilities for the two leading candidate values and compresses all other possibilities into a shared residual bucket. A score-gradient update estimates one stream-level observation-noise rate. This report presents the measured results on synthetic memory tasks and defines the limits of what those results support.")
    para(doc,"On the five-seed V22 benchmark with 64 values, 144 fixed relation keys, 720 updates, shifting observation noise, and corrupted update keys, sparse BRN reached 58.42% +/- 0.19% exact-value accuracy. Full score-gradient BRN reached 59.13% +/- 0.26%, a six-rate ensemble reached 59.41% +/- 0.31%, and last-write memory reached 51.37% +/- 0.53%. Sparse BRN used 2,370 bytes of estimated packed state versus 37,217 bytes for full score-gradient BRN. It was more accurate than last-write and smaller than both, but slower than last-write and slightly less accurate than the larger Bayesian alternatives.")
    bullet(doc,"Supported finding. ","Top-two plus residual compression preserves useful performance on the tested synthetic relational-memory task and has a reproducible accuracy/state tradeoff.")
    bullet(doc,"Important boundary. ","The method has not been connected to raw text or a Transformer. It has no language-model results, and the current keys are provided as discrete IDs.")
    bullet(doc,"Baseline result. ","RNN, GRU, and LSTM training stayed near 1/64 chance on V24. The models did not learn this setup; this is not a general result about recurrent architectures.")
    doc.add_page_break()

    # 1. Scope and name.
    heading(doc,"1. Research question and scope",1)
    para(doc,"The research question is whether an explicit relation-keyed state can retain useful associations under revisions and noisy observations with less memory and computation than a full categorical Bayesian belief table. The candidate was not selected because it is biologically plausible. It was retained because it produced a measurable tradeoff in controlled synthetic experiments.")
    para(doc,"The project previously explored DSN (Dual-State Neuron), STN (State-Transition Neuron), LTN (Learned Transition Neuron), RSN (Relational State Neuron), and EDRN (Event-Driven Relational Neuron). Those names describe hypotheses and early prototypes; their historical results are not treated here as independently established. The active candidate developed from Bayesian relational memory and a sparse posterior representation.")
    heading(doc,"How the candidate evolved",2)
    add_table(doc,["Version / branch","Representation change","Outcome relevant to v0.11"],[
        ["BRN v0.6","Dense categorical probability vector per key.","Reference Bayesian relational memory; state grows with the number of values."],
        ["BRN v0.7 / v0.8","Online noise adaptation by model averaging, then a shared score-gradient estimate.","Adaptation handles a shifting noise rate; v0.8 is the full score-gradient comparator."],
        ["AEM v0.9","Stable/candidate event memory with compact provisional state.","V17 did not beat last-write in accuracy; retained as a negative-result baseline."],
        ["BRN v0.10","Top-two values plus a uniform residual bucket; fixed noise rate.","Compressed state, but adapting the noise rate was needed for the shifted-noise advantage."],
        ["BRN v0.11","Top-two sparse belief plus one shared online score-gradient noise estimate.","Current candidate; V20-V24 provide the principal evidence in this report."],
    ],[1.1,2.65,2.75],8.2)
    para(doc,"V17 AEM v0.9 reached 50.31% +/- 0.86% versus 50.42% +/- 0.82% for last-write on its reported stream, with lower estimated state but slower processing. V18 BRN v0.10 reached 50.42% +/- 0.82%, matching last-write on that initial sparse-compression setting while reducing estimated state against dense BRN. The records are preserved in the project results; the later V20-V22 settings are summarized below.")

    # 2. Cell representation.
    heading(doc,"2. What one logical cell stores",1)
    para(doc,"One logical BRN cell corresponds to one known key, such as (context, subject, relation). When it observes a value, it revises a probability belief for that key. On query, it returns the most likely value. It does not compute a weighted sum followed by an activation. In the Python implementation, many logical cells are packed into arrays; the class is not instantiated once per relation key. A single noise-rate estimate is shared across the bank.")
    add_picture(doc,FIGS/"individual_brn_cell.png",6.45,"Figure 1. One logical BRN cell beside a standard feedforward neuron in a Transformer MLP. BRN cells return categorical value predictions; conventional MLP neurons emit numeric activations.")
    add_picture(doc,FIGS/"brn_vs_transformer.png",6.45,"Figure 2. BRN's explicit relation-keyed belief state compared with a typical Transformer's distributed token-processing path. The lower integration flow is proposed and untested.")
    heading(doc,"State definition",2)
    add_table(doc,["State","Meaning"],[
        ["top1 ID, p1","Most probable tracked value ID and its probability."],
        ["top2 ID, p2","Second tracked value ID and its probability."],
        ["Residual R","Total probability assigned to all values not explicitly tracked."],
        ["Shared n","Estimated transient observation-noise rate used by all keys."],
        ["Supplied r","True-revision probability. It is a configuration input, not inferred by v0.11."],
    ],[1.35,5.15],8.8)
    para(doc,"For V possible values and tracked IDs T, the per-value belief is q(v|s)=p1 when v=top1, p2 when v=top2, and R/(V-|T|) otherwise. Therefore the approximation assumes all untracked values are equally likely. Distinct histories of untracked values are lost unless a value later becomes one of the two explicit candidates.")

    # 3. Equations and algorithm.
    heading(doc,"3. Update rule",1)
    para(doc,"The synthetic generator treats redundant observations, true revisions, and transient noise as three event types. A true revision or a noisy corruption selects uniformly among the V-1 values other than the current true value. For an observation y with current approximate probability q_y, the event likelihood is:")
    para(doc,"L = q_y (1 - r - n) + (1 - q_y)(r + n)/(V - 1)","Quote")
    para(doc,"The derivative of log likelihood with respect to n is the score:")
    para(doc,"g = [-q_y + (1 - q_y)/(V - 1)] / L", "Quote")
    para(doc,"With step size eta, v0.11 clips both the score and the valid rate range:")
    para(doc,"n_next = clip(n + eta * clip(g, -3, 3), 0.001, 1 - r - 0.001)","Quote")
    para(doc,"The belief update uses the old n. Before normalization, the observed value receives w_y = q_y(1-r-n) + (1-q_y)r/(V-1). Each other value receives w_v = q(v|s)n/(V-1). The implementation calculates weights for no more than the two retained values and the new observation, keeps the two largest candidates, puts remaining mass into R, normalizes, then saves n_next.")
    heading(doc,"Per-event recipe",2)
    for text in [
        "Map the discrete key (context, subject, relation) to its preallocated slot.",
        "For a first observation, initialize that key to a one-hot belief for the observed value.",
        "For later observations, recover q_y from a tracked value or the uniform residual bucket.",
        "Compute L and g; revise the shared noise estimate with the bounded score step.",
        "Using the old rate, update the observed candidate and the at-most-two retained alternatives.",
        "Keep the two largest candidate weights; aggregate all others into the residual and normalize.",
        "For a query, return the value with highest per-value belief.",
    ]:
        doc.add_paragraph(text,style="List Number")
    para(doc,"The intended update and query work examine at most K+1 candidates, with K=2. Per-key storage is O(K), and total packed storage is O(KS) for S preallocated keys, compared with O(VS) for a dense posterior. These are representation-level counts; the Python wall-clock measurements include interpreter and array-access overhead. The method is still much slower than direct last-write memory in the current implementation.")

    # 4. Evaluation setup.
    heading(doc,"4. Experimental design",1)
    para(doc,"All results are synthetic exact-value recall. Each episode initializes a fixed table of random associations, sends observations that can be redundant, true revisions, or transient corruptions, and asks for the final values after the update stream. Memory methods start empty for each episode and learn online during the stream. Accuracy is the fraction of final relation values predicted exactly.")
    add_table(doc,["Protocol","V20","V21","V22 / V24 held-out"],[
        ["Relation keys","4 x 12 x 3 = 144","4 x 12 x 3 = 144","4 x 12 x 3 = 144"],
        ["Value alphabet","32","32","64"],
        ["Updates per episode","720","720","720"],
        ["Revision probability","0.35","0.25","0.25"],
        ["Noise schedule","0.05 to 0.50","0.20 to 0.45","0.15 to 0.40"],
        ["Corrupted key fields","None","None","Each update key field independently p=0.05"],
        ["Seeds / episodes per seed","5 / 64","5 / 64","5 / 64"],
        ["Initial keys and final queries","Clean","Clean","Clean"],
    ],[1.75,1.55,1.55,1.65],8.2)
    para(doc,"V22 and V24 use the same held-out episode seeds and key-corruption random streams. V22 applied key corruption only to update observations. Across 230,400 update events, 34,570 of 691,200 key fields were changed (5.001%); 32,894 updates (14.28%) had at least one corrupted field. Initial relation bindings and final query keys remained clean.")
    para(doc,"V20, V21, and V22 raw JSON records preserve configs, per-seed results, and model summaries, but do not include full environment metadata. V24 records the runtime in detail. The report does not impute that later runtime metadata to the earlier runs.")

    # 5. Main model comparisons.
    heading(doc,"5. Results",1)
    heading(doc,"V20 and V21: two changing-noise schedules",2)
    all_names=[("sparse_online","Sparse BRN v0.11"),("sparse_known","Sparse BRN, fixed rate"),("candidate_online","AEM v0.9"),("score_online","Full score-gradient BRN v0.8"),("ensemble_online","Six-rate ensemble BRN"),("known_mean","Dense BRN, fixed mean rate"),("packed_edrn","Packed EDRN v0.4"),("last_write","Last-write")]
    rows=[]
    for key,label in all_names:
        a=DATA["v20"]["summary"][key];b=DATA["v21"]["summary"][key]
        rows.append([label,pct(a["accuracy"]),f"{a['state_bytes']['mean']:,.0f}",f"{a['processing_seconds_per_episode']['mean']:.5f}",pct(b["accuracy"]),f"{b['state_bytes']['mean']:,.0f}",f"{b['processing_seconds_per_episode']['mean']:.5f}"])
    add_table(doc,["Method","V20 accuracy","V20 state B","V20 s/ep","V21 accuracy","V21 state B","V21 s/ep"],rows,[1.33,0.88,0.65,0.57,0.88,0.65,0.57],7.6,numeric_cols=[1,2,3,4,5,6])
    para(doc,"V20 sparse BRN reached 55.83% +/- 0.59%, nearly tying full score-gradient BRN at 55.85% +/- 0.60%, and exceeding last-write at 53.40% +/- 0.46%. The paired sparse-minus-full difference was -0.000195 +/- 0.001661 accuracy; sparse-minus-last-write was +0.024284 +/- 0.002747. Sparse state was 2,370 B versus 18,785 B full BRN and 17,936 B last-write. Processing was 0.004277 s/episode, compared with 0.015114 s full BRN and 0.000383 s last-write.")
    para(doc,"V21 changed both the revision and noise schedule and used five additional seeds. Sparse BRN reached 62.87% +/- 0.57%; full score-gradient BRN 63.37% +/- 0.56%; last-write 57.24% +/- 0.62%. Sparse-minus-full was -0.004948 +/- 0.001403; sparse-minus-last-write +0.056359 +/- 0.005200. Sparse BRN retained 2,370 B state and processed at 0.003707 s/episode; the full model used 18,785 B and 0.012975 s/episode. The accuracy gap to full BRN is small but consistently negative on these five seeds; parity does not hold across every schedule.")
    heading(doc,"V22: noisy update keys",2)
    v22names=[("sparse_online","Sparse BRN v0.11"),("score_online","Full score-gradient BRN v0.8"),("ensemble_online","Six-rate ensemble BRN"),("known_mean","Dense BRN, fixed mean rate"),("sparse_known","Sparse BRN, fixed rate"),("last_write","Last-write"),("candidate_online","AEM v0.9"),("packed_edrn","Packed EDRN v0.4")]
    add_table(doc,["Method","Accuracy, mean +/- SD","Estimated state","Seconds / episode"],memory_summary_rows(v22,v22names),[2.25,1.55,1.25,1.15],8.2,numeric_cols=[1,2,3])
    para(doc,"Sparse BRN gained 7.044 +/- 0.486 percentage points over last-write, while using 93.6% less estimated state than full score-gradient BRN. It remained 0.712 +/- 0.125 percentage points below that model and 0.996 +/- 0.317 points below the six-rate ensemble. The update-key result is limited to clean initialization and clean query keys.")
    heading(doc,"V24: recurrent baselines on the same held-out streams",2)
    add_picture(doc,FIGS/"v24_accuracy.png",5.8,"Figure 3. V24 exact-value accuracy across five paired seeds. The dashed line is 1/64 random-guess accuracy. Recurrent baselines received finite supervised training; memory rules updated online on the held-out streams.")
    neural=[]
    for name,label in [("rnn","Vanilla RNN, hidden 128"),("gru","GRU, hidden 96"),("lstm","LSTM, hidden 80")]:
        s=v24["summary"][name]
        neural.append([label,f"{s['accuracy']['mean']*100:.3f}% +/- {s['accuracy']['std']*100:.3f}%",f"{s['parameters']['mean']:,.0f}",f"{s['train_seconds']['mean']:.2f} +/- {s['train_seconds']['std']:.2f}",f"{s['inference_seconds']['mean']:.3f}",f"{s['final_epoch_train_loss']['mean']:.4f}"])
    add_table(doc,["Model","Accuracy","Parameters","Train s/seed","Infer s/seed","Final loss"],neural,[1.45,1.13,0.88,1.0,0.92,0.82],7.8,numeric_cols=[1,2,3,4,5])
    add_table(doc,["Online memory control","Accuracy, mean +/- SD","Estimated state","Seconds / episode"],memory_summary_rows(v24,[("sparse_online","Sparse BRN v0.11"),("score_online","Full score-gradient BRN v0.8"),("last_write","Last-write")]),[2.25,1.55,1.25,1.15],8.2,numeric_cols=[1,2,3])
    para(doc,"The recurrent models reached 1.495% to 1.606% accuracy, around 1/64 = 1.5625% chance. Final training loss remained close to log(64). Under this setup they did not learn delayed recall. Training used 128 independent episodes per seed, 12 epochs, batch size 16, AdamW at learning rate 0.003 and weight decay 0.01, with terminal query labels. This is a negative result for this training budget and supervision arrangement, not evidence that RNNs, GRUs, or LSTMs generally fail at relational recall.")
    para(doc,"V23 initially assigned the +500,000 seed offset to held-out evaluation, so its test episodes did not match V22. The V23 raw run is retained as an exploratory same-distribution result. V24 corrected the split and its sparse-BRN per-seed control exactly reproduces V22. No historical result was overwritten.")

    # 6. Interpretation and limitations.
    heading(doc,"6. What the experiments support",1)
    bullet(doc,"Memory compression. ","On the tested fixed-key task, top-two plus residual state is substantially smaller than a full categorical posterior.")
    bullet(doc,"Noise adaptation. ","Estimating a shared noise rate online gives sparse BRN an accuracy advantage over last-write under the tested shifting-noise schedules.")
    bullet(doc,"Tradeoff, not dominance. ","Sparse BRN is more accurate than last-write in V20-V22 but slower; it uses less estimated state and processes faster than full score-gradient BRN, while trailing it slightly in V21-V22 accuracy.")
    bullet(doc,"Reproduction. ","V24 recreated V22's five-seed accuracy values on the exact same held-out episodes and key-corruption draws.")
    heading(doc,"What remains unknown",2)
    for label,text in [
        ("Finite closed key set. ","The key space is predeclared and all key fields are discrete IDs. The method does not discover entities, relations, or new keys."),
        ("Uniform residual. ","The residual bucket erases identity-specific evidence for all untracked values."),
        ("Known revision rate. ","The model learns the observation-noise rate but is given the revision probability."),
        ("Incomplete noise stress. ","V22 corrupts update keys only; it does not corrupt initial facts or query keys."),
        ("Resource accounting. ","Packed state sizes are estimates, not process RSS or deployment memory. Python runtime overhead is excluded. Sparse BRN is much slower than last-write."),
        ("Neural comparison. ","RNN/GRU/LSTM did not learn in V24; training compute and learning regime were not matched against online memory rules."),
        ("No language evidence. ","No raw text, language model, Transformer baseline, perplexity, tokens per second, GPU scaling, or real-document task has been tested."),
        ("Prior art. ","Memory-augmented language models and test-time memory are established directions. BRN's novelty is not established."),
    ]: bullet(doc,label,text)
    heading(doc,"7. Relationship to contemporary LLMs",1)
    para(doc,"A standard Transformer LLM processes tokens through learned embeddings, self-attention, feedforward layers, and a next-token output head. Its learned weights encode general patterns; its prompt and KV cache provide working context during generation. BRN instead stores an explicit probability belief tied to each supplied relation key and changes that memory online. A BRN slot therefore resembles a structured associative memory cell more than a Transformer MLP neuron.")
    rp=doc.add_paragraph()
    rp.add_run("A future system could ask a Transformer to extract a candidate fact from text, let BRN store or retrieve the structured fact, and return the retrieved value to the Transformer for answer generation. This integration is only a proposal. It would need to beat the same Transformer without BRN on answer quality, speed, memory, and update cost. Memory-augmented sequence models and test-time memorization have prior literature, including ")
    rp.add_run("Memorizing Transformers");rp.add_run("[[FN1]]")
    rp.add_run(", ");rp.add_run("Titans: Learning to Memorize at Test Time");rp.add_run("[[FN2]]")
    rp.add_run(", and ");rp.add_run("ATLAS: Learning to Optimally Memorize the Context at Test Time");rp.add_run("[[FN3]]")
    rp.add_run(".")
    heading(doc,"8. Reproduction and software record",1)
    para(doc,"The experiments were run CPU-only. V24 raw metadata records Windows 11, Python 3.13.4, PyTorch 2.15.0+cpu, NumPy 2.3.0, and four Torch threads on an Intel CPU. The machine inventory reports an Intel Core i7-8665U, four physical cores, eight logical processors, and approximately 15.8 GiB RAM; no accessible CUDA GPU was present. The V20-V22 result records lack full software/hardware metadata, which is a reproducibility gap.")
    para(doc,"From the neuron-research-lab project directory, the following commands rerun the principal comparisons. Each run writes new timestamped results; it does not overwrite prior results:")
    commands=[
        r".\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_sparse_adaptive_v20.json",
        r".\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_sparse_shift_generalization_v21.json",
        r".\.venv\Scripts\python.exe scripts\run_score_rate_confirm.py --config experiment_configs\m03_noisy_keys_v22.json",
        r".\.venv\Scripts\python.exe scripts\run_noisy_key_neural_baselines_v24.py --config experiment_configs\m03_noisy_keys_neural_v24.json",
    ]
    for command in commands:
        p=doc.add_paragraph();p.paragraph_format.left_indent=Inches(.2);p.paragraph_format.space_after=Pt(3)
        r=p.add_run(command);r.font.name="Consolas";r.font.size=Pt(8.5)
    heading(doc,"9. Next research steps",1)
    for text in [
        "Build a controlled text bridge that converts synthetic relational facts and questions into natural-language utterances with held-out wording variants.",
        "Train a text-to-relation interface without oracle relation IDs at evaluation time; track extraction errors separately from memory retrieval errors.",
        "Compare a small Transformer answering from its context against the same Transformer paired with BRN on identical generated episodes and held-out questions.",
        "Measure exact answer accuracy, extraction accuracy, parameter count, memory bytes, training time, inference latency, and memory-update latency.",
        "If the integration helps on controlled synthetic text, broaden phrasing, contradictions, noisy facts, and multiple documents before testing a real corpus.",
    ]: doc.add_paragraph(text,style="List Number")
    para(doc,"The immediate success criterion is not to replace a Transformer. It is to test whether this compact online memory can provide useful, measurable gains when a Transformer has to retain and retrieve changing facts.")

    # Appendices: full per-seed top-model values for independent review.
    doc.add_page_break()
    heading(doc,"Appendix A. Per-seed accuracy",1)
    para(doc,"Each entry is the mean exact-value accuracy across 64 held-out episodes for that seed. Percentages are rounded to three decimal places; full precision is preserved in the linked raw JSON files.")
    for key,title,methods in [
        ("v20","V20, 32 values, noise 0.05 to 0.50",[("sparse_online","Sparse BRN"),("score_online","Full score-gradient"),("last_write","Last-write")]),
        ("v21","V21, 32 values, noise 0.20 to 0.45",[("sparse_online","Sparse BRN"),("score_online","Full score-gradient"),("last_write","Last-write")]),
        ("v22","V22, 64 values, noisy update keys",[("sparse_online","Sparse BRN"),("score_online","Full score-gradient"),("ensemble_online","Ensemble"),("last_write","Last-write")]),
    ]:
        heading(doc,title,2)
        d=DATA[key]
        runs=d["per_seed"]
        seed_ids=[x["seed"] for x in runs["sparse_online"]]
        rows=[]
        for seed in seed_ids:
            row=[str(seed)]
            for method,label in methods:
                record=next(x for x in runs[method] if x["seed"]==seed)
                row.append(f"{record['accuracy']['mean']*100:.3f}%")
            rows.append(row)
        add_table(doc,["Seed"]+[x[1] for x in methods],rows,[1.1]+[(5.4/len(methods))]*len(methods),8.2,numeric_cols=list(range(1,len(methods)+1)))
    heading(doc,"V24, same held-out seeds as V22",2)
    ids=[x["seed"] for x in v24["memory_runs"]["sparse_online"]]
    labels=[("sparse_online","Sparse BRN"),("score_online","Full score-gradient"),("last_write","Last-write")]
    rows=[]
    for seed in ids:
        row=[str(seed)]
        for name,_ in labels:
            row.append(f"{next(x for x in v24['memory_runs'][name] if x['seed']==seed)['accuracy']*100:.3f}%")
        for name in ("rnn","gru","lstm"):
            row.append(f"{next(x for x in v24['neural_runs'][name] if x['seed']==seed)['accuracy']*100:.3f}%")
        rows.append(row)
    add_table(doc,["Seed","Sparse BRN","Score-gradient","Last-write","RNN","GRU","LSTM"],rows,[.9,.95,1.12,1.0,.78,.78,.78],7.8,numeric_cols=[1,2,3,4,5,6])
    heading(doc,"Appendix B. Artifact index and known corrections",1)
    artifact_rows=[
        ["Architecture code","architectures/experimental/\nevent_driven_relational_v02.py\nClass: AdaptiveSparseBayesianRelationalNeuronV11"],
        ["V20 config / report / raw","Config: experiment_configs/\nm03_sparse_adaptive_v20.json\nReport / raw stem: M03-BRN-SPARSE-ADAPTIVE-V20\nTimestamp: 20261203_115056"],
        ["V21 config / report / raw","Config: experiment_configs/\nm03_sparse_shift_generalization_v21.json\nReport / raw stem: M03-BRN-SPARSE-SHIFT-GENERALIZATION-V21\nTimestamp: 20261203_115533"],
        ["V22 config / report / raw","Config: experiment_configs/\nm03_noisy_keys_v22.json\nReport / raw stem: M03-BRN-NOISY-KEY-STRESS-V22\nTimestamp: 20261203_121301"],
        ["V24 config / report / raw","Config: experiment_configs/\nm03_noisy_keys_neural_v24.json\nReport / raw stem: M03-NOISY-KEY-NEURAL-BASELINES-V24\nTimestamp: 20261203_123005"],
        ["V23 correction","V23 used a different held-out seed offset from V22 and is exploratory. V24 matches the V22 held-out streams."],
        ["Cumulative comparison files","results/leaderboard/\nrelational_memory.csv\nresults/leaderboard/\npareto_relational_memory.csv"],
        ["Research foundation","research.md\ndocs/research_finding_sparse_brn_v0_11.md\nCURRENT_STATUS.md"],
    ]
    add_table(doc,["Artifact","Location / note"],artifact_rows,[1.55,4.35],8.0)
    heading(doc,"References",1)
    para(doc,"External publications cited in native Word footnotes:")
    for i,item in enumerate([
        "Wu, Yuhuai, Markus N. Rabe, DeLesley Hutchins, and Christian Szegedy. Memorizing Transformers. arXiv:2203.08913, 2022.",
        "Behrouz, Ali, Peilin Zhong, and Vahab Mirrokni. Titans: Learning to Memorize at Test Time. arXiv:2501.00663, 2025.",
        "Behrouz, Ali, Zeman Li, Praneeth Kacham, Majid Daliri, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, and Vahab Mirrokni. ATLAS: Learning to Optimally Memorize the Context at Test Time. arXiv:2505.23735, 2025.",
    ],1):
        doc.add_paragraph(f"{i}. {item}")
    heading(doc,"Research integrity",2)
    para(doc,"Every result in this report comes from an executed experiment preserved in raw JSON. Means and sample standard deviations are across five seeds. V23's split mismatch is disclosed, and corrected V24 results are reported separately. Accuracy is exact-value accuracy on synthetic streams. State-byte figures are estimates, not process RSS. No breakthrough, LLM improvement, or established novelty is claimed.")

    doc.core_properties.title="Sparse Bayesian Relational Neuron v0.11: Experimental Research Report"
    doc.core_properties.subject="Measured synthetic relational-memory results, equations, reproduction protocol, and limitations"
    doc.core_properties.author="Neural Representation Research Lab"
    doc.core_properties.keywords="BRN, relational memory, Bayesian memory, synthetic benchmark"
    doc.save(BASE_DOCX)

    # Insert source citations as true Word footnotes using the document skill helper.
    helper=Path(r"C:\Users\lenovo\.codex\plugins\cache\openai-primary-runtime\documents\26.1201.11735\skills\documents\scripts\insert_note.py")
    notes=[
        ("[[FN1]]","Yuhuai Wu, Markus N. Rabe, DeLesley Hutchins, and Christian Szegedy, “Memorizing Transformers,” arXiv:2203.08913 (2022), https://doi.org/10.48550/arXiv.2203.08913.","Memorizing Transformers","https://arxiv.org/abs/2203.08913"),
        ("[[FN2]]","Ali Behrouz, Peilin Zhong, and Vahab Mirrokni, “Titans: Learning to Memorize at Test Time,” arXiv:2501.00663 (2025), https://doi.org/10.48550/arXiv.2501.00663.","Titans: Learning to Memorize at Test Time","https://arxiv.org/abs/2501.00663"),
        ("[[FN3]]","Ali Behrouz, Zeman Li, Praneeth Kacham, Majid Daliri, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, and Vahab Mirrokni, “ATLAS: Learning to Optimally Memorize the Context at Test Time,” arXiv:2505.23735 (2025), https://doi.org/10.48550/arXiv.2505.23735.","ATLAS: Learning to Optimally Memorize the Context at Test Time","https://arxiv.org/abs/2505.23735"),
    ]
    current=BASE_DOCX
    for i,(marker,text,link_text,url) in enumerate(notes,1):
        out=TMP/f"with_footnote_{i}.docx"
        subprocess.run([sys.executable,str(helper),str(current),"--kind","footnote","--marker",marker,"--text",text,"--link-text",link_text,"--link-url",url,"--out",str(out)],check=True,capture_output=True,text=True)
        current=out
    FINAL_DOCX.parent.mkdir(parents=True,exist_ok=True)
    FINAL_DOCX.write_bytes(current.read_bytes())
    print(FINAL_DOCX)


if __name__=="__main__":
    build()
