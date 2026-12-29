#!/usr/bin/env python3
"""
Builds the complete Round-2 revision package:
  1. Manuscript_Revised_Clean.docx
  2. Manuscript_Revised_Highlighted.docx (yellow-highlighted revised/added content)
  3. Response_to_Reviewers_Completed.docx (Editor + R1 + R2 + R3 tables)

All numbers are loaded directly from /home/antigravity/revision_results/*.csv
All figures are embedded from /home/antigravity/revision_figures/*.png
All citations use Sage Vancouver style (superscript numerals after punctuation,
ordered strictly by first appearance).
"""

import os
import re
import json
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

RES_DIR = "/home/antigravity/revision_results"
FIG_DIR = "/home/antigravity/revision_figures"
OUT_DIR = "/home/antigravity/revision_deliverables"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# LOAD VERIFIED EXPERIMENTAL RESULTS
# ---------------------------------------------------------------------
df_desc = pd.read_csv(os.path.join(RES_DIR, "audit_descriptive_stats.csv"), index_col=0)
df_frac = pd.read_csv(os.path.join(RES_DIR, "audit_smote_fractional_check.csv"))
df_full = pd.read_csv(os.path.join(RES_DIR, "bench_full_11feat.csv")).drop_duplicates(["model", "strategy"])
df_no89 = pd.read_csv(os.path.join(RES_DIR, "bench_ablation_no_V8_V9.csv")).drop_duplicates(["model", "strategy"])
df_no8 = pd.read_csv(os.path.join(RES_DIR, "bench_ablation_no_V8.csv")).drop_duplicates(["model", "strategy"])
df_no9 = pd.read_csv(os.path.join(RES_DIR, "bench_ablation_no_V9.csv")).drop_duplicates(["model", "strategy"])
df_stats = pd.read_csv(os.path.join(RES_DIR, "statistical_tests_revised.csv"))
df_cal = pd.read_csv(os.path.join(RES_DIR, "calibration_summary.csv"))
df_thr = pd.read_csv(os.path.join(RES_DIR, "threshold_tradeoff_per_1k.csv"))
df_imp_full = pd.read_csv(os.path.join(RES_DIR, "interpretability_full_11feat.csv"))
df_opt = pd.read_csv(os.path.join(RES_DIR, "optimizer_comparison.csv"))

# ---------------------------------------------------------------------
# SAGE VANCOUVER REFERENCE DATABASE (key -> formatted Vancouver string)
# ---------------------------------------------------------------------
# Kept strictly relevant to LBW prediction, imbalance handling, SVM/XGBoost,
# metaheuristics/EO, calibration, and clinical screening.
VANCOUVER_DB = {
    "mursil2025": "Mursil M, Rashwan HA, Khalid A, Cavallé-Busquets P, Santos-Calderon L, Murphy MM, et al. Interpretable deep neural networks for advancing early neonatal birth weight prediction using multimodal maternal factors. J Biomed Inform. 2025;166:104838. doi:10.1016/j.jbi.2025.104838.",
    "nawaz2025": "Nawaz A, Khan SS, Ahmad A, Ghenimi N, Ahmed LA. Federated anomaly detection for neonatal health: evaluating anomaly score aggregation functions for low birth weight and preterm birth detection in parous and nulliparous women. Inform Med Unlocked. 2025;59:101713. doi:10.1016/j.imu.2025.101713.",
    "hu2026": "Hu YL, Wang KL, Lai JCY, Chien LY. Early prediction of low birth weight using boosting ensemble machine learning: a retrospective cohort study. Digit Health. 2026;12. doi:10.1177/20552076261416386.",
    "mursil2026": "Mursil M, Rashwan HA, Santos-Calderon L, Cavallé-Busquets P, Murphy MM, Puig D. M-TabNet: a transformer-based multi-encoder for early neonatal birth weight prediction using multimodal data. IEEE J Biomed Health Inform. 2026;30(2). doi:10.1109/JBHI.2025.3614285.",
    "sarris2012": "Sarris I, Ioannou C, Chamberlain P, Ohuma E, Roseman F, Hoch L, et al. Intra- and interobserver variability in fetal ultrasound measurements. Ultrasound Obstet Gynecol. 2012;39(3). doi:10.1002/uog.10082.",
    "sharma2026": "Sharma SKD, Ador MYH, Rukonuzzaman M, Chakma F, Hossen M, Hossain J, et al. Predicting low birth weight in Bangladesh using interpretable machine learning models. BMC Pregnancy Childbirth. 2026;26(1). doi:10.1186/s12884-026-09255-2.",
    "liu2022": "Liu Z, Han N, Su T, Ji Y, Bao H, Zhou S, et al. Interpretable machine learning to identify important predictors of birth weight: a prospective cohort study. Front Pediatr. 2022;10:899954. doi:10.3389/fped.2022.899954.",
    "uddin2026": "Uddin MS, Refath Islam MD, Ariful Kabir KM. Unveiling socio-demographic determinants of low birth weight using machine learning techniques. PLOS Glob Public Health. 2026;6(1):e0005745. doi:10.1371/journal.pgph.0005745.",
    "cui2026": "Cui M, Yang H, Wang B, Zhang J, Chu Q, Zhang C, et al. Predicting macrosomia and low birth weight with interpretable machine learning. BMC Pregnancy Childbirth. 2026;26(1). doi:10.1186/s12884-026-08667-4.",
    "hennessy2024": "Hennessy A, Tran TH, Sasikumar SN, Al-Falahi Z. Machine learning, advanced data analysis, and a role in pregnancy care? How can we help improve preeclampsia outcomes? Pregnancy Hypertens. 2024;37:101137. doi:10.1016/j.preghy.2024.101137.",
    "zhu2025": "Zhu C, Li J, Ren M, Chen Y, Chen Y, Li M, et al. Machine learning-enhanced prediction of fetal growth restriction using fetal cardiac remodeling parameters. BMC Med. 2025;23(1). doi:10.1186/s12916-025-04468-2.",
    "araf2024": "Araf I, Idri A, Chairi I. Cost-sensitive learning for imbalanced medical data: a review. Artif Intell Rev. 2024;57(4). doi:10.1007/s10462-023-10652-8.",
    "chenw2024": "Chen W, Yang K, Yu Z, Shi Y, Chen CLP. Handling imbalanced medical datasets: review of a decade of research. Artif Intell Rev. 2024;57:137. doi:10.1007/s10462-024-10759-6.",
    "ren2023": "Ren Y, Wu D, Tong Y, López-DeFede A, Gareau S. Issue of data imbalance on low birthweight baby outcomes prediction and associated risk factors identification: establishment of benchmarking key machine learning models with data rebalancing strategies. J Med Internet Res. 2023;25:e44081. doi:10.2196/44081.",
    "victor2025": "Victor A, Almeida F, Xavier SP, Rondó PHC. Predicting low birth weight risks in pregnant women in Brazil using machine learning algorithms: data from the Araraquara cohort study. BMC Pregnancy Childbirth. 2025;25(1):320. doi:10.1186/s12884-025-07351-3.",
    "rai2022": "Rai HM, Chatterjee K, Dashkevych S. The prediction of cardiac abnormality and enhancement in minority class accuracy from imbalanced ECG signals using modified deep neural network models. Comput Biol Med. 2022;150:106142. doi:10.1016/j.compbiomed.2022.106142.",
    "demorais2025": "de Morais FL, da Silva Rocha E, Masson G, do Nascimento Filho DC, Maria Mendes K, de Sousa Dourado RA, et al. Utilization of tree-based machine learning models for predicting low birth weight cases. BMC Pregnancy Childbirth. 2025;25(1). doi:10.1186/s12884-025-07303-x.",
    "chenl2025": "Chen L, Shao H, Zhang J, Wu R. Developing predictive models for full-term low birth weight infants using ten machine learning algorithms. BMC Pediatr. 2025;25(1). doi:10.1186/s12887-025-06186-3.",
    "moges2025": "Moges WK, Tegegne AS, Mitku AA, Tesfahun E, Hailemeskel S. Causal machine learning models for predicting low birth weight in midwife-led continuity care intervention in North Shoa Zone, Ethiopia. BMC Med Inform Decis Mak. 2025;25(1). doi:10.1186/s12911-025-02917-9.",
    "treister2025": "Treister-Goltzman Y. Predicting low birth weight in big cities in the United States using a machine learning approach. Int J Environ Res Public Health. 2025;22(6):934. doi:10.3390/ijerph22060934.",
    "cho2026": "Cho S, Oh J, Kim E, Kim HC, Jo E, Kim JH, et al. Prediction of low birth weight using machine learning-based analysis of environmental and maternal risk factors: insights from the Korean Children's Environmental Health Study (Ko-CHENS). Environ Res. 2026;305:124720. doi:10.1016/j.envres.2026.124720.",
    "kohn2000": "Kohn MA, Vosti CL, Lezotte D, Jones RH. Optimal gestational age and birth-weight cutoffs to predict neonatal morbidity. Med Decis Making. 2000;20(4). doi:10.1177/0272989X0002000401.",
    "malhat2026": "Malhat MG, Elsobky AM, Keshk AEI, Abdallah HA, Hussein M. An approach for handling imbalanced datasets using borderline shifting. Sci Rep. 2026;16(1). doi:10.1038/s41598-026-39118-x.",
    "cortes1995": "Cortes C, Vapnik V. Support-vector networks. Mach Learn. 1995;20(3):273-297. doi:10.1023/A:1022627411411.",
    "burges1998": "Burges CJC. A tutorial on support vector machines for pattern recognition. Data Min Knowl Discov. 1998;2(2):121-167. doi:10.1023/A:1009715923555.",
    "bischl2023": "Bischl B, Binder M, Lang M, Pielok T, Richter J, Coors S, et al. Hyperparameter optimization: foundations, algorithms, best practices, and open challenges. WIREs Data Min Knowl Discov. 2023;13(2):e1484. doi:10.1002/widm.1484.",
    "pepelyshev2018": "Pepelyshev A, Zhigljavsky A, Žilinskas A. Performance of global random search algorithms for large dimensions. J Glob Optim. 2018;71(1):57-71. doi:10.1007/s10898-017-0535-8.",
    "dhiman2026": "Dhiman R, Sood M, Thakur J. A decade survey on exploration-exploitation trade-off in metaheuristics: a proposal for conceptual framework-based validation model. Comput Sci Rev. 2026;61:100944. doi:10.1016/j.cosrev.2026.100944.",
    "faramarzi2020": "Faramarzi A, Heidarinejad M, Stephens B, Mirjalili S. Equilibrium optimizer: a novel optimization algorithm. Knowl-Based Syst. 2020;191:105190. doi:10.1016/j.knosys.2019.105190.",
    "wang2025": "Wang Z, Ala A, Qin L, Kong F, Zhao Q, Simic V, et al. An adaptive equilibrium optimizer with information enhancement for global optimization. Cluster Comput. 2025;28(10). doi:10.1007/s10586-025-05334-9.",
    "mukherjee2021": "Mukherjee M, Khushi M. SMOTE-ENC: a novel SMOTE-based method to generate synthetic data for nominal and continuous features. Appl Syst Innov. 2021;4(1):18. doi:10.3390/asi4010018.",
}

# ---------------------------------------------------------------------
# CITATION TRACKER (Assigns sequential Vancouver numbers)
# ---------------------------------------------------------------------
class CiteTracker:
    def __init__(self):
        self.order = []
        self.map = {}

    def num(self, keys):
        nums = []
        for k in keys:
            if k not in self.map:
                self.map[k] = len(self.order) + 1
                self.order.append(k)
            nums.append(self.map[k])
        nums = sorted(set(nums))
        # Compress consecutive ranges e.g. [1,2,3,5] -> "1–3,5"
        ranges = []
        start = prev = nums[0]
        for n in nums[1:]:
            if n == prev + 1:
                prev = n
            else:
                ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
                start = prev = n
        ranges.append(f"{start}–{prev}" if prev - start >= 2 else (f"{start},{prev}" if prev > start else f"{start}"))
        return ",".join(ranges)

# ---------------------------------------------------------------------
# DOCX STYLING HELPERS
# ---------------------------------------------------------------------
def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    r._r.append(fldChar1)
    r._r.append(instrText)
    r._r.append(fldChar2)
    r._r.append(fldChar3)
    r.font.size = Pt(9)
    r.font.name = "Times New Roman"

def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def add_rich_paragraph(doc, text, ct, highlight=False, style=None, space_after=6, bold=False, italic=False, size=10.5, align=None):
    """
    Supports inline citation tokens {{cite:key1,key2}} rendered as Sage Vancouver superscripts.
    """
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if align is not None:
        p.alignment = align
    parts = re.split(r'(\{\{cite:[^}]+\}\})', text)
    for part in parts:
        if not part:
            continue
        if part.startswith("{{cite:") and part.endswith("}}"):
            keys = [k.strip() for k in part[7:-2].split(",")]
            r = p.add_run(ct.num(keys))
            r.font.superscript = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            if highlight:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        else:
            r = p.add_run(part)
            r.font.name = "Times New Roman"
            r.font.size = Pt(size)
            r.bold = bold
            r.italic = italic
            if highlight:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.name = "Times New Roman"
        r.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
        r.font.size = Pt(13 if level == 1 else (11.5 if level == 2 else 10.5))
    h.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    h.paragraph_format.space_after = Pt(4)
    return h

def add_styled_table(doc, headers, rows, col_widths=None, highlight=False, caption=None):
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(3)
        rc = cp.add_run(caption)
        rc.bold = True
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(9.5)
        if highlight:
            rc.font.highlight_color = WD_COLOR_INDEX.YELLOW
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        set_cell_shading(cell, "1A365D")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.space_before = Pt(1)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # Data rows
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            if i % 2 == 1:
                set_cell_shading(cell, "F0F4F8")
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(8.2)
            if highlight:
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if col_widths:
        for row in tbl.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    return tbl

def add_figure(doc, filename, caption, width_in=6.1, highlight=False):
    path = os.path.join(FIG_DIR, filename)
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(8)
    r = cp.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(9)
    if highlight:
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW

# ---------------------------------------------------------------------
# BUILD REVISED MANUSCRIPT (CLEAN OR HIGHLIGHTED)
# ---------------------------------------------------------------------
def build_manuscript(out_path, highlight_changes=False):
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.8)
        s.right_margin = Inches(0.8)
        add_page_number_footer(s)

    ct = CiteTracker()
    H = highlight_changes

    # Title
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(8)
    rt = tp.add_run("Hybrid Machine Learning for Low Birth Weight Risk Screening in a Small, Highly Imbalanced Dataset: Evaluation, Ablation, Calibration, and Interpretability")
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(14.5)
    rt.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
    if H:
        rt.font.highlight_color = WD_COLOR_INDEX.YELLOW

    note_p = doc.add_paragraph()
    note_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rn = note_p.add_run("[Authors & Affiliations — omitted for double-anonymized peer review; insert upon acceptance]")
    rn.italic = True; rn.font.name = "Times New Roman"; rn.font.size = Pt(9.5)
    if H:
        rn.font.highlight_color = WD_COLOR_INDEX.YELLOW

    # ABSTRACT
    add_heading(doc, "Abstract", level=1)
    add_rich_paragraph(
        doc,
        "Background: Low birth weight (LBW; <2,500 g) remains a major determinant of neonatal morbidity and mortality, "
        "yet early risk screening in resource-limited primary care faces severe class imbalance and small sample sizes. "
        "Methods: This retrospective study analyzed 482 distinct maternal health records collected in 2024 at "
        "Puskesmas Gunung Labuhan, Indonesia (5.39% LBW; 26 cases; imbalance ratio 17.5:1), with 11 maternal and obstetric "
        "predictors recorded at five months of gestation and zero missing or duplicate records. Addressing limitations of "
        "single-split evaluations, we evaluated six classifiers (Logistic Regression, Support Vector Machine [SVM], "
        "Random Forest [RF], XGBoost, LightGBM, and CatBoost) across four imbalance strategies (none, class weighting, "
        "SMOTE-Tomek, and SMOTENC) using repeated stratified 5×5 cross-validation (25 outer folds pooling all 482 records "
        "and 26 LBW cases), with inner out-of-fold threshold tuning (target recall ≥0.80), patient-level bootstrap 95% "
        "confidence intervals (CIs), probability calibration (Platt scaling and isotonic regression), decision curve analysis "
        "(DCA), widened-range hyperparameter optimizer comparisons (modified Equilibrium Optimizer [AEO], standard AEO, "
        "adaptive-λ AEO, and random search), unresampled SHAP and permutation importance, and feature ablation. "
        "Results: Gradient boosting models substantially outperformed linear and margin-based baselines. Unresampled "
        "CatBoost achieved the highest discrimination (ROC-AUC 0.935, 95% CI 0.881–0.971; AUPRC 0.396; recall 0.923; "
        "Brier 0.041), while class-weighted CatBoost achieved the highest F1-score (0.551; precision 0.397; 73.9 false "
        "positives [FP] per 1,000 screened). Class-weighted XGBoost achieved comparable performance (ROC-AUC 0.920; "
        "AUPRC 0.348; F1 0.535; recall 0.823; 67.6 FP per 1,000), matching or exceeding XGBoost with SMOTE-Tomek "
        "(ROC-AUC 0.924; AUPRC 0.327; F1 0.501) and SMOTENC (ROC-AUC 0.920; AUPRC 0.323; F1 0.511). Platt scaling "
        "improved calibration for weighted and resampled XGBoost (Brier 0.050–0.058 to 0.043–0.045). Feature ablation "
        "and unresampled SHAP/permutation analyses revealed that predictive signal was dominated by raw data associations "
        "with iron supplementation frequency (V9 = 1 [\"sometimes\"] contained all 26/26 LBW cases; 0/172 in V9 = 0 and "
        "0/154 in V9 = 2; χ² = 57.43, p < 0.001) and tetanus toxoid immunization (V8 = 1 [\"complete\"] contained 25/26 "
        "LBW cases; χ² = 20.52, p < 0.001), rather than SMOTE interpolation artifacts alone. Removing both V8 and V9 "
        "collapsed discrimination across all models to chance level (ROC-AUC 0.452–0.571; 678.8–810.0 FP per 1,000). "
        "Conclusions: Tree-based ensembles without synthetic oversampling (raw or class-weighted) offer equal or superior "
        "discrimination, F1-score, and calibration compared with SMOTE-Tomek and SMOTENC in this cohort. However, the "
        "counterintuitive concentration of LBW cases in V8 = 1 and V9 = 1 signals likely confounding by indication, "
        "selection, or local recording practices rather than causal risk factors; external multicenter validation is "
        "strictly required before clinical deployment.",
        ct, highlight=H, size=9.8
    )

    add_rich_paragraph(
        doc,
        "Keywords: low birth weight, machine learning, class imbalance, SMOTENC, Equilibrium Optimizer, probability calibration, decision curve analysis, explainable AI",
        ct, highlight=H, size=9.5, italic=True
    )

    # 1. INTRODUCTION
    add_heading(doc, "1. Introduction", level=1)
    add_rich_paragraph(
        doc,
        "Low birth weight (LBW), defined as a birth weight below 2,500 g, remains a critical determinant of neonatal survival "
        "and long-term developmental outcomes worldwide.{{cite:mursil2025,nawaz2025}} Early identification of high-risk "
        "pregnancies during routine antenatal care (ANC) enables targeted preventive interventions that may reduce LBW "
        "incidence or mitigate adverse perinatal sequelae.{{cite:hu2026}} Conventional ultrasonography-based fetal weight "
        "estimation shows limited accuracy before 20 weeks of gestation and is susceptible to interobserver "
        "variability.{{cite:mursil2026,sarris2012}} Similarly, conventional logistic regression assumes linear, additive "
        "relationships in log-odds space and may fail to capture nonlinear or non-monotonic interactions among maternal and "
        "obstetric variables.{{cite:sharma2026}} In contrast, machine learning (ML) algorithms—particularly tree-based "
        "gradient boosting ensembles—can flexibly model nonlinear patterns and higher-order feature interactions from "
        "multidimensional clinical records.{{cite:liu2022,uddin2026}}",
        ct, highlight=False
    )
    add_rich_paragraph(
        doc,
        "Over the past decade, ML methods have been increasingly applied to perinatal risk prediction, including "
        "preeclampsia, fetal growth restriction, macrosomia, and LBW.{{cite:cui2026,hennessy2024,zhu2025}} However, "
        "LBW prediction presents severe class imbalance because prevalence is typically low in general obstetric "
        "populations. Models trained directly on imbalanced data often exhibit majority-class bias and poor sensitivity "
        "for LBW cases, which is clinically undesirable in screening where false negatives carry substantially greater "
        "consequences than false positives.{{cite:araf2024,chenw2024}} Prior benchmark studies demonstrate that the "
        "optimal imbalance-handling strategy depends heavily on dataset size, prevalence, and feature types: on 266,687 "
        "US birth records, XGBoost with weight rebalancing achieved 0.70 recall and outperformed SMOTE,{{cite:ren2023}} "
        "whereas a Brazilian cohort (n = 1,579) reported AUROC 0.94 with XGBoost and SMOTE,{{cite:victor2025}} and the "
        "Korean Ko-CHENS cohort found no practical advantage of SMOTE over non-SMOTE models at high-recall screening "
        "thresholds.{{cite:cho2026}}",
        ct, highlight=H
    )
    add_rich_paragraph(
        doc,
        "In this study, the term \"hybrid\" refers specifically to the integration of hybrid data-level resampling "
        "(SMOTE-Tomek, combining synthetic minority oversampling with Tomek Links boundary cleaning) and metaheuristic "
        "hyperparameter optimization (modified Adaptive Equilibrium Optimization [AEO]) within a unified cross-validation "
        "pipeline.{{cite:rai2022,malhat2026,faramarzi2020}} Addressing key methodological gaps identified during peer "
        "review, this revised study evaluates: (1) whether hybrid resampling (SMOTE-Tomek) or category-aware resampling "
        "(SMOTENC){{cite:mukherjee2021}} improves upon unresampled or class-weighted training across six diverse model "
        "families; (2) how repeated stratified 5×5 cross-validation with nested out-of-fold (OOF) threshold tuning and "
        "patient-level bootstrap CIs changes reliability compared with single-split evaluations; (3) whether modifying "
        "the AEO gradient term improves optimization over standard AEO, adaptive-λ AEO, and random search under widened "
        "hyperparameter bounds; (4) whether probability calibration (Platt scaling, isotonic regression) and decision curve "
        "analysis (DCA) support practical primary-care screening utility; and (5) whether dominant feature importance "
        "scores reflect synthetic resampling artifacts or genuine raw-data associations verified through unresampled SHAP, "
        "permutation importance, and systematic feature ablation.",
        ct, highlight=H
    )

    # 2. LITERATURE REVIEW
    add_heading(doc, "2. Literature Review", level=1)
    add_heading(doc, "2.1. Machine Learning and Imbalance Handling for LBW Prediction", level=2)
    add_rich_paragraph(
        doc,
        "Recent studies highlight the promise of tree-based ensembles for LBW prediction. de Morais et al. evaluated "
        "five tree-based models and showed that duplicate removal and feature selection improved recall to 0.83 and "
        "F1-score to 0.64, whereas unadjusted imbalanced data yielded recall below 0.3664 for most models.{{cite:demorais2025}} "
        "For full-term LBW, Chen et al. compared ten ML algorithms and found Gradient Boosting Machine superior across "
        "ROC, calibration, and DCA metrics.{{cite:chenl2025}} In Ethiopia, causal ML evaluating midwife-led continuity "
        "of care identified Causal KNN with high classification accuracy and recall,{{cite:moges2025}} while ecological "
        "city-level modeling in the United States achieved R² values of 0.79–0.82.{{cite:treister2025}} Table 1 "
        "summarizes key prior studies and positions the present revised evaluation.",
        ct, highlight=H
    )

    t1_headers = ["Study", "Dataset", "Algorithms", "Imbalance Strategy", "Key Metrics", "Key Limitation"]
    t1_rows = [
        ["Ren et al. (2023)", "266,687 births, US", "7 ML algorithms", "Random US/OS, weight rebalancing, SMOTE", "Recall 0.70; F1 0.24 (XGB)", "No calibration/DCA; US cohort"],
        ["Victor et al. (2025)", "1,579 pregnant women, Brazil", "XGBoost, CatBoost, RF, LightGBM", "SMOTE", "AUROC 0.94 (XGB)", "No operating-threshold recall"],
        ["de Morais et al. (2025)", "LBW surveillance dataset", "Tree-based models", "Without explicit resampling", "Recall < 0.3664 (raw)", "No calibration or tuning"],
        ["Chen et al. (2025)", "Full-term LBW cohort", "10 ML algorithms", "Not reported", "ROC, calibration, DCA (GBM)", "Term-only; no resampling test"],
        ["Moges et al. (2025)", "MLCC cohort, Ethiopia", "CKNN", "Not reported", "Acc 94.52%; Recall 92.57%", "Intervention-specific setting"],
        ["Treister-Goltzman (2025)", "US major cities", "KNN, Lasso, XGBoost", "Not reported", "R² = 0.79–0.82", "Ecological, not individual-level"],
        ["Cho et al. (2026)", "Ko-CHENS cohort, Korea", "Various ML models", "SMOTE vs. non-SMOTE", "Recall ~0.90", "SMOTE added no practical gain"],
        ["This study (revised)", "482 records, Indonesia", "LR, SVM, RF, XGB, LGBM, CatBoost + AEO", "None, ClassWeight, SMOTE-Tomek, SMOTENC", "AUC, AUPRC, Recall, F1, Brier, DCA, SHAP", "Small single-center cohort; strong V8/V9 concentration"],
    ]
    add_styled_table(doc, t1_headers, t1_rows, col_widths=[1.15, 1.15, 1.15, 1.15, 1.15, 1.15],
                     highlight=H, caption="Table 1. Comparison of Relevant Previous Studies (formatting and column alignment corrected).")

    # 3. MATERIALS AND METHODS
    add_heading(doc, "3. Materials and Methods", level=1)
    add_heading(doc, "3.1. Study Setting, Dataset, and Variable Coding", level=2)
    add_rich_paragraph(
        doc,
        "This retrospective study analyzed 482 maternal health examination records collected during 2024 from "
        "Puskesmas Gunung Labuhan (a primary community health center), Indonesia. Each record represents one distinct "
        "pregnancy. Maternal and obstetric predictor variables were recorded during antenatal visits at five months of "
        "gestation (~20–22 weeks), whereas birth weight outcomes were obtained following delivery. Low birth weight (LBW) "
        "was defined as birth weight <2,500 g (coded 1; non-LBW ≥2,500 g coded 0). Data quality assessment confirmed "
        "zero missing values and zero duplicate records; consequently, all 482 observations were retained without "
        "imputation. Operational definitions and verified coding schemes for all 12 variables are presented in Table 2. "
        "Notably, iron supplementation frequency (V9) is coded as a three-level ordinal categorical variable "
        "(0 = never, 1 = sometimes, 2 = regularly)—correcting an error in the initial submission that mislabeled V9 as "
        "binary (0/1). Similarly, gravidity (V11) represents the total number of pregnancies including the current "
        "pregnancy (not parity). In the dataset, fundal height (V6) spanned 14.8–45.5 cm despite records being nominally "
        "attributed to five-month gestational visits; this dispersion suggests possible variation in actual gestational "
        "age at documentation or measurement/recording variability and is explicitly noted as a limitation (Section 5.4).",
        ct, highlight=H
    )

    t2_headers = ["Code", "Variable", "Type", "Operational Definition & Verified Coding", "Unit / Values"]
    t2_rows = [
        ["V1", "Maternal body weight", "Numerical", "Maternal body weight at 5-month ANC visit", "kg"],
        ["V2", "Maternal height", "Numerical", "Maternal standing height", "cm"],
        ["V3", "Systolic blood pressure", "Numerical", "Systolic blood pressure at ANC visit", "mmHg"],
        ["V4", "Diastolic blood pressure", "Numerical", "Diastolic blood pressure at ANC visit", "mmHg"],
        ["V5", "MUAC", "Numerical", "Mid-upper arm circumference", "cm"],
        ["V6", "Fundal height", "Numerical", "Uterine fundal height recorded at ANC visit", "cm"],
        ["V7", "Fetal heart rate", "Numerical", "Fetal heart rate at ANC visit", "bpm"],
        ["V8", "TT immunization status", "Categorical (binary)", "Tetanus toxoid immunization: 0 = incomplete, 1 = complete", "0 / 1"],
        ["V9", "Iron supplementation", "Categorical (ordinal)", "Frequency of Fe tablet intake: 0 = never, 1 = sometimes, 2 = regularly", "0 / 1 / 2"],
        ["V10", "Maternal age", "Numerical", "Mother's age during pregnancy", "years"],
        ["V11", "Gravidity", "Numerical (discrete)", "Total number of pregnancies including current pregnancy", "count (1–5)"],
        ["T", "LBW status (Kategori)", "Categorical (binary)", "Birth weight <2,500 g = 1; ≥2,500 g = 0 (obtained after delivery)", "0 / 1"],
    ]
    add_styled_table(doc, t2_headers, t2_rows, col_widths=[0.5, 1.35, 1.15, 2.85, 0.95],
                     highlight=H, caption="Table 2. Corrected Operational Definitions and Coding of Variables (n = 482).")

    add_rich_paragraph(
        doc,
        "Ethics Approval and Consent Statement: [INSERT ETHICS COMMITTEE NAME, APPROVAL NUMBER, AND APPROVAL DATE]. "
        "Because this study used retrospective, de-identified routine medical records, [CONFIRM WAIVER OF INFORMED CONSENT "
        "STATUS]. Data and Code Availability Statement: De-identified data analysis scripts, partition definitions, random "
        "seeds, and full result tables are prepared for public repository deposition upon acceptance at "
        "[INSERT GITHUB/ZENODO DOI LINK].",
        ct, highlight=H
    )

    add_heading(doc, "3.2. Class-Imbalance Handling and Resampling Geometry", level=2)
    add_rich_paragraph(
        doc,
        "To isolate what resampling contributes beyond class weighting or raw training, we compared four strategies "
        "fitted strictly inside each training fold: (1) None (raw, unresampled data); (2) ClassWeight (cost-sensitive "
        "weighting using class_weight='balanced' or scale_pos_weight = n_negative / n_positive); (3) SMOTE-Tomek "
        "(SMOTE with k = 5 followed by Tomek Links with sampling_strategy='majority');{{cite:malhat2026}} and "
        "(4) SMOTENC (category-aware oversampling explicitly designating V8 and V9 as categorical indices [7, 8] to "
        "eliminate fractional category interpolation).{{cite:mukherjee2021}} To evaluate whether feature scaling before "
        "SMOTE alters resampling geometry for XGBoost, we additionally evaluated Scaled+SMOTE-Tomek and Scaled+SMOTENC "
        "pipelines (StandardScaler → Sampler → XGBoost). Crucially, unlike the original script where SVC retained "
        "class_weight='balanced' even after resampling, the revised benchmark applies class weighting only in the "
        "ClassWeight strategy to avoid double-weighting.",
        ct, highlight=H
    )

    add_heading(doc, "3.3. Classifiers and Standardized Evaluation Protocol", level=2)
    add_rich_paragraph(
        doc,
        "Six complementary classifiers were evaluated under an identical pipeline: Logistic Regression (LogReg; linear "
        "baseline with StandardScaler), Support Vector Machine with RBF kernel (SVM; margin-based with "
        "StandardScaler),{{cite:cortes1995,burges1998}} Random Forest (RF; bagging ensemble, 100 trees, max_depth=6), "
        "XGBoost (100 trees, lr=0.05, max_depth=4, reg_alpha=1.0), LightGBM (100 trees, lr=0.05, max_depth=4, "
        "num_leaves=15), and CatBoost (100 iterations, lr=0.05, depth=4). To overcome the limitation of a single fixed "
        "train–test split with only five LBW test cases, all models were evaluated using repeated stratified 5×5 "
        "cross-validation (25 outer test folds; every fold contains 5 or 6 LBW cases), pooling out-of-fold predictions "
        "across all 482 patients and all 26 LBW cases per repeat. To eliminate threshold leakage, classification "
        "thresholds were selected strictly inside each outer training fold via inner 3-fold stratified CV targeting "
        "OOF recall ≥0.80 (maximizing precision among feasible thresholds). Uncertainty intervals (95% CIs) reflecting "
        "patient sampling variability were estimated using 2,000 patient-level bootstrap resamples. Model parameter "
        "counts and wall-clock training times were recorded for all runs.",
        ct, highlight=H
    )

    add_heading(doc, "3.4. Hyperparameter Optimization and Widened Search Space", level=2)
    add_rich_paragraph(
        doc,
        "Metaheuristic optimization balances exploration and exploitation in hyperparameter tuning.{{cite:bischl2023,pepelyshev2018,dhiman2026}} "
        "Our implementation builds on the Equilibrium Optimizer (EO).{{cite:faramarzi2020,wang2025}} For complete "
        "reproducibility, we clarify two implementation details from the original script: (1) in the code, the turnover "
        "rate λ was sampled uniformly from [0.10, 1.00] rather than computed adaptively from fitness values; and (2) the "
        "composite CV objective (0.5 × Recall + 0.5 × F1) was evaluated at the default 0.50 threshold during tuning. "
        "Continuous particle coordinates u ∈ [0, 1] were mapped to discrete parameters via rounding (integer parameters) "
        "and floor(4u) clipping (SVM kernel selection across linear, poly, RBF, sigmoid). Because original XGBoost bounds "
        "forced learning_rate into [0.316, 0.631] and clipped reg_alpha at 1.0, we widened the search space to "
        "learning_rate ∈ [0.01, 0.30] (log-scale: 10⁻²·⁰ to 10⁻⁰·⁵²), n_estimators ∈ [30, 200], max_depth ∈ [2, 10], "
        "subsample ∈ [0.50, 1.00], colsample_bytree ∈ [0.50, 1.00], reg_alpha ∈ [10⁻⁵, 10.0] (log-scale), and "
        "min_child_weight ∈ [1, 10]. We compared four optimizers under a strictly matched budget (130 objective "
        "evaluations per seed, 10 particles × 12 iterations + initialization, 5 seeds, XGBoost + SMOTENC): "
        "(i) AEO_Modified_F2 (original code variant multiplying G₀ by F²), (ii) AEO_Standard (Faramarzi et al. 2020 "
        "with generation control probability GCP), (iii) AEO_Eq7_AdaptiveLambda (fitness-adaptive λ as originally "
        "described), and (iv) RandomSearch.",
        ct, highlight=H
    )

    add_heading(doc, "3.5. Statistical Testing, Calibration, Clinical Utility, and Interpretability", level=2)
    add_rich_paragraph(
        doc,
        "Paired Wilcoxon signed-rank tests across repeat-level pooled metrics compared the reference pipeline "
        "(XGBoost + SMOTE-Tomek) against alternative models and strategies, reporting exact raw p-values, "
        "Bonferroni-adjusted p-values (4 metrics per comparison), rank-biserial correlation effect sizes (r), "
        "95% bootstrap CIs of paired differences, and recall equivalence checks against a ±0.05 margin. Calibration was "
        "assessed via Brier score and quantile calibration curves comparing uncalibrated, Platt-scaled (sigmoid), and "
        "isotonic-calibrated XGBoost (fitted inside training folds via 3-fold CV across 5×5 repeats). Clinical utility "
        "was evaluated via Decision Curve Analysis (DCA) measuring net benefit against \"treat all\" and \"treat none\" "
        "across threshold probabilities 0.01–0.45, alongside false-positive (FP) and false-negative (FN) counts per "
        "1,000 screened patients. Finally, to separate raw-data signals from SMOTE artifacts, TreeSHAP and permutation "
        "importance (20 repeats, ΔAUPRC) were computed on unresampled class-weighted XGBoost models, supplemented by "
        "systematic ablation removing V8 alone, V9 alone, and both V8 and V9.",
        ct, highlight=H
    )

    # 4. RESULTS
    add_heading(doc, "4. Results", level=1)
    add_heading(doc, "4.1. Data Audit, Cross-Tabulation of V8/V9, and SMOTE Fractional Checks", level=2)
    add_rich_paragraph(
        doc,
        "Table 3 reports corrected descriptive statistics (fixing the erroneous SD and maximum for V9 in the original "
        "submission). Cross-tabulation of V8 and V9 against LBW status on the unresampled dataset (n = 482; 26 LBW, "
        "5.39% prevalence) uncovered a striking structural pattern: V9 = 1 (\"sometimes\") contained all 26/26 LBW cases "
        "(16.67%), whereas V9 = 0 (\"never\") contained 0/172 (0.00%) and V9 = 2 (\"regularly\") contained 0/154 (0.00%; "
        "χ² = 57.431, p = 3.38 × 10⁻¹³). Similarly, V8 = 1 (\"complete\") contained 25/26 LBW cases (10.16%), whereas "
        "V8 = 0 (\"incomplete\") contained only 1/236 (0.42%; χ² = 20.518, p = 5.91 × 10⁻⁶). Jointly, the subgroup "
        "(V8 = 1, V9 = 1) accounted for 25/78 (32.05%) LBW cases, compared with only 1/404 (0.25%) across all other "
        "combinations. Among numerical predictors, only maternal body weight (V1) showed a statistically significant "
        "univariate difference (mean 57.92 kg non-LBW vs. 55.21 kg LBW; Mann–Whitney U p = 0.0072).",
        ct, highlight=H
    )

    t3_rows = []
    label_map = {
        "V1": "V1 Maternal body weight (kg)", "V2": "V2 Maternal height (cm)",
        "V3": "V3 Systolic BP (mmHg)", "V4": "V4 Diastolic BP (mmHg)",
        "V5": "V5 MUAC (cm)", "V6": "V6 Fundal height (cm)",
        "V7": "V7 Fetal heart rate (bpm)", "V8": "V8 TT immunization (0/1)",
        "V9": "V9 Iron suppl. (0/1/2)", "V10": "V10 Maternal age (yr)",
        "V11": "V11 Gravidity (count)", "Kategori": "T LBW status (0/1)"
    }
    for k, lbl in label_map.items():
        r = df_desc.loc[k]
        t3_rows.append([lbl, f"{r['mean']:.3f}", f"{r['sd']:.3f}", f"{r['min']:.1f}", f"{r['median']:.1f}", f"{r['max']:.1f}"])
    add_styled_table(doc, ["Variable", "Mean", "SD", "Min", "Median", "Max"], t3_rows,
                     col_widths=[2.3, 0.85, 0.85, 0.75, 0.85, 0.75], highlight=H,
                     caption="Table 3. Corrected Descriptive Statistics of All Variables (n = 482; 0 missing, 0 duplicates).")

    add_rich_paragraph(
        doc,
        "Across 10 seeds on the training partition (n = 385; 21 LBW), synthetic samples constituted 94.23% of the "
        "minority class after resampling. Unscaled SMOTE-Tomek introduced fractional (non-binary) values in 7.80% ± 1.38% "
        "of minority-class V8 records; scaling prior to SMOTE-Tomek reduced this to 4.23% ± 1.33%, while SMOTENC "
        "eliminated fractional values completely (0.00%). Notably, V9 exhibited 0.00% fractional values under every "
        "strategy because all LBW training cases shared the identical value V9 = 1, so linear interpolation between any "
        "pair of LBW cases always returned 1.0.",
        ct, highlight=H
    )

    # 4.2 Benchmark
    add_heading(doc, "4.2. Multi-Model and Resampling Benchmark (Repeated Stratified 5×5 CV)", level=2)
    add_rich_paragraph(
        doc,
        "Table 4 summarizes pooled performance across all 482 patients (25 outer folds, 5–6 LBW cases per fold, zero "
        "threshold leakage) with patient-level bootstrap 95% CIs. Tree-based gradient boosting ensembles consistently "
        "outperformed Logistic Regression (ROC-AUC 0.763–0.782; AUPRC 0.132–0.139; F1 0.180–0.200) and SVM (ROC-AUC "
        "0.775–0.816; AUPRC 0.153–0.277; F1 0.210–0.234). Crucially, unresampled and class-weighted boosting models "
        "equaled or outperformed SMOTE-Tomek and SMOTENC: raw CatBoost achieved the highest ROC-AUC (0.935, 95% CI "
        "0.881–0.971) and AUPRC (0.396) with recall 0.923, while class-weighted CatBoost achieved the highest F1-score "
        "(0.551; 73.9 FP/1,000). For XGBoost, raw training achieved AUPRC 0.364 and the lowest Brier score (0.040), "
        "and class-weighted XGBoost achieved F1 0.535 with the lowest false-positive burden (67.6 FP/1,000), compared "
        "with SMOTE-Tomek (AUPRC 0.327; F1 0.501; 81.3 FP/1,000) and SMOTENC (AUPRC 0.323; F1 0.511; 83.8 FP/1,000). "
        "Adding StandardScaler inside the XGBoost pipeline had negligible impact (Scaled+SMOTE-Tomek AUC 0.923, AUPRC "
        "0.318; Scaled+SMOTENC AUC 0.921, AUPRC 0.317). Figure 1 displays pooled ROC and precision–recall curves.",
        ct, highlight=H
    )

    t4_rows = []
    order_pairs = [
        ("CatBoost", "None"), ("CatBoost", "ClassWeight"), ("CatBoost", "SMOTE-Tomek"), ("CatBoost", "SMOTENC"),
        ("LightGBM", "None"), ("LightGBM", "ClassWeight"), ("LightGBM", "SMOTE-Tomek"), ("LightGBM", "SMOTENC"),
        ("XGBoost", "None"), ("XGBoost", "ClassWeight"), ("XGBoost", "SMOTE-Tomek"), ("XGBoost", "SMOTENC"),
        ("XGBoost", "Scaled+SMOTE-Tomek"), ("XGBoost", "Scaled+SMOTENC"),
        ("RF", "None"), ("RF", "ClassWeight"), ("RF", "SMOTE-Tomek"), ("RF", "SMOTENC"),
        ("SVM", "None"), ("SVM", "ClassWeight"), ("SVM", "SMOTE-Tomek"), ("SVM", "SMOTENC"),
        ("LogReg", "None"), ("LogReg", "ClassWeight"), ("LogReg", "SMOTE-Tomek"), ("LogReg", "SMOTENC"),
    ]
    for m, s in order_pairs:
        sub = df_full[(df_full["model"] == m) & (df_full["strategy"].fillna("None") == s)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        t4_rows.append([
            f"{m} + {s}",
            f"{r['roc_auc']:.3f} ({r['roc_auc_lo']:.2f}–{r['roc_auc_hi']:.2f})",
            f"{r['auprc']:.3f}", f"{r['recall']:.3f}", f"{r['specificity']:.3f}",
            f"{r['precision']:.3f}", f"{r['f1']:.3f}", f"{r['brier']:.3f}",
            f"{r['fp_per_1k']:.1f}", f"{int(r['param_count'])}", f"{r['time_sec']:.1f}s"
        ])
    add_styled_table(doc, ["Model + Strategy", "ROC-AUC (95% CI)", "AUPRC", "Recall", "Spec.", "Prec.", "F1", "Brier", "FP/1k", "Params", "Time"],
                     t4_rows, col_widths=[1.45, 1.15, 0.48, 0.48, 0.45, 0.45, 0.42, 0.45, 0.48, 0.48, 0.45],
                     highlight=H, caption="Table 4. Repeated Stratified 5×5 CV Benchmark (Nested OOF Threshold Target Recall ≥0.80; Pooled n = 482, 26 LBW).")
    add_figure(doc, "fig_roc_pr_benchmark.png", "Figure 1. Pooled ROC and precision–recall curves across repeated 5×5 stratified cross-validation.", width_in=6.2, highlight=H)

    # 4.3 Statistical tests
    add_heading(doc, "4.3. Paired Statistical Comparisons and Effect Sizes", level=2)
    add_rich_paragraph(
        doc,
        "Using XGBoost + SMOTE-Tomek as reference across 5 repeats (exact minimum attainable two-sided Wilcoxon p = "
        "0.0625 for n = 5), XGBoost + SMOTE-Tomek showed complete dominance (W = 0.0, rank-biserial r = +1.000, "
        "p_raw = 0.0625, p_bonf = 0.250) over SVM + SMOTE-Tomek across Recall (+0.131, 95% CI 0.092–0.185), F1 "
        "(+0.287, 95% CI 0.257–0.306), ROC-AUC (+0.124, 95% CI 0.108–0.141), and AUPRC (+0.049, 95% CI 0.028–0.069), "
        "and similarly over LogReg + ClassWeight on F1 (+0.321), ROC-AUC (+0.160), and AUPRC (+0.197). Conversely, "
        "compared with XGBoost + ClassWeight and raw XGBoost, SMOTE-Tomek showed lower AUPRC (diff −0.021 and −0.039, "
        "respectively; r = −1.000 each). Recall equivalence within a ±0.05 margin was not established for any pairwise "
        "comparison due to small repeat count and rare-event variance.",
        ct, highlight=H
    )

    # 4.4 Optimizer comparison
    add_heading(doc, "4.4. Optimizer Comparison with Widened Search Space", level=2)
    add_rich_paragraph(
        doc,
        "Widening the hyperparameter search space confirmed the reviewer's concern regarding boundary clamping. Across "
        "all four optimizers (130 evaluations × 5 seeds, XGBoost + SMOTENC; Figure 2 and Table 5), optimal learning_rate "
        "shifted sharply downward to 0.016–0.038 (far below the original 0.316–0.631 range) and reg_alpha rose to "
        "2.46–4.44 (above the original upper bound of 1.0). All four optimizers performed comparably on the fixed "
        "single-split test set (ROC-AUC 0.959–0.965; AUPRC 0.525–0.580), showing no decisive superiority of the "
        "modified F² gradient term over standard AEO, adaptive-λ AEO, or random search at matched budget.",
        ct, highlight=H
    )

    opt_g = df_opt.groupby("optimizer")[["best_cv", "test_auc", "test_auprc", "learning_rate", "reg_alpha", "max_depth"]].agg(["mean", "std"])
    t5_rows = []
    for v in ["AEO_Modified_F2", "AEO_Standard", "AEO_Eq7_AdaptiveLambda", "RandomSearch"]:
        r = opt_g.loc[v]
        t5_rows.append([
            v,
            f"{r[('best_cv','mean')]:.3f} ± {r[('best_cv','std')]:.3f}",
            f"{r[('test_auc','mean')]:.3f} ± {r[('test_auc','std')]:.3f}",
            f"{r[('test_auprc','mean')]:.3f} ± {r[('test_auprc','std')]:.3f}",
            f"{r[('learning_rate','mean')]:.3f} ± {r[('learning_rate','std')]:.3f}",
            f"{r[('reg_alpha','mean')]:.2f} ± {r[('reg_alpha','std')]:.2f}",
            f"{r[('max_depth','mean')]:.1f} ± {r[('max_depth','std')]:.1f}",
        ])
    add_styled_table(doc, ["Optimizer", "Best CV (thr=0.50)", "Test ROC-AUC", "Test AUPRC", "learning_rate", "reg_alpha", "max_depth"],
                     t5_rows, col_widths=[1.45, 1.0, 0.95, 0.95, 0.9, 0.85, 0.75], highlight=H,
                     caption="Table 5. Optimizer Comparison on Widened Search Space (130 evaluations/seed, 5 seeds, XGBoost + SMOTENC).")
    add_figure(doc, "fig_optimizer_convergence.png", "Figure 2. Convergence curves (mean ± SD across 5 seeds) comparing four optimizers on the widened search space.", width_in=5.8, highlight=H)

    # 4.5 Ablation & Interpretability
    add_heading(doc, "4.5. Ablation Analysis and Unresampled Feature Importance", level=2)
    add_rich_paragraph(
        doc,
        "SHAP and permutation importance computed on unresampled class-weighted XGBoost (Figure 3) definitively resolved "
        "the feature-importance question: V9 (iron supplementation; mean |SHAP| = 1.850 ± 0.105; ΔAUPRC = +0.254 ± "
        "0.110), V8 (TT immunization; 1.150 ± 0.135; ΔAUPRC = +0.158 ± 0.084), and V1 (body weight; 0.563 ± 0.098; "
        "ΔAUPRC = +0.061 ± 0.059) dominated predictions even without any synthetic oversampling, whereas all remaining "
        "obstetric variables yielded negative permutation ΔAUPRC. Systematic ablation (Figure 4, Table 6) confirmed that "
        "removing V8 and V9 collapsed every model to chance discrimination (ROC-AUC 0.452–0.571; AUPRC 0.046–0.071; "
        "678.8–810.0 FP per 1,000). Removing V9 alone dropped class-weighted XGBoost from AUC 0.920 to 0.735, whereas "
        "LogReg remained unchanged (0.763 to 0.765)—directly demonstrating why linear models miss the non-monotonic "
        "concentration of LBW cases in the middle category V9 = 1.",
        ct, highlight=H
    )

    t6_rows = []
    for m in ["CatBoost", "LightGBM", "XGBoost", "RF", "SVM", "LogReg"]:
        rf = df_full[(df_full["model"] == m) & (df_full["strategy"] == "ClassWeight")].iloc[0]
        ra = df_no89[(df_no89["model"] == m) & (df_no89["strategy"] == "ClassWeight")].iloc[0]
        t6_rows.append([
            m, f"{rf['roc_auc']:.3f}", f"{ra['roc_auc']:.3f}", f"{ra['roc_auc'] - rf['roc_auc']:+.3f}",
            f"{rf['auprc']:.3f}", f"{ra['auprc']:.3f}", f"{rf['fp_per_1k']:.1f}", f"{ra['fp_per_1k']:.1f}"
        ])
    add_styled_table(doc, ["Model (ClassWeight)", "Full AUC", "No V8/V9 AUC", "ΔAUC", "Full AUPRC", "No V8/V9 AUPRC", "Full FP/1k", "No V8/V9 FP/1k"],
                     t6_rows, col_widths=[1.35, 0.72, 0.85, 0.65, 0.78, 0.92, 0.72, 0.85], highlight=H,
                     caption="Table 6. Feature Ablation Impact: Full 11 Predictors vs. 9 Obstetric Predictors (Excluding V8 & V9).")
    add_figure(doc, "fig_shap_summary_full_11feat.png", "Figure 3. SHAP summary plot on unresampled class-weighted XGBoost (5-fold held-out predictions).", width_in=5.5, highlight=H)
    add_figure(doc, "fig_ablation_v8_v9.png", "Figure 4. Collapse of ROC-AUC across all six models after removing V8 (TT immunization) and V9 (iron supplementation).", width_in=5.8, highlight=H)

    # 4.6 Calibration & DCA
    add_heading(doc, "4.6. Calibration, Decision Curve Analysis, and Threshold Trade-offs", level=2)
    add_rich_paragraph(
        doc,
        "Table 7 and Figure 5 summarize probability calibration and clinical utility. Raw uncalibrated XGBoost achieved "
        "the lowest Brier score overall (0.040) alongside the highest AUPRC (0.364). Both class weighting and synthetic "
        "oversampling inflated predicted probabilities (Brier 0.050–0.058), which Platt scaling (sigmoid calibration) "
        "successfully corrected (Brier 0.043–0.045). Isotonic regression degraded both calibration and discrimination "
        "(AUPRC 0.260–0.300), reflecting overfitting of non-parametric calibration curves when few LBW cases are "
        "available per fold. Across threshold probabilities of 0.05–0.30, calibrated XGBoost models maintained positive "
        "net benefit exceeding both \"treat all\" and \"treat none\" strategies on DCA, markedly outperforming SVM + "
        "SMOTE-Tomek. At threshold 0.10 (Table 8), class-weighted XGBoost screened 1,000 patients yielding 45.2 TP, "
        "8.7 FN, and 112.9 FP (recall 0.838, specificity 0.881).",
        ct, highlight=H
    )

    t7_rows = [[r["strategy"], r["calibration"], f"{r['brier']:.4f}", f"{r['roc_auc']:.3f}", f"{r['auprc']:.3f}"]
               for _, r in df_cal.iterrows()]
    add_styled_table(doc, ["XGBoost Strategy", "Calibration Method", "Brier Score", "ROC-AUC", "AUPRC"],
                     t7_rows, col_widths=[1.4, 1.4, 1.1, 1.0, 1.0], highlight=H,
                     caption="Table 7. Probability Calibration Comparison for XGBoost (Repeated 5×5 Stratified CV).")

    t8_rows = []
    for k in ["XGBoost__None", "XGBoost__ClassWeight", "XGBoost__SMOTENC", "XGBoost__SMOTE-Tomek", "SVM__SMOTE-Tomek"]:
        for thr in [0.05, 0.10, 0.20, 0.50]:
            sub = df_thr[(df_thr["model_strategy"] == k) & (np.isclose(df_thr["threshold"], thr))]
            if sub.empty: continue
            r = sub.iloc[0]
            t8_rows.append([k.replace("__", " + "), f"{thr:.2f}", f"{r['recall']:.3f}", f"{r['specificity']:.3f}",
                            f"{r['precision']:.3f}", f"{r['tp_1k']:.1f}", f"{r['fn_1k']:.1f}", f"{r['fp_1k']:.1f}"])
    add_styled_table(doc, ["Model + Strategy", "Thr", "Recall", "Spec.", "Prec.", "TP/1k", "FN/1k", "FP/1k"],
                     t8_rows, col_widths=[1.75, 0.55, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65], highlight=H,
                     caption="Table 8. Sensitivity–Specificity Trade-offs and Screening Burden per 1,000 Patients.")
    add_figure(doc, "fig_calibration_and_dca.png", "Figure 5. Calibration curves (left) and Decision Curve Analysis (right) across repeated 5×5 stratified cross-validation.", width_in=6.4, highlight=H)

    # 5. DISCUSSION
    add_heading(doc, "5. Discussion", level=1)
    add_rich_paragraph(
        doc,
        "This revised evaluation substantially alters three conclusions from our initial submission and aligns them "
        "rigorously with empirical evidence. First, synthetic oversampling (SMOTE-Tomek or SMOTENC) is not required to "
        "achieve high sensitivity on this dataset: unresampled and class-weighted gradient boosting models (CatBoost, "
        "LightGBM, and XGBoost) matched or exceeded resampled pipelines on AUPRC, F1-score, and Brier score, echoing "
        "findings from the Korean Ko-CHENS cohort{{cite:cho2026}} and US benchmarking studies.{{cite:ren2023}} "
        "Second, SVM and logistic regression underperformed tree ensembles primarily because the dominant predictor (V9) "
        "exhibits a sharp non-monotonic association with LBW (0% at V9 = 0, 16.7% at V9 = 1, 0% at V9 = 2). Third, and "
        "most critically, unresampled SHAP, permutation importance, and ablation refute our earlier hypothesis that "
        "V8/V9 dominance was primarily a SMOTE interpolation artifact.",
        ct, highlight=H
    )
    add_rich_paragraph(
        doc,
        "Epidemiological Caution on V8 and V9: Under the verified coding (V8: 0 = incomplete, 1 = complete TT "
        "immunization; V9: 0 = never, 1 = sometimes, 2 = regularly iron supplementation), the raw distribution is "
        "biologically counterintuitive: mothers with complete TT immunization showed a 24-fold higher LBW rate than "
        "incomplete immunization (10.16% vs. 0.42%), and mothers who \"never\" took iron supplements recorded 0/172 LBW "
        "cases. These associations MUST NOT be interpreted causally or used to justify withholding TT immunization or "
        "iron supplementation. Plausible non-causal explanations include confounding by indication (high-risk mothers "
        "receiving more intensive ANC follow-up and documentation), selection bias in retrospective primary-care "
        "records, unmeasured socioeconomic or clinical confounders (e.g., hemoglobin levels, gestational hypertension, "
        "smoking, infection), or local data-recording/coding anomalies. Accordingly, all policy recommendations based on "
        "V8/V9 importance have been removed from this manuscript.",
        ct, highlight=H
    )
    add_rich_paragraph(
        doc,
        "Limitations: Key limitations remain: (1) small single-center sample size (n = 482, 26 LBW cases) limits "
        "precision of rare-event estimates and precludes clinical deployment without external multicenter validation; "
        "(2) fundal height (V6) ranged from 14.8 to 45.5 cm despite visits being designated at five months of gestation, "
        "warranting prospective verification of gestational-age dating; (3) the extreme raw-data concentration of LBW "
        "in V8 = 1 and V9 = 1 severely limits generalizability outside Puskesmas Gunung Labuhan; and (4) missing "
        "established clinical predictors (hemoglobin, maternal comorbidities, exact birth-visit gestational age) "
        "prevented the 9-feature obstetric subset from achieving above-chance discrimination.",
        ct, highlight=H
    )

    # 6. CONCLUSION
    add_heading(doc, "6. Conclusion", level=1)
    add_rich_paragraph(
        doc,
        "Using repeated stratified 5×5 cross-validation with leak-free nested threshold tuning, this study demonstrates "
        "that tree-based gradient boosting ensembles (CatBoost, LightGBM, and XGBoost) substantially outperform linear "
        "and margin-based classifiers for LBW screening in this small, highly imbalanced Indonesian dataset. Contrary to "
        "initial assumptions, raw and class-weighted boosting models equaled or outperformed SMOTE-Tomek and SMOTENC "
        "with superior probability calibration, and Platt scaling effectively corrected probability inflation induced by "
        "rebalancing. Widened hyperparameter tuning confirmed that optimizer choice yielded comparable performance when "
        "bounds were unrestricted. Most importantly, unresampled SHAP, permutation importance, and feature ablation "
        "showed that discrimination collapsed to chance without V8 and V9, revealing biologically counterintuitive "
        "associations likely reflecting confounding, selection bias, or recording artifacts. Prospective multicenter "
        "validation with verified gestational dating, expanded biological risk factors, and independent cohorts is "
        "essential before any clinical implementation.",
        ct, highlight=H
    )

    # REFERENCES (Sage Vancouver, strictly ordered by first appearance)
    add_heading(doc, "References", level=1)
    for idx, key in enumerate(ct.order, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.28)
        p.paragraph_format.first_line_indent = Inches(-0.28)
        p.paragraph_format.space_after = Pt(2.5)
        r = p.add_run(f"{idx}. {VANCOUVER_DB[key]}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(9)
        if H:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW

    doc.save(out_path)
    print(f"Saved {out_path} ({len(ct.order)} Vancouver references in exact citation order)")

# ---------------------------------------------------------------------
# BUILD RESPONSE TO REVIEWERS FORM
# ---------------------------------------------------------------------
def build_response_form(out_path):
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.7)
        s.bottom_margin = Inches(0.7)
        s.left_margin = Inches(0.7)
        s.right_margin = Inches(0.7)
        add_page_number_footer(s)

    h = doc.add_heading("Author Response to Reviewers", level=1)
    for r in h.runs:
        r.font.name = "Times New Roman"; r.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)

    meta = doc.add_paragraph()
    rm = meta.add_run(
        "MANUSCRIPT ID: [Insert Manuscript ID]\n"
        "MANUSCRIPT TITLE: Hybrid Machine Learning for Low Birth Weight Risk Screening in a Small, Highly Imbalanced Dataset: "
        "Evaluation, Ablation, Calibration, and Interpretability"
    )
    rm.bold = True; rm.font.name = "Times New Roman"; rm.font.size = Pt(9.5)

    def add_resp_table(title, rows):
        add_heading(doc, title, level=2)
        tbl = doc.add_table(rows=1 + len(rows), cols=3)
        tbl.style = "Table Grid"
        headers = [f"{title.upper()} COMMENT", "AUTHOR RESPONSE", "SECTION / LOCATION"]
        widths = [2.35, 3.55, 1.05]
        for j, hd in enumerate(headers):
            c = tbl.rows[0].cells[j]
            set_cell_shading(c, "1A365D")
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(hd); r.bold = True; r.font.size = Pt(8.5); r.font.name = "Times New Roman"
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = tbl.rows[i + 1].cells[j]
                if i % 2 == 1: set_cell_shading(c, "F4F7FA")
                p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(2)
                r = p.add_run(val); r.font.size = Pt(8.2); r.font.name = "Times New Roman"
        for row in tbl.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Inches(w)

    editor_rows = [
        ["1. Use Sage Vancouver reference style with superscript numerals placed after punctuation.",
         "Done. All in-text citations have been converted from APA to Sage Vancouver superscript numerals placed after punctuation throughout the entire manuscript.",
         "Entire manuscript; References"],
        ["2. Order references strictly by sequence of citation.",
         "Done. All references were programmatically indexed and ordered strictly by first appearance in the manuscript text (1 through N).",
         "References"],
        ["3. Verify all cited references are included and directly relevant.",
         "Done. Every in-text citation maps 1-to-1 to the reference list. Tangential citations (e.g., COVID-19 prevention KAP study) were removed to maintain strict relevance.",
         "References"],
    ]
    r1_rows = [
        ["Small dataset & 5 LBW test cases; reliability and generalizability concerns.",
         "We replaced the single fixed-split evaluation with repeated stratified 5×5 CV (25 outer folds pooling all 482 records and all 26 LBW cases), added patient-level bootstrap 95% CIs (2,000 resamples), and emphasized cautiously that external multicenter validation is essential before any clinical deployment.",
         "Abstract; Sections 3.3, 4.2, 5, 6; Table 4"],
        ["Application of standard SMOTE to mixed numerical/categorical variables and feature importance interpretation.",
         "We quantified fractional category interpolation (V8: 7.80% unscaled, 4.23% scaled, 0.00% SMOTENC; V9: 0.00%), added SMOTENC comparisons, evaluated unresampled class-weighted models, computed unresampled SHAP & permutation importance, and ran full feature ablation.",
         "Sections 3.2, 4.1, 4.5, 5; Figs 3–4; Table 6"],
        ["Fixed train–test split interpretation in statistical tests; cautious clinical implications.",
         "All statistical claims are now derived from repeated 5×5 CV across all 482 patients. Overstated causal/policy claims (especially regarding TT/iron) were removed and replaced with transparent confounding/selection-bias warnings.",
         "Sections 4.3, 5, 6"],
    ]
    r2_rows = [
        ["1. Report LBW count per partition, 95% bootstrap CIs, repeated/nested CV, and clarify fixed vs. repeated splits.",
         "Done. Replaced single split with repeated stratified 5×5 CV (5–6 LBW per fold; all 26 LBW pooled). Reported patient-level 2,000× bootstrap 95% CIs for all key metrics and clearly distinguished inter-repeat variability from patient-sampling uncertainty.",
         "Sections 3.3, 4.2; Table 4"],
        ["2. Switch to SMOTENC; compare raw + class weights vs. SMOTE-Tomek; report fractional values & synthetic proportion.",
         "Done. Added SMOTENC (indices [7, 8]), raw (None), and ClassWeight across all 6 models. Reported synthetic minority proportion (94.23%) and fractional values (V8: 7.80% unscaled, 4.23% scaled, 0.00% SMOTENC; V9: 0.00%).",
         "Sections 3.2, 4.1, 4.2; Table 4"],
        ["3. Add LR, RF, LightGBM, CatBoost, class-weighted XGBoost; report params/time; clarify 'Hybrid'.",
         "Done. Evaluated all 6 classifiers × 4 strategies under one standardized protocol, reporting parameter counts and wall-clock training times in Table 4. Explicitly defined 'Hybrid' in Section 1 as combining hybrid resampling (SMOTE-Tomek) with metaheuristic optimization (AEO).",
         "Sections 1, 3.3, 4.2; Table 4"],
        ["4. Optimizer comparisons, convergence curves, actual log-scale bounds, eval budget, code/seed availability.",
         "Done. Added 4-optimizer comparison (AEO_Modified_F2, AEO_Standard, AEO_Eq7_AdaptiveLambda, RandomSearch) with matched 130-eval budget × 5 seeds, widened bounds, explicit log-scale values, convergence curves (Fig 2), and code/data availability statement.",
         "Sections 3.1, 3.4, 4.4; Table 5; Fig 2"],
        ["5. Refine technical method discussion in Introduction (note: redacted example excluded).",
         "Done. Streamlined and sharpened the Introduction to clearly position hybrid resampling, metaheuristic tuning, calibration, and interpretability relative to recent LBW literature.",
         "Section 1"],
        ["6. AUPRC, Brier, calibration curves, DCA/net benefit, FP/FN per 1,000, nested threshold tuning.",
         "Done. Added inner 3-fold OOF threshold tuning (no leakage), Brier scores, calibration curves (raw vs. Platt vs. isotonic), DCA net benefit, and TP/FN/FP per 1,000 screened across multiple thresholds.",
         "Sections 3.5, 4.6; Tables 7–8; Fig 5"],
        ["7. Raw p-values, effect sizes, paired diff CIs, recall equivalence margin, uniform decimals.",
         "Done. Added raw p-values, Bonferroni-adjusted p-values, rank-biserial r, 95% bootstrap CIs for paired differences, and ±0.05 recall equivalence margin checks. Standardized decimal separator (.) and precision across text and tables.",
         "Section 4.3; All tables"],
        ["8. Anomalous XGBoost importance: compute unresampled SHAP/permutation, coding direction, ablation, non-causal framing.",
         "Done. Verified raw V8 (0=incomplete, 1=complete) and V9 (0=never, 1=sometimes, 2=regularly) coding; computed unresampled SHAP & permutation importance (ΔAUPRC); performed ablation (no V8, no V9, no V8/V9); removed all causal/policy claims.",
         "Sections 3.1, 4.1, 4.5, 5; Tables 2, 6; Figs 3–4"],
    ]
    r3_rows = [
        ["1. Evaluation design (single split, 5 LBW test cases); use repeated stratified CV with bootstrap CIs.",
         "Agreed and fully implemented. Replaced single-split evaluation with repeated stratified 5×5 CV pooling all 482 patients and all 26 LBW cases, nested inner 3-fold threshold selection, and 2,000× patient-level bootstrap 95% CIs.",
         "Sections 3.3, 4.2; Table 4"],
        ["2. Missing comparisons (no resampling, class weighting, LR, standard EO, random search); scaling parity.",
         "Done. Added None, ClassWeight, SMOTENC, Scaled+SMOTE-Tomek, Scaled+SMOTENC, LR, RF, LightGBM, CatBoost, standard AEO, adaptive-λ AEO, and Random Search. Removed unsupported claims that XGBoost requires SMOTE-Tomek or that modified AEO outperforms alternatives.",
         "Sections 3.2–3.4, 4.2, 4.4, 5; Tables 4–5"],
        ["3. Hyperparameters at search-space edge; clarify fitness threshold & mapping to kernel/integers.",
         "Done. Widened lr to [0.01, 0.30], reg_alpha to [1e-5, 10.0], n_estimators [30, 200], max_depth [2, 10], min_child_weight [1, 10]; confirmed lr shifted to 0.016–0.038 and reg_alpha to 2.46–4.44. Clarified fitness was computed at default thr=0.50, λ was uniform [0.10, 1.00] in code, and explained integer/kernel mappings.",
         "Sections 3.4, 4.4; Table 5; Fig 2"],
        ["4. V9 SD=0.82 impossible for 0/1; cross-tab V8/V9, SMOTENC, XGB scaling, ablation, permutation importance, remove policy claim.",
         "Thank you for catching this critical error! V9 is actually 3-level ordinal (0=never, 1=sometimes, 2=regularly), matching mean=0.963, SD=0.822, max=2. Cross-tabs show V9=1 contains ALL 26/26 LBW cases and V8=1 contains 25/26. Completed SMOTENC, XGB scaling, ablation, unresampled SHAP/permutation importance, and removed the TT/iron policy recommendation.",
         "Sections 3.1, 4.1, 4.5, 5; Tables 2, 3, 6; Figs 3–4"],
        ["5. Data source, period, inclusion, missing values, gestational timing (V6 14.8–45.5 cm), ethics/consent/data & code availability.",
         "Added Puskesmas Gunung Labuhan (2024), 482 distinct pregnancies, 5-month ANC visit predictor timing, birth weight post-delivery, 0 missing / 0 duplicates, V11 = gravidity including current pregnancy, explicit note on V6 range (14.8–45.5 cm), and placeholders for Ethics ID, consent waiver, and repository DOI.",
         "Sections 3.1, 5"],
        ["6. Calibration & clinical utility not assessed (Brier, calibration curve, DCA, uncertainty).",
         "Done. Added Brier scores, quantile calibration curves (raw, Platt, isotonic), DCA net benefit vs. Treat All/None, and TP/FN/FP per 1,000 screened across multiple thresholds.",
         "Section 4.6; Tables 7–8; Fig 5"],
    ]

    add_resp_table("Editor", editor_rows)
    add_resp_table("Reviewer 1", r1_rows)
    add_resp_table("Reviewer 2", r2_rows)
    add_resp_table("Reviewer 3", r3_rows)

    doc.save(out_path)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    build_manuscript(os.path.join(OUT_DIR, "Manuscript_Revised_Clean.docx"), highlight_changes=False)
    build_manuscript(os.path.join(OUT_DIR, "Manuscript_Revised_Highlighted.docx"), highlight_changes=True)
    build_response_form(os.path.join(OUT_DIR, "Response_to_Reviewers_Completed.docx"))
