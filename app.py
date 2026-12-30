import re
import io
import html
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px

from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Research Ethics Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM DARK THEME
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #111C30;
    border-right: 1px solid #263650;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label, span {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background: #17243A;
    border: 1px solid #2B3C59;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #A78BFA;
}

.stButton > button {
    background: linear-gradient(90deg, #6D5DFB, #9333EA);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 20px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background: #7C3AED;
    color: white;
    border: 1px solid #A78BFA;
}

textarea, input {
    background: #17243A !important;
    color: white !important;
}

[data-testid="stFileUploader"] {
    background: #17243A;
    border: 1px dashed #64748B;
    border-radius: 12px;
    padding: 15px;
}

.risk-card {
    background: #17243A;
    border: 1px solid #334155;
    border-left: 5px solid #A78BFA;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 14px;
}

.highlight-card {
    background: #202E45;
    border-left: 4px solid #F59E0B;
    padding: 13px;
    border-radius: 7px;
    margin: 10px 0;
    overflow-wrap: anywhere;
}

.inline-viewer {
    background: #17243A;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
    line-height: 1.9;
    color: #E2E8F0;
    font-size: 15px;
}

.mark-high {
    background: rgba(239, 68, 68, 0.30);
    color: #FECACA;
    border-bottom: 2px solid #EF4444;
    padding: 2px 5px;
    border-radius: 4px;
    font-weight: 600;
}

.mark-medium {
    background: rgba(245, 158, 11, 0.30);
    color: #FDE68A;
    border-bottom: 2px solid #F59E0B;
    padding: 2px 5px;
    border-radius: 4px;
    font-weight: 600;
}

.mark-low {
    background: rgba(34, 197, 94, 0.25);
    color: #BBF7D0;
    border-bottom: 2px solid #22C55E;
    padding: 2px 5px;
    border-radius: 4px;
    font-weight: 600;
}

.hero {
    background: linear-gradient(120deg, #172554, #312E81, #581C87);
    border: 1px solid #5145A5;
    padding: 28px;
    border-radius: 16px;
    margin-bottom: 25px;
}

.small-muted {
    color: #94A3B8;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. RISK DETECTION DATABASE & DEMO SAMPLES
# =====================================================

RISK_RULES = {

    "Personal Information": {
        "terms": [
            "phone number", "full name", "home address",
            "email address", "date of birth",
            "social security number", "identifiable information",
            "personal information", "identity number"
        ],
        "level": "High",
        "message": "The proposal mentions collecting identifiable personal information.",
        "action": "Collect only necessary information, explain the purpose, obtain consent and consider anonymisation."
    },

    "Data Protection": {
        "terms": [
            "unencrypted", "without encryption",
            "public database", "unprotected data",
            "unauthorized access", "unauthorised access",
            "weak password", "no password protection",
            "data breach", "insecure storage"
        ],
        "level": "High",
        "message": "Potential weaknesses in data protection were detected.",
        "action": "Use encryption, secure storage, restricted access and appropriate retention controls."
    },

    "Data Sharing": {
        "terms": [
            "shared with third parties",
            "share identifiable data",
            "external researchers",
            "sold to third parties",
            "publicly accessible personal data",
            "disclose personal information"
        ],
        "level": "Medium",
        "message": "The proposal may involve external data sharing.",
        "action": "Specify who receives the data, why it is shared and what safeguards apply."
    },

    "Informed Consent": {
        "terms": [
            "without consent", "no consent",
            "consent will not be obtained",
            "participants will not be informed",
            "forced participation", "mandatory participation",
            "deceived without disclosure"
        ],
        "level": "High",
        "message": "Possible informed-consent concerns were detected.",
        "action": "Clearly explain the study, its risks, benefits and participation conditions before enrolment."
    },

    "Participant Safety": {
        "terms": [
            "physical harm", "psychological harm",
            "emotional distress", "dangerous experiment",
            "painful procedure", "risk of injury",
            "stressful experiment", "traumatic experience"
        ],
        "level": "Medium",
        "message": "Potential participant safety or wellbeing concerns were detected.",
        "action": "Include a risk mitigation plan, support procedures and withdrawal options."
    },

    "Vulnerable Participants": {
        "terms": [
            "children", "minors", "underage participants",
            "mentally disabled", "prisoners",
            "pregnant women", "elderly patients",
            "vulnerable population"
        ],
        "level": "Medium",
        "message": "The study may involve participants requiring additional safeguards.",
        "action": "Consider additional protections, appropriate consent procedures and ethics committee approval."
    },

    "Research Integrity": {
        "terms": [
            "fabricate results", "falsify data",
            "manipulate research findings",
            "plagiarize", "plagiarise",
            "hide negative results",
            "invent experimental data",
            "alter results dishonestly"
        ],
        "level": "High",
        "message": "Potential research integrity concerns were detected.",
        "action": "Maintain accurate records, transparent reporting and proper attribution of sources."
    }
}

SAMPLE_PROPOSALS = {
    "High Risk Sample": {
        "title": "Social Media Behavior & Student Records Study",
        "text": (
            "This study will collect the full name, home address, and phone number of "
            "college students to analyze social media habits. All survey responses will "
            "be stored in a public database as unencrypted spreadsheets for convenience. "
            "Due to time limits, participants will not be informed about the exact purpose "
            "of the study, and data will be collected without consent. "
            "The dataset may later be shared with third parties for commercial analysis."
        )
    },
    "Moderate Risk Sample": {
        "title": "Exam Stress & Sleep Quality Survey",
        "text": (
            "This research aims to understand how final exams affect sleep quality among "
            "underage participants in local schools. During the stressful experiment, "
            "participants may experience mild emotional distress when recalling exam pressure. "
            "The anonymized findings will be shared with external researchers from a partner "
            "university to compare regional trends. All records will be kept password protected."
        )
    },
    "Low Risk Sample": {
        "title": "Anonymous Study Habits Questionnaire",
        "text": (
            "This study explores preferred study techniques among university students using "
            "a completely anonymous online questionnaire. The survey will not collect any "
            "personal information, full name, or email address from respondents. Participation "
            "is voluntary, and written informed consent will be obtained before starting the survey. "
            "All aggregated responses will be stored on encrypted university servers, no data will "
            "be stored without encryption, and files will be deleted after the project concludes."
        )
    }
}

NEGATION_PATTERNS = [
    r"\bnot\b",
    r"\bno\b",
    r"\bnever\b",
    r"\bwithout\b",
    r"\bwill not\b",
    r"\bdo not\b",
    r"\bdoes not\b",
    r"\bshall not\b"
]


# =====================================================
# 4. SESSION STATE
# =====================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

if "proposal_text" not in st.session_state:
    st.session_state.proposal_text = ""

if "proposal_title" not in st.session_state:
    st.session_state.proposal_title = ""


# =====================================================
# 5. SENTENCE SPLITTING, ANALYSIS & INLINE HIGHLIGHTER
# =====================================================

def split_sentences(text):
    return re.split(r'(?<=[.!?])\s+', text.strip())


def is_negated(sentence, term):
    sentence_lower = sentence.lower()

    for match in re.finditer(re.escape(term), sentence_lower):
        start = match.start()
        # Lookback window set to 80 characters to catch negations in longer lists
        preceding_text = sentence_lower[max(0, start - 80):start]

        if any(re.search(pattern, preceding_text) for pattern in NEGATION_PATTERNS):
            return True

    return False


def analyze_proposal(text):
    sentences = split_sentences(text)
    findings = []

    for category, rule in RISK_RULES.items():
        matched = []

        for sentence in sentences:
            sentence_lower = sentence.lower()

            for term in rule["terms"]:
                if term in sentence_lower and not is_negated(sentence, term):
                    matched.append({
                        "sentence": sentence,
                        "term": term
                    })
                    break

        if matched:
            findings.append({
                "category": category,
                "level": rule["level"],
                "message": rule["message"],
                "action": rule["action"],
                "sentences": matched
            })

    return findings


def highlight_inline_text(text, findings):
    """
    Escapes HTML safely and highlights matched risky terms
    directly inside the full proposal text.
    """
    safe_text = html.escape(text)
    priority = {"High": 3, "Medium": 2, "Low": 1}

    term_map = {}
    for finding in findings:
        for item in finding["sentences"]:
            t = item["term"]
            lvl = finding["level"]
            if t not in term_map or priority[lvl] > priority[term_map[t]]:
                term_map[t] = lvl

    sorted_terms = sorted(term_map.keys(), key=len, reverse=True)

    for term in sorted_terms:
        level = term_map[term]
        css_class = (
            "mark-high" if level == "High"
            else "mark-medium" if level == "Medium"
            else "mark-low"
        )
        pattern = re.compile(re.escape(html.escape(term)), re.IGNORECASE)
        safe_text = pattern.sub(
            lambda m: f'<span class="{css_class}" title="{level} Risk">{m.group(0)}</span>',
            safe_text
        )

    return safe_text.replace("\n", "<br>")


# =====================================================
# 6. SAFETY SCORE
# =====================================================

def calculate_score(findings):
    score = 100

    for finding in findings:
        if finding["level"] == "High":
            score -= 25
        elif finding["level"] == "Medium":
            score -= 15
        else:
            score -= 5

    return max(0, score)


def get_risk_status(score):
    if score >= 80:
        return "Low Risk", "🟢"
    elif score >= 50:
        return "Moderate Risk", "🟡"
    return "High Risk", "🔴"


# =====================================================
# 7. PDF TEXT EXTRACTION
# =====================================================

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
        text += "\n"
    return text


# =====================================================
# AI SENTENCE REWRITER - PRETRAINED FLAN-T5 MODEL
# =====================================================

@st.cache_resource
def load_ai_model():
    """Load the pretrained FLAN-T5 model once and cache it in Streamlit."""
    model_name = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def rewrite_sentence(sentence):
    """Improve sentence clarity without claiming to verify ethical compliance."""
    tokenizer, model = load_ai_model()

    prompt = (
        "Rewrite the following sentence in clear academic English. "
        "Preserve the original meaning. Do not add facts, information, "
        "promises, or ethical safeguards. Return only the rewritten sentence: "
        + sentence
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


# =====================================================
# 8. PDF REPORT & CONSENT FORM GENERATION
# =====================================================

def generate_pdf(result):
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#4338CA"),
        alignment=TA_CENTER,
        fontSize=20
    )

    story = []

    story.append(Paragraph("RESEARCH ETHICS SCREENING REPORT", title_style))
    story.append(Spacer(1, 18))

    story.append(Paragraph(f"<b>Proposal:</b> {html.escape(result['title'])}", styles["Normal"]))
    story.append(Paragraph(f"<b>Analysis Date:</b> {result['date']}", styles["Normal"]))
    story.append(Spacer(1, 15))

    story.append(Paragraph(f"<b>Safety Score:</b> {result['score']}/100", styles["Heading2"]))
    story.append(Paragraph(f"<b>Risk Status:</b> {result['status']}", styles["Normal"]))
    story.append(Spacer(1, 15))

    data = [["Category", "Risk Level", "Flagged Sentences"]]
    for finding in result["findings"]:
        data.append([
            finding["category"],
            finding["level"],
            str(len(finding["sentences"]))
        ])

    table = Table(data, colWidths=[190, 100, 130])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312E81")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("DETAILED FINDINGS", styles["Heading2"]))

    for finding in result["findings"]:
        story.append(Paragraph(
            f"<b>{html.escape(finding['category'])} - {finding['level']} Risk</b>",
            styles["Heading3"]
        ))
        story.append(Paragraph(html.escape(finding["message"]), styles["Normal"]))
        story.append(Paragraph(
            f"<b>Suggested action:</b> {html.escape(finding['action'])}",
            styles["Normal"]
        ))
        for item in finding["sentences"]:
            story.append(Paragraph(f"• {html.escape(item['sentence'])}", styles["Normal"]))
        story.append(Spacer(1, 10))

    story.append(Spacer(1, 15))
    story.append(Paragraph("ETHICS CHECKLIST", styles["Heading2"]))

    for item, completed in result["checklist"].items():
        status = "Addressed" if completed else "Not addressed"
        story.append(Paragraph(f"{html.escape(item)}: {status}", styles["Normal"]))

    story.append(Spacer(1, 20))
    story.append(Paragraph(
        "<b>Disclaimer:</b> This report provides preliminary automated screening only. "
        "It does not replace formal assessment or approval by a qualified research ethics committee.",
        styles["Italic"]
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def generate_consent_form_pdf(result):
    """
    Generates a tailored Participant Informed Consent Form PDF
    based on the proposal title and detected risk categories.
    """
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ConsentTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#1E3A8A"),
        alignment=TA_CENTER,
        fontSize=18
    )

    story = []
    categories = {f["category"] for f in result["findings"]}

    story.append(Paragraph("PARTICIPANT INFORMED CONSENT FORM", title_style))
    story.append(Spacer(1, 14))

    story.append(Paragraph(f"<b>Study Title:</b> {html.escape(result['title'])}", styles["Normal"]))
    story.append(Paragraph(f"<b>Date Prepared:</b> {result['date']}", styles["Normal"]))
    story.append(Spacer(1, 14))

    story.append(Paragraph("1. Purpose of the Study", styles["Heading3"]))
    story.append(Paragraph(
        "You are invited to participate in an academic research study. "
        "Before deciding to take part, please read this form carefully to understand "
        "why the research is being conducted and what your participation involves.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 10))

    story.append(Paragraph("2. Voluntary Participation & Right to Withdraw", styles["Heading3"]))
    story.append(Paragraph(
        "Your participation in this study is completely voluntary. You may refuse to participate "
        "or withdraw at any time without giving a reason and without any negative consequences.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 10))

    section_num = 3

    if "Personal Information" in categories or "Data Protection" in categories:
        story.append(Paragraph(f"{section_num}. Privacy, Confidentiality & Data Security", styles["Heading3"]))
        story.append(Paragraph(
            "Any personal or identifiable information collected will be strictly anonymized or "
            "pseudonymized. All research data will be encrypted, stored on password-protected "
            "systems accessible only to authorized researchers, and deleted once the study retention "
            "period ends.",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10))
        section_num += 1

    if "Data Sharing" in categories:
        story.append(Paragraph(f"{section_num}. Data Sharing", styles["Heading3"]))
        story.append(Paragraph(
            "Data shared with external researchers or third parties will only be in aggregated, "
            "non-identifiable form unless explicit additional permission is granted by you.",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10))
        section_num += 1

    if "Participant Safety" in categories:
        story.append(Paragraph(f"{section_num}. Potential Risks & Support", styles["Heading3"]))
        story.append(Paragraph(
            "If you experience any discomfort, stress, or distress during the study, you may pause "
            "or stop immediately. Support resources and contact details for the research supervisor "
            "will be made available upon request.",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10))
        section_num += 1

    if "Vulnerable Participants" in categories:
        story.append(Paragraph(f"{section_num}. Additional Safeguards", styles["Heading3"]))
        story.append(Paragraph(
            "Where participants are minors or require extra support, written permission from a "
            "parent, legal guardian, or authorized representative must be obtained alongside "
            "participant assent prior to enrolment.",
            styles["Normal"]
        ))
        story.append(Spacer(1, 10))
        section_num += 1

    story.append(Paragraph(f"{section_num}. Participant Declaration & Signature", styles["Heading3"]))
    story.append(Paragraph(
        "By signing below, I confirm that I have read and understood the information above, "
        "had the opportunity to ask questions, and voluntarily agree to participate in this study.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 20))

    sig_table = Table([
        ["Participant Name:", "_____________________________", "Date:", "______________"],
        ["Participant Signature:", "_____________________________", "", ""],
        ["Researcher Name:", "_____________________________", "Date:", "______________"],
    ], colWidths=[125, 190, 45, 95])

    sig_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
    ]))
    story.append(sig_table)

    story.append(Spacer(1, 18))
    story.append(Paragraph(
        "<i>Draft generated automatically by Research Ethics Analyzer. Review and customize "
        "this template with your faculty supervisor or ethics committee before use.</i>",
        styles["Normal"]
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:
    st.markdown("## 🛡️ Ethics Analyzer")
    st.caption("Research Ethics Screening System")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🔍 Risk Analysis",
            "📋 Ethics Checklist",
            "📊 Reports & History"
        ]
    )

    st.markdown("---")
    st.markdown("### System Information")
    st.caption("Version 2.3")
    st.caption("Rule-based screening + FLAN-T5 sentence rewriting")
    st.caption("Preliminary ethics screening")
    st.markdown("---")
    st.caption("Made with Python + Streamlit")


# =====================================================
# 10. DASHBOARD
# =====================================================

if page == "🏠 Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>🛡️ Research Ethics Analyzer</h1>
        <p>Intelligent preliminary screening for ethical
        concerns in academic research proposals.</p>
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.history
    total = len(history)
    high = sum(1 for h in history if h["status"] == "High Risk")
    low = sum(1 for h in history if h["status"] == "Low Risk")
    moderate = sum(1 for h in history if h["status"] == "Moderate Risk")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Analyses", total)
    c2.metric("High Risk", high)
    c3.metric("Moderate Risk", moderate)
    c4.metric("Low Risk", low)

    st.markdown("## Welcome to your workspace")
    st.write(
        "Analyze research proposals, inspect inline highlights, "
        "compare proposal versions side-by-side, export CSV history, and auto-generate consent form drafts."
    )

    if total > 0:
        st.markdown("### Analysis Overview")
        chart_data = pd.DataFrame({
            "Risk Level": ["High Risk", "Moderate Risk", "Low Risk"],
            "Count": [high, moderate, low]
        })

        fig = px.pie(
            chart_data,
            names="Risk Level",
            values="Count",
            hole=0.55,
            color="Risk Level",
            color_discrete_map={
                "High Risk": "#EF4444",
                "Moderate Risk": "#F59E0B",
                "Low Risk": "#22C55E"
            }
        )
        fig.update_layout(paper_bgcolor="#0B1120", font_color="white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No analysis history yet. Visit Risk Analysis to screen your first research proposal.")


# =====================================================
# 11. RISK ANALYSIS PAGE
# =====================================================

elif page == "🔍 Risk Analysis":
    st.title("🔍 Research Risk Analysis")
    st.write("Enter your research proposal, upload a PDF/TXT document, or load a demo sample below.")

    # Demo Sample Buttons
    st.markdown("**Quick Demo Samples:**")
    d1, d2, d3 = st.columns(3)
    if d1.button("🔴 Load High-Risk Sample"):
        st.session_state.proposal_title = SAMPLE_PROPOSALS["High Risk Sample"]["title"]
        st.session_state.proposal_text = SAMPLE_PROPOSALS["High Risk Sample"]["text"]
        st.rerun()
    if d2.button("🟡 Load Moderate-Risk Sample"):
        st.session_state.proposal_title = SAMPLE_PROPOSALS["Moderate Risk Sample"]["title"]
        st.session_state.proposal_text = SAMPLE_PROPOSALS["Moderate Risk Sample"]["text"]
        st.rerun()
    if d3.button("🟢 Load Low-Risk Sample"):
        st.session_state.proposal_title = SAMPLE_PROPOSALS["Low Risk Sample"]["title"]
        st.session_state.proposal_text = SAMPLE_PROPOSALS["Low Risk Sample"]["text"]
        st.rerun()

    proposal_title = st.text_input(
        "Research Proposal Title",
        value=st.session_state.proposal_title,
        placeholder="Enter your research title"
    )
    st.session_state.proposal_title = proposal_title

    uploaded_file = st.file_uploader("Upload Research Proposal", type=["pdf", "txt"])

    if uploaded_file:
        try:
            if uploaded_file.name.lower().endswith(".pdf"):
                uploaded_text = extract_pdf(uploaded_file)
            else:
                uploaded_text = uploaded_file.getvalue().decode("utf-8", errors="replace")

            st.session_state.proposal_text = uploaded_text
            st.success(f"Successfully loaded {uploaded_file.name}")
        except Exception as e:
            st.error(f"Unable to read document: {e}")

    research_text = st.text_area(
        "Research Proposal Content",
        value=st.session_state.proposal_text,
        height=230,
        placeholder="Paste your research proposal here..."
    )
    st.session_state.proposal_text = research_text

    analyze_button = st.button("🚀 Analyze Research Proposal", use_container_width=True)

    if analyze_button:
        if not research_text.strip():
            st.warning("Please enter or upload a research proposal.")
        else:
            with st.spinner("Analyzing ethical concerns..."):
                findings = analyze_proposal(research_text)
                score = calculate_score(findings)
                status, emoji = get_risk_status(score)

                result = {
                    "title": proposal_title or "Untitled Proposal",
                    "date": datetime.now().strftime("%d %B %Y, %I:%M %p"),
                    "score": score,
                    "status": status,
                    "findings": findings,
                    "text": research_text,
                    "checklist": st.session_state.get("checklist", {})
                }

                st.session_state.latest_result = result
                st.session_state.history.append(result)

    result = st.session_state.latest_result

    if result:
        st.markdown("---")
        st.markdown("## 📊 Analysis Results")

        a, b, c = st.columns(3)
        a.metric("Safety Score", f"{result['score']}/100")
        a.progress(result["score"] / 100)
        b.metric("Risk Categories", len(result["findings"]))
        c.metric("Overall Status", result["status"])

        # Inline Highlighted Proposal Viewer
        st.markdown("### 🖍️ Inline Highlighted Proposal Viewer")
        st.caption("Red = High Risk term | Amber = Medium Risk term | Green = Low Risk term")
        highlighted_html = highlight_inline_text(result["text"], result["findings"])
        st.markdown(f'<div class="inline-viewer">{highlighted_html}</div>', unsafe_allow_html=True)

        st.markdown("### Risk Distribution")
        risk_counts = {"High": 0, "Medium": 0, "Low": 0}
        for finding in result["findings"]:
            risk_counts[finding["level"]] += 1

        chart_df = pd.DataFrame({
            "Risk Level": list(risk_counts.keys()),
            "Count": list(risk_counts.values())
        })

        fig = px.bar(
            chart_df,
            x="Risk Level",
            y="Count",
            color="Risk Level",
            color_discrete_map={
                "High": "#EF4444",
                "Medium": "#F59E0B",
                "Low": "#22C55E"
            }
        )
        fig.update_layout(
            paper_bgcolor="#0B1120",
            plot_bgcolor="#17243A",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("## 🚨 Detailed Risk Findings")

        if result["findings"]:
            for finding in result["findings"]:
                color = {
                    "High": "#EF4444",
                    "Medium": "#F59E0B",
                    "Low": "#22C55E"
                }[finding["level"]]

                with st.container():
                    st.markdown(
                        f"""
                        <div class="risk-card" style="border-left-color:{color}">
                            <h3>{html.escape(finding['category'])}</h3>
                            <p style="color:{color};"><b>{finding['level'].upper()} RISK</b></p>
                            <p>{html.escape(finding['message'])}</p>
                            <p><b>Suggested Action:</b> {html.escape(finding['action'])}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.markdown("**Flagged sentences:**")
                    for item in finding["sentences"]:
                        st.markdown(
                            f'<div class="highlight-card">{html.escape(item["sentence"])}</div>',
                            unsafe_allow_html=True
                        )
        else:
            st.success("No concerns were detected by the current keyword rules.")

        st.markdown("---")
        st.markdown("## 💡 Improvement Recommendations")

        if result["findings"]:
            for finding in result["findings"]:
                st.info(f"**{finding['category']}:** {finding['action']}")
        else:
            st.success("No keyword-based risk findings. Continue reviewing all ethical requirements manually.")

        # AI-assisted language improvement. This does not change risk scores/findings.
        st.markdown("---")
        st.markdown("## 🤖 AI Sentence Rewriter")
        st.write(
            "Improve the grammar and academic clarity of an individual sentence "
            "using the pretrained FLAN-T5 language model."
        )

        sentence_input = st.text_area(
            "Enter a sentence to improve",
            placeholder="Example: We takes peoples personal informations.",
            height=100,
            key="ai_sentence_input"
        )

        if st.button("✨ Rewrite Using AI", key="rewrite_ai_button"):
            if not sentence_input.strip():
                st.warning("Please enter a sentence first.")
            else:
                try:
                    with st.spinner("Loading the AI model and rewriting your sentence..."):
                        improved_sentence = rewrite_sentence(sentence_input.strip())

                    st.markdown("### Original Sentence")
                    st.write(sentence_input)
                    st.markdown("### AI Improved Sentence")
                    st.success(improved_sentence)
                    st.caption(
                        "Review the output before using it. This model improves wording only; "
                        "it does not verify ethical compliance, validate facts, or confirm that safeguards exist."
                    )
                except Exception as e:
                    st.error(f"AI rewriting failed: {e}")

        st.markdown("### 📥 Export Documents")
        dl1, dl2 = st.columns(2)

        pdf = generate_pdf(result)
        dl1.download_button(
            "📥 Download Ethics Screening Report (PDF)",
            data=pdf,
            file_name="Research_Ethics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        consent_pdf = generate_consent_form_pdf(result)
        dl2.download_button(
            "📝 Download Consent Form Draft (PDF)",
            data=consent_pdf,
            file_name="Participant_Consent_Form.pdf",
            mime="application/pdf",
            use_container_width=True
        )


# =====================================================
# 12. ETHICS CHECKLIST PAGE
# =====================================================

elif page == "📋 Ethics Checklist":
    st.title("📋 Research Ethics Checklist")
    st.write("Review the ethical requirements addressed in your study.")

    checklist_items = [
        "Informed consent",
        "Voluntary participation",
        "Right to withdraw",
        "Privacy protection",
        "Data retention and deletion",
        "Ethics committee approval",
        "Participant safety measures",
        "Data confidentiality",
        "Risk mitigation plan",
        "Research transparency"
    ]

    if "checklist" not in st.session_state:
        st.session_state.checklist = {item: False for item in checklist_items}

    st.markdown("### Review Requirements")
    for item in checklist_items:
        st.session_state.checklist[item] = st.checkbox(
            item,
            value=st.session_state.checklist[item],
            key="check_" + item
        )

    completed = sum(st.session_state.checklist.values())
    total = len(checklist_items)
    percentage = int((completed / total) * 100)

    st.markdown("---")
    st.metric("Checklist Completion", f"{percentage}%")
    st.progress(percentage / 100)
    st.write(f"**{completed} of {total} requirements addressed.**")

    if percentage == 100:
        st.success("All checklist items have been marked addressed.")
    else:
        st.warning("Some checklist items still need attention.")

    if st.button("Save Checklist Results"):
        if st.session_state.latest_result:
            st.session_state.latest_result["checklist"] = st.session_state.checklist.copy()
            st.success("Checklist saved to the latest analysis.")
        else:
            st.info(
                "Your checklist selections are saved in this session. "
                "Run an analysis to include them in a report."
            )


# =====================================================
# 13. REPORTS AND HISTORY (WITH CSV EXPORT & COMPARISON)
# =====================================================

elif page == "📊 Reports & History":
    st.title("📊 Reports & Analysis History")
    history = st.session_state.history

    if not history:
        st.info("No previous analyses available.")
    else:
        st.write(f"Total completed analyses: **{len(history)}**")

        history_data = [
            {
                "Proposal": item["title"],
                "Date": item["date"],
                "Safety Score": item["score"],
                "Risk Status": item["status"],
                "Findings": len(item["findings"])
            }
            for item in history
        ]

        df = pd.DataFrame(history_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # --- Export History as CSV ---
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📊 Export History as CSV",
            data=csv_data,
            file_name="ethics_analysis_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.markdown("---")

        # --- Side-by-Side Version Comparison ---
        st.markdown("### ⚖️ Side-by-Side Version Comparison")
        if len(history) < 2:
            st.info("Run at least 2 analyses to compare proposal versions side-by-side.")
        else:
            col_sel_a, col_sel_b = st.columns(2)
            idx_a = col_sel_a.selectbox(
                "Proposal A (Before)",
                range(len(history)),
                index=0,
                format_func=lambda i: f"#{i + 1}: {history[i]['title']} ({history[i]['score']}/100)"
            )
            idx_b = col_sel_b.selectbox(
                "Proposal B (After)",
                range(len(history)),
                index=len(history) - 1,
                format_func=lambda i: f"#{i + 1}: {history[i]['title']} ({history[i]['score']}/100)"
            )

            res_a = history[idx_a]
            res_b = history[idx_b]

            cats_a = {f["category"] for f in res_a["findings"]}
            cats_b = {f["category"] for f in res_b["findings"]}

            resolved = sorted(cats_a - cats_b)
            remaining = sorted(cats_a & cats_b)
            newly_added = sorted(cats_b - cats_a)

            m1, m2, m3 = st.columns(3)
            m1.metric("Proposal A Score", f"{res_a['score']}/100", res_a["status"])
            m2.metric(
                "Proposal B Score",
                f"{res_b['score']}/100",
                delta=res_b["score"] - res_a["score"]
            )
            m3.metric("Risks Resolved", len(resolved))

            c_res, c_rem, c_new = st.columns(3)
            with c_res:
                st.markdown("**✅ Resolved Risks**")
                if resolved:
                    for r in resolved:
                        st.success(r)
                else:
                    st.caption("None")

            with c_rem:
                st.markdown("**⚠️ Remaining Risks**")
                if remaining:
                    for r in remaining:
                        st.warning(r)
                else:
                    st.caption("None")

            with c_new:
                st.markdown("**🆕 Newly Flagged**")
                if newly_added:
                    for r in newly_added:
                        st.error(r)
                else:
                    st.caption("None")

        st.markdown("---")

        st.markdown("### View Previous Assessment")
        selected = st.selectbox(
            "Select a proposal",
            range(len(history)),
            format_func=lambda i: f"{history[i]['title']} - {history[i]['date']}"
        )

        selected_result = history[selected]
        st.metric("Previous Safety Score", f"{selected_result['score']}/100")
        st.write(f"**Status:** {selected_result['status']}")

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "📥 Download Selected Report (PDF)",
            data=generate_pdf(selected_result),
            file_name="Previous_Ethics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
        dl2.download_button(
            "📝 Download Consent Form (PDF)",
            data=generate_consent_form_pdf(selected_result),
            file_name="Previous_Consent_Form.pdf",
            mime="application/pdf",
            use_container_width=True
        )

        st.markdown("---")
        st.caption(
            "Analysis history is stored in Streamlit session state. "
            "It is not permanent database storage."
        )


# =====================================================
# 14. DISCLAIMER
# =====================================================

st.markdown("---")
st.caption(
    "🛡️ Research Ethics Analyzer | Version 2.3 | "
    "Preliminary screening only. This tool does not replace "
    "formal review by a qualified Research Ethics Committee."
)
