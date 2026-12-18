import os
os.environ["USE_TF"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import html as _html
import json
import re
import sys
import time
import urllib.request

import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from gatekeeper_guard import route_query

st.set_page_config(
    page_title="FBR PCT Customs AI | Automated Tariff Classification",
    page_icon="🛃",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CONSTANTS & DOMAIN METADATA
# ==============================================================================
TEAM = "Hammad UL Haq (017) &amp; Samad (045)"
INSTITUTION = "Bahria University Islamabad (BS AI)"

CHAPTERS = {
    "39": ("Plastics & Polymers", "Pipes, sheets, resins, packaging"),
    "52": ("Cotton & Textiles", "Yarn, woven lawn, dyed fabrics"),
    "72": ("Iron & Steel", "CRCA/HRCA coils, sheets, bars"),
    "84": ("Industrial Machinery", "AC units, pumps, engines, tools"),
    "85": ("Electronics & Solar", "Hybrid inverters, PV panels, motors"),
    "87": ("Vehicles & Auto Parts", "Bumpers, brake pads, chassis parts"),
}

CH_COLORS = {
    "39": ("#6D28D9", "#EDE9FE"),
    "52": ("#BE185D", "#FCE7F3"),
    "72": ("#334155", "#E2E8F0"),
    "84": ("#0369A1", "#E0F2FE"),
    "85": ("#B45309", "#FEF3C7"),
    "87": ("#01411C", "#DCFCE7"),
}

PRESETS = {
    "Custom description...": "",
    "Solar Hybrid Inverter 10kW (Ch. 85)": "ON/OFF GRID HYBRID INVERTER 10KW 48V MPPT IP65 SINGLE PHASE 100 PCS",
    "Unstitched Cotton Lawn Fabric (Ch. 52)": "100% COTTON UNSTITCHED DYED LAWN FABRIC PRINTED SUIT 5000 MTR",
    "CRCA Cold-Rolled Steel Coils (Ch. 72)": "CRCA PRIME COILS DC03 1.00 MM X 1250 MM TRIMMED EDGE OILED 495 MT",
    "Toyota Corolla ABS Front Bumper (Ch. 87)": "TOYOTA COROLLA FRONT BUMPER ABS PLASTIC AUTOMOTIVE SPARE PART 200 PCS",
    "UPVC Schedule 40 Pressure Pipe (Ch. 39)": "UPVC PRESSURE WATER PIPE 4 INCH SCHEDULE 40 POLYMER 1500 MTR",
    "Split Inverter AC 2.5 Ton SKD (Ch. 84)": "SPLIT TYPE AC INDOOR AND OUTDOOR UNIT 2.5 TON 30000 BTU R410A SKD CONDITION",
    "Unrelated question test": "who is the prime minister of pakistan",
}

PROBES = [
    "stainless steel automotive exhaust pipe parts",
    "stainless steel car bumper",
    "plastic water pipe valve",
    "electric motor pump",
    "cotton fabric sewing machine parts",
]

MANIFEST = [
    "100% COTTON 30S COMBED YARN CONES 1000 KGS",
    "MONOCRYSTALLINE SOLAR PV PANEL 585W TIER 1 50 PCS",
    "HOT ROLLED STEEL COIL SAE 1006 3.00 MM 500 MT",
    "HEAVY TRUCK DISC BRAKE PAD ASSEMBLY 300 SETS",
    "HDPE INJECTION MOULDING GRADE PELLETS 2500 BAGS",
    "what is the weather in islamabad today",
]

MAX_BATCH_ROWS = 1000

# Custom FBR / Pakistan Customs Official-Style SVG Emblem
FBR_EMBLEM_SVG = """
<svg width="46" height="46" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="32" cy="32" r="30" fill="#01411C" stroke="#D97706" stroke-width="2.5"/>
  <circle cx="32" cy="32" r="24" stroke="#86EFAC" stroke-width="1" stroke-dasharray="3 2"/>
  <path d="M35.5 18.5C28.8 18.5 23.5 23.8 23.5 30.5C23.5 37.2 28.8 42.5 35.5 42.5C38.4 42.5 41 41.5 43.1 39.8C39.8 40.9 36.1 40.1 33.6 37.6C30.4 34.4 30.4 29.2 33.6 26C36.1 23.5 39.8 22.7 43.1 23.8C41 22.1 38.4 21.1 35.5 18.5Z" fill="#FFFFFF"/>
  <polygon points="42,26 43.4,29.8 47.4,29.8 44.2,32.1 45.4,35.9 42,33.6 38.6,35.9 39.8,32.1 36.6,29.8 40.6,29.8" fill="#FBBF24"/>
  <text x="32" y="53" text-anchor="middle" fill="#FDE68A" font-family="Arial, sans-serif" font-size="7.5" font-weight="bold" letter-spacing="1.2">FBR PCT</text>
</svg>
"""

# Zonos-inspired Dotted Trade Globe SVG (purely decorative on right side of hero)
TRADE_GLOBE_SVG = """
<svg width="230" height="175" viewBox="0 0 260 200" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="155" cy="105" r="88" stroke="#CBD5E1" stroke-width="1.2"/>
  <circle cx="155" cy="105" r="68" stroke="#93C5FD" stroke-width="1.2" stroke-dasharray="3 4"/>
  <ellipse cx="155" cy="105" rx="88" ry="32" stroke="#60A5FA" stroke-width="1.2" stroke-dasharray="3 4"/>
  <ellipse cx="155" cy="105" rx="44" ry="88" stroke="#60A5FA" stroke-width="1.2" stroke-dasharray="3 4"/>
  <path d="M85 88 Q 145 35 215 78" stroke="#0284C7" stroke-width="2" stroke-dasharray="4 4" fill="none"/>
  <circle cx="85" cy="88" r="5" fill="#01411C"/>
  <circle cx="85" cy="88" r="9" stroke="#01411C" stroke-width="1.2" opacity="0.4"/>
  <circle cx="215" cy="78" r="5" fill="#0284C7"/>
  <rect x="28" y="34" width="112" height="28" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>
  <circle cx="42" cy="48" r="4" fill="#10B981"/>
  <text x="52" y="52" fill="#0F172A" font-family="monospace" font-size="10.5" font-weight="bold">HS CHAPTER</text>
  <rect x="48" y="138" width="128" height="28" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>
  <circle cx="62" cy="152" r="4" fill="#0284C7"/>
  <text x="72" y="156" fill="#0F172A" font-family="monospace" font-size="10.5" font-weight="bold">FBR TARIFF</text>
</svg>
"""

# ==============================================================================
# CLEAN ENTERPRISE SAAS STYLESHEET (ZONOS + FINDHS.CODES INSPIRED)
# ==============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
  --navy: #0F172A;
  --slate: #475569;
  --blue: #0284C7;
  --blue-soft: #E0F2FE;
  --pk-green: #01411C;
  --pk-soft: #DCFCE7;
  --gold: #D97706;
  --bg: #F8FAFC;
  --card: #FFFFFF;
  --edge: #E2E8F0;
  --sans: 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif;
  --mono: 'JetBrains Mono', Consolas, monospace;
}

html, body, .stApp {
  background-color: #F4F7FA !important;
  color: #0F172A !important;
  font-family: var(--sans);
}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] { visibility: hidden; }
[data-testid="stExpandSidebarButton"], [data-testid="collapsedControl"] { visibility: visible !important; background: #01411C !important; border-radius: 8px; }
[data-testid="stExpandSidebarButton"] *, [data-testid="collapsedControl"] * { color: #fff !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 1rem; max-width: 1240px; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #FFFFFF !important;
  border-right: 1px solid #E2E8F0 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] {
  color: #0F172A !important;
  font-weight: 800 !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
  color: #334155 !important;
}

/* Inputs & Labels */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
  color: #0F172A;
}
[data-testid="stWidgetLabel"] p, label p {
  color: #334155 !important;
  font-weight: 700 !important;
  font-size: 0.76rem !important;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"],
div[data-baseweb="textarea"] > div,
div[data-baseweb="input"],
div[data-baseweb="input"] > div {
  background-color: #FFFFFF !important;
  border: 1.5px solid #CBD5E1 !important;
  border-radius: 10px !important;
  color: #0F172A !important;
}
div[data-baseweb="select"] span,
div[data-baseweb="select"] div,
.stTextArea textarea,
.stTextInput input,
input[type="number"] {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  -webkit-text-fill-color: #0F172A !important;
  font-family: var(--sans) !important;
  font-size: 0.94rem !important;
}
div[data-baseweb="select"] > div:hover,
div[data-baseweb="textarea"]:focus-within,
div[data-baseweb="input"]:focus-within {
  border-color: #0284C7 !important;
  box-shadow: 0 0 0 3px rgba(2, 132, 199, 0.14) !important;
}
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
  background-color: #F1F5F9 !important;
  color: #0F172A !important;
}

/* Primary & Secondary Buttons */
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
  color: #FFFFFF !important;
  border: 0 !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  padding: 0.56rem 1.4rem !important;
  box-shadow: 0 4px 12px rgba(2, 132, 199, 0.25);
  transition: all 0.18s ease;
}
button[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(2, 132, 199, 0.35);
}
button[data-testid="stBaseButton-primary"] p,
button[data-testid="stBaseButton-primary"] span {
  color: #FFFFFF !important;
}
button[data-testid="stBaseButton-secondary"], .stDownloadButton > button {
  background: #FFFFFF !important;
  color: #0F172A !important;
  border: 1.5px solid #CBD5E1 !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
}
button[data-testid="stBaseButton-secondary"]:hover, .stDownloadButton > button:hover {
  border-color: #0284C7 !important;
  color: #0284C7 !important;
}
button[data-testid="stBaseButton-secondary"] p,
.stDownloadButton > button p {
  color: inherit !important;
}

/* Clean Top Navigation Tabs (Zonos / FindHS Style) */
.stTabs [data-baseweb="tab-list"] {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  background: #FFFFFF !important;
  padding: 6px;
  border-radius: 12px;
  border: 1px solid #E2E8F0;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  margin-bottom: 12px;
}
.stTabs [data-baseweb="tab"] {
  height: auto !important;
  padding: 9px 18px !important;
  border-radius: 8px !important;
  background: transparent !important;
  border: 1px solid transparent !important;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span {
  color: #475569 !important;
  font-weight: 700 !important;
  font-size: 0.9rem !important;
}
.stTabs [data-baseweb="tab"]:hover {
  background: #F1F5F9 !important;
}
.stTabs [aria-selected="true"] {
  background: #0F172A !important;
}
.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] span {
  color: #FFFFFF !important;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

/* Enterprise Top Navbar + Zonos Split Hero */
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 14px;
  padding: 12px 20px;
  margin-bottom: 12px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}
.brand-left { display: flex; align-items: center; gap: 12px; }
.brand-name { font-size: 1.08rem; font-weight: 800; color: #0F172A; line-height: 1.2; }
.brand-sub { font-size: 0.76rem; font-weight: 600; color: #64748B; }
.brand-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.nav-pill {
  font-size: 0.76rem;
  font-weight: 700;
  color: #01411C;
  background: #DCFCE7;
  padding: 5px 12px;
  border-radius: 999px;
}
.team-pill {
  font-size: 0.76rem;
  font-weight: 700;
  color: #334155;
  background: #F1F5F9;
  border: 1px solid #E2E8F0;
  padding: 5px 12px;
  border-radius: 999px;
}

.zonos-hero {
  display: grid;
  grid-template-columns: 1.45fr 0.75fr;
  align-items: center;
  gap: 20px;
  background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%);
  border: 1px solid #E2E8F0;
  border-radius: 16px;
  padding: 24px 28px;
  margin-bottom: 14px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
}
.zh-eyebrow {
  font-family: var(--mono);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #0284C7;
  text-transform: uppercase;
  margin-bottom: 6px;
}
.zh-title {
  font-size: 1.95rem;
  font-weight: 800;
  color: #0F172A;
  line-height: 1.15;
  margin-bottom: 8px;
}
.zh-title span { color: #0284C7; }
.zh-desc {
  font-size: 0.94rem;
  color: #475569;
  line-height: 1.55;
  max-width: 640px;
}
.zh-art { display: flex; justify-content: flex-end; }

/* Primary Classification Result Card (Clean, Focused, Uncluttered) */
.verdict-card {
  background: #FFFFFF;
  border: 1.5px solid #E2E8F0;
  border-top: 5px solid var(--c);
  border-radius: 16px;
  padding: 22px 24px;
  margin-top: 12px;
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
}
.vc-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding-bottom: 16px;
  border-bottom: 1px solid #F1F5F9;
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--mono);
  font-size: 0.8rem;
  font-weight: 800;
  padding: 6px 14px;
  border-radius: 999px;
  background: var(--bg);
  color: var(--c);
}
.meta-group { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.meta-tag {
  font-family: var(--mono);
  font-size: 0.78rem;
  font-weight: 700;
  color: #334155;
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  padding: 5px 11px;
  border-radius: 8px;
}

.vc-main {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 22px;
  align-items: center;
  padding: 18px 0;
}
.pct-hero-box {
  background: #F8FAFC;
  border: 1.5px solid #CBD5E1;
  border-radius: 14px;
  padding: 14px 20px;
  text-align: center;
  min-width: 190px;
}
.pct-lbl { font-size: 0.68rem; font-weight: 800; letter-spacing: 0.08em; color: #64748B; text-transform: uppercase; }
.pct-val { font-family: var(--mono); font-size: 1.85rem; font-weight: 800; color: #0F172A; margin: 4px 0; }
.duty-tag {
  display: inline-block;
  font-family: var(--mono);
  font-size: 0.82rem;
  font-weight: 800;
  color: #01411C;
  background: #DCFCE7;
  padding: 3px 12px;
  border-radius: 999px;
}

.clause-clean {
  background: #F8FAFC;
  border-left: 4px solid #0284C7;
  border-radius: 8px;
  padding: 12px 16px;
  font-size: 0.92rem;
  line-height: 1.6;
  color: #0F172A;
}
.advisory-box {
  background: #F0F9FF;
  border: 1px solid #BAE6FD;
  border-radius: 12px;
  padding: 14px 18px;
  margin-top: 14px;
  font-size: 0.92rem;
  line-height: 1.6;
  color: #0F172A;
}
.adv-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
  font-size: 0.76rem;
  font-weight: 800;
  color: #0369A1;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

/* Zonos-Inspired 6-Chapter Coverage Grid */
.ch-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-top: 12px;
}
.ch-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 14px 16px;
  transition: transform 0.15s ease, border-color 0.15s ease;
}
.ch-card:hover { transform: translateY(-2px); border-color: #0284C7; }
.ch-chip {
  display: inline-block;
  font-family: var(--mono);
  font-size: 0.7rem;
  font-weight: 800;
  padding: 3px 9px;
  border-radius: 6px;
  margin-bottom: 6px;
}
.ch-card-title { font-weight: 800; font-size: 0.92rem; color: #0F172A; }
.ch-card-sub { font-size: 0.78rem; color: #64748B; margin-top: 2px; }

/* Diagnostics & Ablation Styling */
.pipe { display: flex; align-items: stretch; gap: 0; margin: 10px 0 16px; }
.pnode {
  flex: 1 1 0;
  background: #FFFFFF;
  border: 1.5px solid #E2E8F0;
  border-top: 4px solid var(--c);
  border-radius: 12px;
  padding: 12px 14px;
}
.pnode.dimmed { opacity: 0.45; border-style: dashed; }
.pn-num { font-family: var(--mono); font-size: 0.7rem; font-weight: 800; color: var(--c); }
.pn-title { font-weight: 800; font-size: 0.88rem; color: #0F172A; margin-top: 5px; }
.pn-sub { font-family: var(--mono); font-size: 0.72rem; color: #64748B; margin-top: 3px; }
.plink { flex: 0 0 22px; align-self: center; height: 2.5px; background: #CBD5E1; }
.plink.active { background: #01411C; }

.kpi-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 12px 0; }
.kpi {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-left: 4px solid var(--c);
  border-radius: 12px;
  padding: 14px 16px;
}
.kpi-l { font-size: 0.68rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: #64748B; }
.kpi-v { font-family: var(--mono); font-size: 1.35rem; font-weight: 800; color: var(--c); margin-top: 4px; }
.kpi-s { font-family: var(--mono); font-size: 0.72rem; color: #64748B; margin-top: 4px; }

.ab-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-top: 4px solid var(--c);
  border-radius: 14px;
  padding: 16px 18px;
}
.hit-item { padding: 9px 0; border-top: 1px solid #F1F5F9; font-size: 0.84rem; color: #1E293B; }

@media (max-width: 850px) {
  .zonos-hero, .vc-main, .kpi-grid, .ch-grid, .pipe { grid-template-columns: 1fr; flex-direction: column; }
  .zh-art { display: none; }
}
.port{position:relative;height:190px;overflow:hidden;border-radius:16px;margin:0 0 18px;background:linear-gradient(#DDEFF8,#F4FAFC);border:1px solid #CBDDE6}
.sea{position:absolute;left:0;right:0;bottom:0;height:46px;background:#1D6F8C}
.ship{position:absolute;bottom:28px;width:190px;animation:sail 22s linear infinite}
.hull{height:32px;line-height:30px;text-align:center;color:#fff;font-weight:800;font-size:.75rem;background:#01411C;clip-path:polygon(0 0,100% 0,88% 100%,8% 100%)}
.cargo{display:flex;justify-content:center;gap:2px}
.box{width:36px;height:22px;background:repeating-linear-gradient(90deg,#B4472E 0 5px,#8E3522 5px 7px)}
.box.y{background:repeating-linear-gradient(90deg,#F2B705 0 5px,#C49300 5px 7px)}
.crane{position:absolute;right:30px;bottom:46px;width:200px;height:130px}
.jib{position:absolute;top:0;right:0;width:100%;height:9px;background:#D97706}
.mast{position:absolute;top:0;right:24px;width:11px;height:100%;background:#D97706}
.hoist{position:absolute;top:9px;left:22px;animation:lift 3.5s ease-in-out infinite alternate}
.cable{width:2px;margin:auto;background:#0F172A;height:20px;animation:cable 3.5s ease-in-out infinite alternate}
@keyframes sail{from{left:-200px}to{left:100%}}
@keyframes cable{to{height:92px}}
[data-testid="stSidebar"]{border-right:5px solid #01411C}
.stTabs [data-baseweb="tab"]{padding:8px 16px;border-radius:8px 8px 0 0}
.stTabs [aria-selected="true"]{background:#DCFCE7}
button[data-testid^="stBaseButton"]{border-radius:8px;transition:transform .15s}
button[data-testid^="stBaseButton"]:hover{transform:translateY(-2px)}
@media(max-width:700px){.crane{display:none}}
@media(prefers-reduced-motion:reduce){.ship,.cable{animation:none}}
</style>
"""


# ==============================================================================
# HTML HELPERS
# ==============================================================================
def render_html(markup: str):
    flat = " ".join(line.strip() for line in str(markup).splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def esc(val) -> str:
    return _html.escape(str(val), quote=True).replace("$", "&#36;").replace("\n", " ")


def ch_badge(ch: str) -> str:
    fg, bg = CH_COLORS.get(ch, ("#0369A1", "#E0F2FE"))
    return f'<span class="ch-chip" style="color:{fg};background:{bg}">CH {esc(ch)}</span>'


def header_and_hero_html() -> str:
    topbar = f"""
    <div class="topbar">
      <div class="brand-left">
        {FBR_EMBLEM_SVG}
        <div>
          <div class="brand-name">Pakistan Customs PCT AI</div>
          <div class="brand-sub">Federal Board of Revenue (FBR) Tariff Schedule FY 2026-27</div>
        </div>
      </div>
      <div class="brand-right">
        <span class="nav-pill">6 tariff chapters covered</span>
        <span class="team-pill">{TEAM} &bull; {INSTITUTION}</span>
      </div>
    </div>
    """
    hero = f"""
    <div class="zonos-hero">
      <div>
        <div class="zh-eyebrow">Customs Tariff Classification</div>
        <div class="zh-title">Classify Commercial Goods into Exact <span>8-Digit PCT Codes</span></div>
        <div class="zh-desc">
          Built for Pakistani importers, exporters, and customs clearing agents. A machine learning model first picks the HS chapter,
          retrieving verified FBR statutory clauses and Customs Duty rates without cross-chapter hallucination.
        </div>
      </div>
      <div class="zh-art">{TRADE_GLOBE_SVG}</div>
    </div>
    """
    port = (
        '<div class="port"><div class="crane"><div class="jib"></div><div class="mast"></div>'
        '<div class="hoist"><div class="cable"></div><div class="box"></div></div></div><div class="sea"></div>'
        '<div class="ship"><div class="cargo"><div class="box"></div><div class="box y"></div><div class="box"></div>'
        '<div class="box y"></div></div><div class="hull">KARACHI PORT</div></div></div>'
    )
    return topbar + hero + port


def pipeline_html(decision=None, l1_ms=0.0, l2_ms=None) -> str:
    if decision is None:
        nodes = [
            ("01 • INPUT", "#475569", "Commercial Invoice", "Awaiting product description", False),
            ("02 • LAYER 1", "#475569", "Calibrated LinearSVC", "Chapter probability & margin", False),
            ("03 • CHECK", "#475569", "Relevance Check", "Threshold & margin verification", False),
            ("04 • LAYER 2", "#475569", "Chapter Search", "FBR tariff database", False),
        ]
        active = [False, False, False]
    else:
        status = decision["status"]
        conf = float(decision.get("confidence") or 0.0)
        ch = decision.get("chapter") or ""
        ch_num = ch[2:4] if ch else "--"
        if status == "ROUTE":
            nodes = [
                ("01 • PARSED", "#01411C", "Commercial Invoice", "Normalized trade text", False),
                ("02 • SCORED", "#01411C", "Calibrated LinearSVC", f"Conf {conf:.1%} ({l1_ms:.1f} ms)", False),
                ("03 • SELECTED", "#01411C", "Chapter Selected", f"Searching Chapter {ch_num}", False),
                ("04 • RETRIEVED", "#0284C7", "Chapter Search", f"chapter_{ch_num} ({l2_ms or 0:.0f} ms)", False),
            ]
            active = [True, True, True]
        elif status == "MANUAL_REVIEW":
            nodes = [
                ("01 • PARSED", "#01411C", "Commercial Invoice", "Normalized trade text", False),
                ("02 • SCORED", "#B45309", "Calibrated LinearSVC", f"Conf {conf:.1%} ({l1_ms:.1f} ms)", False),
                ("03 • HELD", "#B45309", "Manual Review Flag", f"Tentative Ch. {ch_num}", False),
                ("04 • STANDBY", "#64748B", "Chapter Search", "Held for human broker", True),
            ]
            active = [True, True, False]
        else:
            nodes = [
                ("01 • PARSED", "#01411C", "Commercial Invoice", "Normalized trade text", False),
                ("02 • SCORED", "#B4472E", "Calibrated LinearSVC", f"Margin {decision.get('margin', 0):+.2f}", False),
                ("03 • REJECTED", "#B4472E", "Relevance Check", "NOT_IN_CATEGORY", False),
                ("04 • SKIPPED", "#64748B", "Chapter Search", "Search not needed", True),
            ]
            active = [True, True, False]

    parts = []
    for i, (tag, color, title, sub, dimmed) in enumerate(nodes):
        if i > 0:
            parts.append(f'<div class="plink{" active" if active[i-1] else ""}"></div>')
        parts.append(
            f'<div class="pnode{" dimmed" if dimmed else ""}" style="--c:{color}">'
            f'<div class="pn-num">{tag}</div><div class="pn-title">{title}</div><div class="pn-sub">{sub}</div></div>'
        )
    return f'<div class="pipe">{"".join(parts)}</div>'


# ==============================================================================
# BACKEND & CACHED SEARCH
# ==============================================================================
@st.cache_resource(show_spinner="Loading classifier...")
def load_model():
    return joblib.load("models/gatekeeper_svm.joblib")


@st.cache_resource(show_spinner="Loading Layer-2 FBR Tariff Vector Index...")
def load_search():
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path="chroma_db")
    embed = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return client, embed


def parse(doc: str, dist: float, ch: str) -> dict:
    page = re.search(r"Page\s+(\d+)", doc)
    clean_clause = re.sub(r"^\[.*?\]\s*", "", doc)
    code = re.search(r"\b\d{4}\.\d{4}\b", clean_clause)
    after_pct = clean_clause[code.end():] if code else clean_clause
    duty = re.search(r"(?:^|\s)(0|3|5|10|11|15|16|20|25|30|35)(?:\s*%|\s|$)", after_pct)
    duty_num = int(duty.group(1)) if duty else None
    return {
        "Chapter": ch,
        "PCT code": code.group(0) if code else "Heading Match",
        "Duty": f"{duty_num}% CD" if duty_num is not None else "Refer to FBR Schedule",
        "DutyNum": duty_num,
        "Page": page.group(1) if page else "N/A",
        "Similarity": round(max(0.0, 1.0 - float(dist)), 3),
        "Clause": clean_clause,
    }


def query(ch: str, k: int, **kwargs):
    client, embed = load_search()
    col = client.get_collection(f"chapter_{ch}", embedding_function=embed)
    return col.query(n_results=k, **kwargs)


MIN_MATCH, MIN_GAP = 0.45, 0.02  # starting values: tune on products with verified codes


def review_reason(hits: list):
    if not hits or hits[0]["Similarity"] < MIN_MATCH:
        return "the best match score is low"
    if len(hits) > 1 and hits[0]["Similarity"] - hits[1]["Similarity"] < MIN_GAP:
        return "the top two matches are very close"
    return None


@st.cache_data(show_spinner=False, max_entries=200)
def tariff_wording(text: str, _key: str, base_url: str, llm_model: str) -> str:
    return call_openai_compatible(_key, base_url, llm_model, [
        {"role": "system", "content": "Rewrite this invoice line as a short HS tariff style description of the goods "
         "(legal product name, function, material). Under 20 words. No codes, no explanation."},
        {"role": "user", "content": text}])


@st.cache_data(show_spinner=False, max_entries=500)
def search(ch: str, text: str, k: int) -> list:
    res = query(ch, k, query_texts=[text])
    return [parse(d, x, ch) for d, x in zip(res["documents"][0], res["distances"][0])]


@st.cache_data(show_spinner=False, max_entries=100)
def search_all(text: str) -> list:
    vector = load_search()[1]([text])
    hits = []
    for ch in CHAPTERS:
        try:
            res = query(ch, 2, query_embeddings=vector)
            hits += [(x, parse(d, x, ch)) for d, x in zip(res["documents"][0], res["distances"][0])]
        except Exception:
            continue
    return [h for _, h in sorted(hits, key=lambda p: p[0])[:4]]


def classify_batch(lines: list, threshold: float) -> pd.DataFrame:
    rows, groups = [], {}
    for i, text in enumerate(lines):
        d = route_query(model, text, conf_threshold=threshold)
        rows.append({
            "Description": text,
            "Status": d["status"],
            "Chapter": d["chapter"] or "Not covered",
            "Confidence": f"{float(d.get('confidence') or 0):.1%}",
            "PCT code": "-",
            "Duty": "-",
            "Check": "MANUAL REVIEW",
        })
        if d["status"] == "ROUTE":
            groups.setdefault(d["chapter"][2:4], []).append(i)
    for ch, ids in groups.items():
        try:
            res = query(ch, 3, query_texts=[lines[i] for i in ids])
            for i, docs, dists in zip(ids, res["documents"], res["distances"]):
                if docs:
                    top3 = [parse(doc, x, ch) for doc, x in zip(docs, dists)]
                    rows[i].update({"PCT code": top3[0]["PCT code"], "Duty": top3[0]["Duty"],
                                    "Check": "MANUAL REVIEW" if review_reason(top3) else "Confirm"})
                    for n, h in enumerate(top3, 1):
                        rows[i][f"Option {n} (score)"] = f"{h['PCT code']} ({h['Similarity']:.2f})"
        except Exception:
            for i in ids:
                rows[i]["PCT code"] = "SEARCH ERROR"
    return pd.DataFrame(rows)


# ==============================================================================
# LAYER 3: GROUNDED LLM SENTENCE FORMATTER & CONVERSATIONAL ASSISTANT
# ==============================================================================
def call_openai_compatible(api_key: str, base_url: str, model_name: str, messages: list) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model_name,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 900,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "pct-app/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def format_grounded_advisory(query_text: str, decision: dict, hits: list, api_key: str, base_url: str, llm_model: str) -> tuple:
    status = decision["status"]
    conf = float(decision.get("confidence") or 0.0)
    ch_label = decision.get("chapter") or "None"

    if status != "ROUTE" or not hits:
        if status == "NOT_IN_CATEGORY":
            return (
                f"The product description '{query_text}' is outside the 6 scoped FBR tariff chapters ({decision.get('reason', '')}). "
                f"Vector lookup was skipped so no invalid PCT code is assigned.",
                "Automatic check",
            )
        return (
            f"The item '{query_text}' tentatively matches {ch_label} at {conf:.1%} confidence, which is below the active {threshold:.0%} threshold. "
            f"It has been held for manual verification by a licensed Pakistan Customs clearing officer.",
            "Automatic check",
        )

    top = hits[0]
    ch_num = top["Chapter"]
    ch_desc = CHAPTERS[ch_num][0]

    if api_key.strip():
        ctx = (
            f"Product: {query_text}\nChapter: {ch_num} ({ch_desc}) | Confidence: {conf:.1%}\n"
            f"Top PCT Code: {top['PCT code']} | Duty: {top['Duty']} | FBR Page: {top['Page']}\nClause: {top['Clause']}"
        )
        sys_prompt = (
            "You are a Pakistan Customs (FBR PCT) Clearance Assistant. Rewrite these verified tariff facts into 2 clear, formal sentences "
            "for an importer. Use ONLY the provided PCT code, duty rate, and page number."
        )
        try:
            out = call_openai_compatible(
                api_key.strip(), base_url, llm_model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": ctx}],
            )
            return out, f"LLM API ({llm_model})"
        except Exception as e:
            return (
                f"Under FBR Pakistan Customs Tariff (FY 2026-27), '{query_text}' is classified in Chapter {ch_num} ({ch_desc}) "
                f"under PCT Code {top['PCT code']} (Page {top['Page']}) with {top['Duty']}. (Offline fallback: {e})",
                "Grounded Sentence Engine",
            )

    sentence = (
        f"Under the FBR Pakistan Customs Tariff (FY 2026-27), '{query_text}' is routed to Chapter {ch_num} ({ch_desc}) "
        f"with {conf:.1%} confidence and suggested under PCT Code {top['PCT code']} (FBR Schedule Page {top['Page']}), "
        f"attracting a statutory Customs Duty of {top['Duty']}."
    )
    return sentence, "Grounded Sentence Engine"


def answer_grounded_chat(user_msg: str, query_text: str, decision: dict, hits: list, api_key: str, base_url: str, llm_model: str) -> str:
    status = decision["status"]
    conf = float(decision.get("confidence") or 0.0)
    ch = decision.get("chapter") or "None"

    if api_key.strip():
        ctx = f"Item: {query_text}\nStatus: {status}\nChapter: {ch} ({conf:.1%})\n"
        for i, h in enumerate(hits, 1):
            ctx += f"#{i}: PCT {h['PCT code']} | Duty: {h['Duty']} | Page: {h['Page']} | {h['Clause']}\n"
        sys_prompt = (
            "You are a friendly Pakistan Customs assistant. Chat naturally and explain general import and export "
            "concepts. Quote PCT codes, duty rates and page numbers ONLY from the evidence below. If it is not there, "
            "ask the user to classify the product in the first tab. Tell users to verify taxes with FBR."
        )
        try:
            return call_openai_compatible(
                api_key.strip(), base_url, llm_model,
                [{"role": "system", "content": sys_prompt + "\n\n" + ctx}] + st.session_state["chat_history"][-8:],
            )
        except Exception as e:
            return f"LLM API error: {e}. Check the key, base URL and model name in the sidebar."

    if status == "NO_ITEM":
        return "Add a free API key in the sidebar to chat with me, or classify a product in the first tab."

    if status != "ROUTE" or not hits:
        return (
            f"For **{query_text}**, the classifier returned **{status}** ({decision.get('reason', '')}). "
            f"No 8-digit PCT code was assigned because tariff search is skipped for `{status}`."
        )

    top = hits[0]
    q_low = user_msg.lower()
    if any(k in q_low for k in ["duty", "tax", "cost", "rate", "percent", "calculate"]):
        return (
            f"**PCT {top['PCT code']}** (FBR Tariff Page {top['Page']}) carries a statutory **Customs Duty of {top['Duty']}**. "
            f"For commercial imports in Pakistan, standard import-stage taxes also include **18% Sales Tax (GST)** on duty-paid value "
            f"and **5.5% Withholding Income Tax (WHT)** on duty-and-GST-paid value."
        )
    if any(k in q_low for k in ["why", "reason", "compare", "alternative", "second", "other"]):
        if len(hits) > 1:
            return (
                f"**PCT {top['PCT code']}** ranked #1 with the highest cosine similarity (**{top['Similarity']:.3f}**) inside Chapter {top['Chapter']} "
                f"({CHAPTERS[top['Chapter']][0]}). The next closest candidate in the same chapter is **{hits[1]['PCT code']}** "
                f"({hits[1]['Duty']}, similarity **{hits[1]['Similarity']:.3f}**)."
            )
        return f"**PCT {top['PCT code']}** matched with **{top['Similarity']:.3f}** semantic similarity in Chapter {top['Chapter']}."
    if any(k in q_low for k in ["document", "gd", "weboc", "clear", "import", "psw"]):
        return (
            f"To file a Goods Declaration (GD) on **WeBOC / Pakistan Single Window (PSW)** under **PCT {top['PCT code']}**, "
            f"prepare: (1) Commercial Invoice, (2) Packing List, (3) Bill of Lading / Airway Bill, (4) Letter of Credit / Bank Contract, "
            f"and (5) applicable regulatory certificates (such as PSQCA / AEDB compliance for Chapter 85 electrical/solar goods)."
        )
    return (
        f"The active consignment **{query_text}** is classified under **PCT {top['PCT code']}** (Chapter {top['Chapter']} — "
        f"{CHAPTERS[top['Chapter']][0]}) at **{top['Duty']}** (FBR Page {top['Page']}). Ask me about import taxes, WeBOC clearance documents, or alternative subheadings."
    )


# ==============================================================================
# INITIALIZE PAGE & STATE
# ==============================================================================
render_html(CSS + header_and_hero_html())

if not os.path.exists("models/gatekeeper_svm.joblib"):
    st.error("Model not found (`models/gatekeeper_svm.joblib`). Run `python src/02_train_gatekeeper.py` first.")
    st.stop()
model = load_model()

st.session_state.setdefault("t1_preset", "Custom description...")
st.session_state.setdefault("t1_query", "")
st.session_state.setdefault("chat_history", [])


def on_preset_change():
    st.session_state["t1_query"] = PRESETS[st.session_state["t1_preset"]]


with st.sidebar:
    st.header("Clearance Controls")
    threshold = st.slider(
        "Confidence Threshold",
        0.45,
        0.95,
        0.65,
        0.05,
        help="Updates routing status in real time.",
    )
    top_k = st.slider(
        "Candidate Matches (Top-K)",
        1,
        5,
        3,
        help="Updates retrieved PCT candidates in real time.",
    )
    st.divider()
    with st.expander("⚙️ Layer-3 LLM Settings (Optional)", expanded=False):
        llm_api_key = st.text_input(
            "API Key",
            value=os.environ.get("GROQ_API_KEY", ""),
            type="password",
            placeholder="Optional (uses offline engine if blank)",
        )
        llm_base_url = st.text_input("Base URL", value="https://api.groq.com/openai/v1")
        llm_model = st.text_input("Model", value="openai/gpt-oss-120b")
    st.caption(f"Built by Hammad UL Haq (017) & Samad (045) | {INSTITUTION}")

# ==============================================================================
# 4 FOCUSED, UNCLUTTERED TABS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Classify & Duty Lookup",
    "💬 Customs AI Advisor",
    "📊 ML Diagnostics & Ablation",
    "📦 Batch Port Manifest",
])

# ==============================================================================
# TAB 1: CLEAN CLASSIFICATION & DUTY WORKBENCH (FINDHS.CODES + ZONOS STYLE)
# ==============================================================================
with tab1:
    c_in1, c_in2, c_in3 = st.columns([2.2, 1.3, 1.0])
    with c_in1:
        st.text_area(
            "Commercial Invoice Product Description",
            key="t1_query",
            height=74,
            placeholder="Enter product description (e.g., ON/OFF GRID HYBRID INVERTER 10KW 48V MPPT)...",
        )
    with c_in2:
        st.selectbox("Quick Sample Presets", list(PRESETS.keys()), key="t1_preset", on_change=on_preset_change)
    with c_in3:
        cif_pkr = st.number_input("CIF Value in PKR (Optional)", min_value=0, value=0, step=50000)

    if st.button("🔍 Classify PCT Code", type="primary"):
        q_text = st.session_state["t1_query"].strip()
        if not q_text:
            st.warning("Please enter or select a commercial invoice product description.")
        else:
            st.session_state["active_query"] = q_text
            st.session_state["chat_history"] = []

    active_q = st.session_state.get("active_query", "")

    if not active_q:
        cards_html = "".join(
            f'<div class="ch-card">{ch_badge(ch)}<div class="ch-card-title">{esc(title)}</div>'
            f'<div class="ch-card-sub">{esc(desc)}</div></div>'
            for ch, (title, desc) in CHAPTERS.items()
        )
        render_html(f'<div style="margin-top:16px;font-weight:800;font-size:0.95rem;color:#334155">Scoped FBR Tariff Chapters (Active Index)</div><div class="ch-grid">{cards_html}</div>')
    else:
        t0 = time.perf_counter()
        d = route_query(model, active_q, conf_threshold=threshold)
        l1_ms = (time.perf_counter() - t0) * 1000

        hits, l2_ms, err = [], None, None
        if d["status"] == "ROUTE":
            ch = d["chapter"][2:4]
            t1 = time.perf_counter()
            try:
                wording = ""
                if llm_api_key.strip():
                    try:
                        wording = tariff_wording(active_q, llm_api_key.strip(), llm_base_url, llm_model)
                        st.caption(f"AI tariff wording used for search: {wording}")
                    except Exception as e:
                        st.caption(f"AI wording unavailable, using your text only ({e})")
                hits = search(ch, f"{active_q}. {wording}", max(top_k, 3))
            except Exception as e:
                err = str(e)
            l2_ms = (time.perf_counter() - t1) * 1000

        st.session_state["last_eval"] = {"q": active_q, "d": d, "hits": hits, "l1_ms": l1_ms, "l2_ms": l2_ms}

        status = d["status"]
        conf = float(d.get("confidence") or 0.0)
        ch = d["chapter"][2:4] if d.get("chapter") else None

        status_meta = {
            "ROUTE": ("✔ CLASSIFIED", "#01411C", "#DCFCE7"),
            "MANUAL_REVIEW": ("⚠ MANUAL REVIEW", "#B45309", "#FEF3C7"),
            "NOT_IN_CATEGORY": ("⛔ OUT OF SCOPE", "#B4472E", "#FEE2E2"),
        }
        s_label, s_col, s_bg = status_meta.get(status, ("• UNKNOWN", "#475569", "#F1F5F9"))
        ch_text = f"Chapter {ch} — {CHAPTERS[ch][0]}" if ch else "No Chapter Assigned"

        if status != "ROUTE" or not hits:
            advisory_text, engine_label = format_grounded_advisory(active_q, d, hits, llm_api_key, llm_base_url, llm_model)
            render_html(
                f'<div class="verdict-card" style="--c:{s_col}">'
                f'<div class="vc-top"><span class="status-pill" style="--c:{s_col};--bg:{s_bg}">{s_label}</span>'
                f'<div class="meta-group"><span class="meta-tag">{esc(ch_text)}</span><span class="meta-tag">Confidence: {conf:.1%}</span></div></div>'
                f'<div class="advisory-box"><div class="adv-head"><span>Review Notice</span><span>{esc(engine_label)}</span></div>'
                f'<div>{esc(advisory_text)}</div></div></div>'
            )
            if err:
                st.error(f"RAG Lookup Error: {err}")
        else:
            reason = review_reason(hits)
            if reason:
                s_label, s_col, s_bg = "⚠ MANUAL REVIEW", "#B45309", "#FEF3C7"
                st.warning(f"Manual review required: {reason}.")
            st.markdown("**Top 3 suggestions** (match score = wording similarity, not the chance of being correct)")
            st.dataframe(pd.DataFrame([{"PCT code": h["PCT code"], "Match score": round(h["Similarity"], 2),
                                        "Duty": h["Duty"], "FBR page": h["Page"], "Tariff text": h["Clause"]}
                                       for h in hits[:3]]), hide_index=True)
            pick = st.radio("Agent's choice", range(len(hits[:3])), horizontal=True,
                            format_func=lambda i: hits[i]["PCT code"], key=f"pick_{active_q}")
            top = hits[pick]
            advisory_text, engine_label = format_grounded_advisory(active_q, d, [top], llm_api_key, llm_base_url, llm_model)
            render_html(
                f'<div class="verdict-card" style="--c:{s_col}">'
                f'<div class="vc-top"><span class="status-pill" style="--c:{s_col};--bg:{s_bg}">{s_label}</span>'
                f'<div class="meta-group"><span class="meta-tag">{esc(ch_text)}</span>'
                f'<span class="meta-tag">Confidence: {conf:.1%}</span>'
                f'<span class="meta-tag">FBR Page {esc(top["Page"])}</span></div></div>'
                f'<div class="vc-main">'
                f'<div class="pct-hero-box"><div class="pct-lbl">Selected PCT Code (verify)</div><div class="pct-val">{esc(top["PCT code"])}</div>'
                f'<span class="duty-tag">{esc(top["Duty"])}</span></div>'
                f'<div><div style="font-size:0.74rem;font-weight:800;color:#64748B;text-transform:uppercase;margin-bottom:5px">Official FBR Tariff Clause (Similarity {top["Similarity"]:.3f})</div>'
                f'<div class="clause-clean">{esc(top["Clause"])}</div></div></div>'
                f'<div class="advisory-box"><div class="adv-head"><span>Customs Clearance Summary</span><span>{esc(engine_label)}</span></div>'
                f'<div>{esc(advisory_text)}</div></div></div>'
            )

            if cif_pkr > 0 and top["DutyNum"] is not None:
                cd_amt = cif_pkr * (top["DutyNum"] / 100.0)
                gst_amt = (cif_pkr + cd_amt) * 0.18
                wht_amt = (cif_pkr + cd_amt + gst_amt) * 0.055
                tot_tax = cd_amt + gst_amt + wht_amt
                render_html(
                    f'<div class="kpi-grid">'
                    f'<div class="kpi" style="--c:#01411C"><div class="kpi-l">Customs Duty ({top["DutyNum"]}%)</div><div class="kpi-v">PKR {cd_amt:,.0f}</div><div class="kpi-s">CIF: PKR {cif_pkr:,.0f}</div></div>'
                    f'<div class="kpi" style="--c:#0284C7"><div class="kpi-l">Sales Tax (18% GST)</div><div class="kpi-v">PKR {gst_amt:,.0f}</div><div class="kpi-s">Standard import GST</div></div>'
                    f'<div class="kpi" style="--c:#B45309"><div class="kpi-l">Income Tax (5.5% WHT)</div><div class="kpi-v">PKR {wht_amt:,.0f}</div><div class="kpi-s">Commercial importer</div></div>'
                    f'<div class="kpi" style="--c:#0F172A"><div class="kpi-l">Total Duties &amp; Taxes</div><div class="kpi-v">PKR {tot_tax:,.0f}</div><div class="kpi-s">Landed: PKR {cif_pkr + tot_tax:,.0f}</div></div>'
                    f'</div>'
                )


# ==============================================================================
# TAB 2: DEDICATED PROFESSIONAL CUSTOMS AI ADVISOR (CHAT)
# ==============================================================================
with tab2:
    ev = st.session_state.get("last_eval")
    if not ev:
        ev = {"q": "General customs questions", "d": {"status": "NO_ITEM"}, "hits": []}
    if ev:
        q_ctx, d_ctx, h_ctx = ev["q"], ev["d"], ev["hits"]
        top_pct = h_ctx[0]["PCT code"] if h_ctx else "None"
        render_html(
            f'<div class="topbar" style="background:#F8FAFC">'
            f'<div><div style="font-size:0.72rem;font-weight:800;color:#64748B;text-transform:uppercase">Active Consignment Context</div>'
            f'<div style="font-weight:800;color:#0F172A;font-size:0.95rem">{esc(q_ctx)}</div></div>'
            f'<div class="brand-right"><span class="nav-pill">Status: {esc(d_ctx["status"])}</span>'
            f'<span class="team-pill">Top PCT: {esc(top_pct)}</span></div></div>'
        )

        st.caption("Quick Consultation Prompts:")
        qp1, qp2, qp3, qp4 = st.columns(4)
        quick_prompt = None
        if qp1.button("💰 Breakdown Import Taxes", use_container_width=True):
            quick_prompt = "What is the Customs Duty and total import tax structure for this item?"
        if qp2.button("📄 Required WeBOC Documents", use_container_width=True):
            quick_prompt = "What clearance documents are required on WeBOC / PSW for this PCT code?"
        if qp3.button("⚖️ Compare Candidate Codes", use_container_width=True):
            quick_prompt = "Why did the top PCT code win over the alternative matches in this chapter?"
        if qp4.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

        if not st.session_state["chat_history"]:
            with st.chat_message("assistant"):
                st.write(
                    f"Hello! I am your grounded **FBR Pakistan Customs Advisor**. I have loaded the verified classification data for "
                    f"**{q_ctx}** (Top PCT: **{top_pct}**). Ask me about duties, taxes, alternative subheadings, or WeBOC clearance requirements."
                )

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        typed_prompt = st.chat_input("Ask a follow-up question about this PCT classification...")
        final_prompt = quick_prompt or typed_prompt
        if final_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": final_prompt})
            reply = answer_grounded_chat(final_prompt, q_ctx, d_ctx, h_ctx, llm_api_key, llm_base_url, llm_model)
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})
            st.rerun()

# ==============================================================================
# TAB 3: ML DIAGNOSTICS & GLOBAL RAG ABLATION (TECHNICAL PROOF TAB)
# ==============================================================================
with tab3:
    st.subheader("1. Classifier Diagnostics")
    ev = st.session_state.get("last_eval")
    if not ev:
        render_html(pipeline_html(None))
        st.caption("Classify an item in Tab 1 to inspect live Layer-1 probabilities, SVM hyperplane margin, and latency.")
    else:
        d_ev = ev["d"]
        conf_ev = float(d_ev.get("confidence") or 0.0)
        marg_ev = float(d_ev.get("margin") or 0.0)
        render_html(pipeline_html(d_ev, ev["l1_ms"], ev["l2_ms"]))
        render_html(
            f'<div class="kpi-grid">'
            f'<div class="kpi" style="--c:#01411C"><div class="kpi-l">Routing Status</div><div class="kpi-v">{d_ev["status"]}</div><div class="kpi-s">{esc(d_ev.get("reason", ""))}</div></div>'
            f'<div class="kpi" style="--c:#0284C7"><div class="kpi-l">Calibrated Confidence</div><div class="kpi-v">{conf_ev:.1%}</div><div class="kpi-s">Active threshold: {threshold:.0%}</div></div>'
            f'<div class="kpi" style="--c:#B45309"><div class="kpi-l">LinearSVC Margin</div><div class="kpi-v">{marg_ev:+.2f}</div><div class="kpi-s">Hyperplane boundary: 0.00</div></div>'
            f'<div class="kpi" style="--c:#334155"><div class="kpi-l">Inference Latency</div><div class="kpi-v">{ev["l1_ms"]:.1f} ms</div><div class="kpi-s">RAG: {ev["l2_ms"] or 0:.0f} ms</div></div>'
            f'</div>'
        )

    st.divider()
    st.subheader("2. Global Unconstrained RAG vs. Chapter-Filtered Comparison")
    st.write("Compare standard multi-chapter vector search (which suffers from cross-chapter semantic pollution) against our Layer-1 Chapter Search.")

    c_p1, c_p2 = st.columns([1, 1])
    with c_p1:
        probe = st.selectbox("Select ambiguous multi-chapter probe", PROBES)
    with c_p2:
        custom_ab = st.text_input("Or enter custom ambiguous query", placeholder="e.g., stainless steel car bumper").strip()

    b1, b2, _ = st.columns([1.2, 1, 2])
    run_one = b1.button("⚖️ Compare Side-by-Side", type="primary")
    run_all = b2.button("Run All 5 Probes")

    if run_one or run_all:
        queries_to_run = PROBES if run_all else [custom_ab or probe]
        summary_rows = []
        last_detail = None

        for q in queries_to_run:
            d = route_query(model, q, conf_threshold=threshold)
            everything = search_all(q)
            ch = d["chapter"][2:4] if d["status"] == "ROUTE" else None
            locked = search(ch, q, 4) if ch else []
            leak_g = 100.0 * sum(h["Chapter"] != ch for h in everything) / max(len(everything), 1) if ch else None
            leak_l = 100.0 * sum(h["Chapter"] != ch for h in locked) / max(len(locked), 1) if ch else None

            summary_rows.append({
                "Ambiguous Query": q,
                "Classifier": d["status"],
                "Selected Chapter": f"Ch. {ch}" if ch else "-",
                "Unconstrained Leakage": f"{leak_g:.0f}%" if leak_g is not None else "-",
                "Filtered Leakage": f"{leak_l:.0f}%" if leak_l is not None else "-",
            })
            last_detail = (q, d, ch, everything, locked, leak_g, leak_l)

        if not run_all and last_detail:
            q, d, ch, everything, locked, leak_g, leak_l = last_detail
            col_l, col_r = st.columns(2)
            with col_l:
                g_items = "".join(
                    f'<div class="hit-item">{ch_badge(h["Chapter"])} <b>{esc(h["PCT code"])}</b> '
                    f'<span style="color:#64748B">(sim {h["Similarity"]:.2f})</span><br>{esc(h["Clause"][:125])}...</div>'
                    for h in everything
                )
                leak_str = f"{leak_g:.0f}%" if leak_g is not None else f"{len({h['Chapter'] for h in everything})} ch."
                render_html(
                    f'<div class="ab-card" style="--c:#B4472E"><div style="display:flex;justify-content:space-between;margin-bottom:8px">'
                    f'<div><b>❌ Standard Global RAG</b><div style="font-size:0.78rem;color:#64748B">All 6 chapters mixed</div></div>'
                    f'<div style="font-family:monospace;font-size:1.5rem;font-weight:800;color:#B4472E">{leak_str}</div>'
                    f'</div>{g_items}</div>'
                )

            with col_r:
                if ch:
                    l_items = "".join(
                        f'<div class="hit-item">{ch_badge(h["Chapter"])} <b>{esc(h["PCT code"])}</b> '
                        f'<span style="color:#64748B">(sim {h["Similarity"]:.2f})</span><br>{esc(h["Clause"][:125])}...</div>'
                        for h in locked
                    )
                    render_html(
                        f'<div class="ab-card" style="--c:#01411C"><div style="display:flex;justify-content:space-between;margin-bottom:8px">'
                        f'<div><b>✅ Chapter-Filtered Search</b><div style="font-size:0.78rem;color:#64748B">Only Chapter {esc(ch)}</div></div>'
                        f'<div style="font-family:monospace;font-size:1.5rem;font-weight:800;color:#01411C">{leak_l:.0f}%</div>'
                        f'</div>{l_items}</div>'
                    )
                else:
                    st.warning(f"Stopped by classifier (`{d['status']}`): {d.get('reason', '')}")

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: BATCH PORT MANIFEST
# ==============================================================================
with tab4:
    st.subheader("Bulk Commercial Invoice Manifest Clearance")
    upload = st.file_uploader("Upload CSV with a 'text' column (or leave blank to run the built-in Karachi Port manifest)", type="csv")
    try:
        frame = pd.read_csv(upload) if upload else pd.DataFrame({"text": MANIFEST})
        lines = [t.strip() for t in frame["text"].dropna().astype(str) if t.strip()][:MAX_BATCH_ROWS]
    except Exception as e:
        lines = []
        st.error(f"Could not read the 'text' column: {e}")

    st.caption(f"{len(lines)} commercial invoice lines ready (max {MAX_BATCH_ROWS})")
    if st.button("📦 Clear Entire Manifest", type="primary", disabled=not lines):
        t_b = time.perf_counter()
        with st.spinner("Classifying invoice lines..."):
            out_df = classify_batch(lines, threshold)
        st.session_state["t4_res"] = {"df": out_df, "secs": time.perf_counter() - t_b}

    b_res = st.session_state.get("t4_res")
    if b_res is not None:
        out = b_res["df"]
        counts = out["Status"].value_counts()
        render_html(
            f'<div class="kpi-grid">'
            f'<div class="kpi" style="--c:#0284C7"><div class="kpi-l">Total Lines</div><div class="kpi-v">{len(out)}</div><div class="kpi-s">Cleared in {b_res["secs"]:.2f} s</div></div>'
            f'<div class="kpi" style="--c:#01411C"><div class="kpi-l">Code Suggested</div><div class="kpi-v">{int(counts.get("ROUTE", 0))}</div><div class="kpi-s">See Check column</div></div>'
            f'<div class="kpi" style="--c:#B45309"><div class="kpi-l">Manual Review</div><div class="kpi-v">{int(counts.get("MANUAL_REVIEW", 0))}</div><div class="kpi-s">Flagged for officer</div></div>'
            f'<div class="kpi" style="--c:#B4472E"><div class="kpi-l">Not Covered</div><div class="kpi-v">{int(counts.get("NOT_IN_CATEGORY", 0))}</div><div class="kpi-s">Outside the 6 chapters</div></div>'
            f'</div>'
        )
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download Cleared Customs Manifest (CSV)",
            out.to_csv(index=False).encode("utf-8"),
            "classified_pct_manifest.csv",
            "text/csv",
        )