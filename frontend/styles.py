"""Futuristic Dark-Navy & Glowing-Cyan Industrial AI Theme, Glassmorphism CSS, and Digital Twin SVGs."""

from __future__ import annotations

import streamlit as st

FUTURISTIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Orbitron:wght@500;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg-deep: #040814;
    --bg-navy: #0a1428;
    --card-bg: rgba(10, 22, 48, 0.72);
    --cyan: #00f0ff;
    --electric-blue: #2563eb;
    --text-primary: #e6f1ff;
    --text-muted: #8aa4c8;
    --healthy: #10b981;
    --warning: #f59e0b;
    --critical: #ef4444;
}

.stApp {
    background: radial-gradient(circle at 15% 15%, #0d1f45 0%, #050a18 48%, #02050d 100%);
    color: var(--text-primary);
    font-family: 'Inter', sans-serif;
}

/* Subtle animated AI grid & circuit overlay */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
        radial-gradient(circle at 85% 20%, rgba(37, 99, 235, 0.14) 0%, transparent 45%),
        radial-gradient(circle at 12% 80%, rgba(0, 240, 255, 0.09) 0%, transparent 40%),
        linear-gradient(rgba(0, 240, 255, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 240, 255, 0.035) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 46px 46px, 46px 46px;
    pointer-events: none;
    z-index: 0;
}

/* AI circuit pulse bar */
.ai-pulse-line {
    height: 2px;
    width: 100%;
    background: linear-gradient(90deg, transparent, #2563eb, #00f0ff, #2563eb, transparent);
    background-size: 200% 100%;
    animation: circuitFlow 4s linear infinite;
    margin: 0.4rem 0 0.9rem 0;
    border-radius: 2px;
}

@keyframes circuitFlow {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

header[data-testid="stHeader"] {
    background: rgba(4, 8, 20, 0.88) !important;
    border-bottom: 1px solid rgba(0, 240, 255, 0.16);
}

div[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    padding-top: 1.5rem !important;
    padding-left: 1.8rem !important;
    padding-right: 1.8rem !important;
}

/* Ensure crisp light text on dark glassmorphic inputs, labels, and sidebar controls */
label, .stMarkdown, .stText, p, span, div[data-testid="stWidgetLabel"] p {
    color: var(--text-primary);
}

div[data-testid="stSidebar"] label p {
    color: #e2e8f0 !important;
    font-weight: 500;
}

div[data-testid="stForm"] {
    background: rgba(10, 22, 48, 0.65);
    border: 1px solid rgba(0, 240, 255, 0.22);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
}

.stButton > button, div[data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #0ea5e9 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(0, 240, 255, 0.45) !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover, .stDownloadButton > button:hover {
    border-color: #00f0ff !important;
    box-shadow: 0 0 14px rgba(0, 240, 255, 0.35) !important;
}

h1, h2, h3, .orbitron-title {
    font-family: 'Orbitron', 'Inter', sans-serif !important;
    letter-spacing: 0.03em;
    color: #f0f9ff !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #060d20 0%, #091530 100%) !important;
    border-right: 1px solid rgba(0, 240, 255, 0.18);
}

.glass-card {
    background: var(--card-bg);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(0, 240, 255, 0.22);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45), inset 0 0 18px rgba(0, 240, 255, 0.05);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    margin-bottom: 0.9rem;
}

.glass-card:hover {
    border-color: rgba(0, 240, 255, 0.55);
    box-shadow: 0 10px 36px rgba(0, 240, 255, 0.14);
}

.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.25rem;
}

.kpi-value {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(1.15rem, 1.8vw, 1.75rem);
    font-weight: 700;
    color: #ffffff;
    line-height: 1.2;
    white-space: nowrap;
}

.kpi-sub {
    font-size: 0.78rem;
    color: var(--cyan);
    margin-top: 0.3rem;
}

.badge-healthy {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.5);
}

.badge-warning {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.55);
}

.badge-critical {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    background: rgba(239, 68, 68, 0.2);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.65);
    animation: pulseGlow 1.8s infinite;
}

.badge-sim {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    background: rgba(56, 189, 248, 0.14);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.45);
}

@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 6px rgba(239, 68, 68, 0.4); }
    50% { box-shadow: 0 0 16px rgba(239, 68, 68, 0.85); }
}

@keyframes spinSlow {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.turbine-spin {
    transform-origin: 180px 130px;
    animation: spinSlow 14s linear infinite;
}

@keyframes nodePulse {
    0%, 100% { opacity: 0.45; }
    50% { opacity: 1; }
}

.neural-node {
    animation: nodePulse 2.8s ease-in-out infinite;
}
</style>
"""


def inject_theme() -> None:
    """Inject futuristic industrial AI theme CSS into Streamlit page."""
    st.markdown(FUTURISTIC_CSS, unsafe_allow_html=True)


def status_badge(status_str: str) -> str:
    """Return HTML badge for Healthy / Warning / Critical status."""
    s = status_str.strip().lower()
    if s == "critical":
        return '<span class="badge-critical">CRITICAL</span>'
    if s == "warning":
        return '<span class="badge-warning">WARNING</span>'
    return '<span class="badge-healthy">HEALTHY</span>'


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#00f0ff") -> None:
    """Render a glassmorphism KPI card."""
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{accent};">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _compact_html(raw: str) -> str:
    """Strip leading indentation and blank lines so Markdown never treats HTML/SVG as code blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def render_digital_twin_svg(machine_id: str = "AI-TWIN-01", health_status: str = "Healthy") -> str:
    """Return futuristic 3D-inspired Digital Twin turbine/motor SVG illustration."""
    color_map = {"Healthy": "#00f0ff", "Warning": "#fbbf24", "Critical": "#f87171"}
    ring_color = color_map.get(health_status, "#00f0ff")
    return _compact_html(
        f"""
    <div class="glass-card" style="text-align:center; padding:1rem;">
      <svg viewBox="0 0 540 260" width="100%" height="230" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="coreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="{ring_color}" stop-opacity="0.45"/>
            <stop offset="100%" stop-color="#050a18" stop-opacity="0"/>
          </radialGradient>
          <linearGradient id="pipeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#1e3a8a"/>
            <stop offset="50%" stop-color="{ring_color}"/>
            <stop offset="100%" stop-color="#1e3a8a"/>
          </linearGradient>
        </defs>
        <g stroke="rgba(0,240,255,0.22)" stroke-width="1">
          <line x1="35" y1="45" x2="115" y2="95"/>
          <line x1="35" y1="190" x2="115" y2="155"/>
          <line x1="425" y1="60" x2="500" y2="45"/>
          <line x1="425" y1="185" x2="500" y2="210"/>
          <line x1="180" y1="130" x2="340" y2="130" stroke="url(#pipeGrad)" stroke-width="3"/>
        </g>
        <g fill="#00f0ff">
          <circle cx="35" cy="45" r="4"/><circle cx="35" cy="190" r="4"/>
          <circle cx="500" cy="45" r="4"/><circle cx="500" cy="210" r="4"/>
        </g>
        <circle cx="180" cy="130" r="88" fill="url(#coreGlow)"/>
        <circle cx="180" cy="130" r="72" fill="none" stroke="{ring_color}" stroke-width="2.2" stroke-dasharray="10 6"/>
        <circle cx="180" cy="130" r="52" fill="rgba(10,25,55,0.85)" stroke="#38bdf8" stroke-width="1.5"/>
        <g class="turbine-spin" stroke="{ring_color}" stroke-width="2.5" fill="rgba(0,240,255,0.14)">
          <polygon points="180,82 192,118 168,118"/>
          <polygon points="180,178 192,142 168,142"/>
          <polygon points="132,130 168,118 168,142"/>
          <polygon points="228,130 192,118 192,142"/>
        </g>
        <circle cx="180" cy="130" r="14" fill="#091530" stroke="{ring_color}" stroke-width="2.5"/>
        <rect x="275" y="88" width="140" height="84" rx="10" fill="rgba(15,35,75,0.8)" stroke="{ring_color}" stroke-width="2"/>
        <line x1="295" y1="88" x2="295" y2="172" stroke="rgba(0,240,255,0.35)" stroke-width="2"/>
        <line x1="320" y1="88" x2="320" y2="172" stroke="rgba(0,240,255,0.35)" stroke-width="2"/>
        <line x1="345" y1="88" x2="345" y2="172" stroke="rgba(0,240,255,0.35)" stroke-width="2"/>
        <line x1="370" y1="88" x2="370" y2="172" stroke="rgba(0,240,255,0.35)" stroke-width="2"/>
        <line x1="395" y1="88" x2="395" y2="172" stroke="rgba(0,240,255,0.35)" stroke-width="2"/>
        <text x="275" y="68" fill="#8aa4c8" font-family="JetBrains Mono, monospace" font-size="11">DIGITAL TWIN NODE: {machine_id}</text>
        <text x="275" y="198" fill="{ring_color}" font-family="Orbitron, sans-serif" font-size="13">STATUS: {health_status.upper()}</text>
        <text x="22" y="242" fill="#64748b" font-family="JetBrains Mono, monospace" font-size="10">AI NEURAL MONITOR // SHAP EXPLAINABILITY // ISOLATION FOREST</text>
      </svg>
    </div>
    """
    )


def render_factory_illustration_svg() -> str:
    """Return futuristic 3D industrial factory + neural network SVG for landing page."""
    return _compact_html(
        """
    <div class="glass-card" style="padding:0.95rem 1.1rem;">
      <svg viewBox="0 0 640 285" width="100%" height="245" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="bgSky" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#07122b"/>
            <stop offset="100%" stop-color="#030816"/>
          </linearGradient>
          <linearGradient id="isoTop" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stop-color="#1e3a8a" stop-opacity="0.75"/>
            <stop offset="100%" stop-color="#0f294d" stop-opacity="0.9"/>
          </linearGradient>
          <linearGradient id="cyanBeam" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#2563eb" stop-opacity="0.2"/>
            <stop offset="50%" stop-color="#00f0ff" stop-opacity="0.95"/>
            <stop offset="100%" stop-color="#2563eb" stop-opacity="0.2"/>
          </linearGradient>
        </defs>
        <rect width="640" height="285" rx="12" fill="url(#bgSky)" stroke="rgba(0,240,255,0.2)"/>
        <g stroke="rgba(0,240,255,0.12)" stroke-width="1">
          <line x1="40" y1="225" x2="600" y2="225"/>
          <line x1="80" y1="245" x2="560" y2="245"/>
          <line x1="120" y1="265" x2="520" y2="265"/>
          <line x1="160" y1="210" x2="100" y2="275"/>
          <line x1="320" y1="210" x2="320" y2="275"/>
          <line x1="480" y1="210" x2="540" y2="275"/>
        </g>
        <g stroke="rgba(0,240,255,0.35)" stroke-width="1.3">
          <line x1="255" y1="52" x2="320" y2="38"/>
          <line x1="255" y1="52" x2="320" y2="74"/>
          <line x1="320" y1="38" x2="385" y2="52"/>
          <line x1="320" y1="74" x2="385" y2="52"/>
          <line x1="320" y1="74" x2="155" y2="138" stroke-dasharray="4 4"/>
          <line x1="320" y1="74" x2="485" y2="132" stroke-dasharray="4 4"/>
          <line x1="320" y1="74" x2="320" y2="142" stroke="url(#cyanBeam)" stroke-width="2"/>
        </g>
        <g class="neural-node" fill="#00f0ff">
          <circle cx="255" cy="52" r="5"/>
          <circle cx="320" cy="38" r="6"/>
          <circle cx="320" cy="74" r="6"/>
          <circle cx="385" cy="52" r="5"/>
        </g>
        <text x="234" y="22" fill="#00f0ff" font-family="Orbitron, sans-serif" font-size="10">AI PREDICTIVE NEURAL CORE</text>
        <polygon points="85,155 155,122 225,155 155,188" fill="url(#isoTop)" stroke="#38bdf8" stroke-width="1.5"/>
        <polygon points="85,155 155,188 155,228 85,195" fill="#0b1b3d" stroke="#2563eb" stroke-width="1.2"/>
        <polygon points="225,155 155,188 155,228 225,195" fill="#091532" stroke="#2563eb" stroke-width="1.2"/>
        <polyline points="155,155 138,118 168,95 184,110" fill="none" stroke="#00f0ff" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="138" cy="118" r="4" fill="#fbbf24"/>
        <circle cx="168" cy="95" r="4" fill="#00f0ff"/>
        <rect x="262" y="138" width="116" height="82" rx="10" fill="rgba(12,30,68,0.88)" stroke="#00f0ff" stroke-width="2"/>
        <circle cx="320" cy="179" r="28" fill="#071229" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6 4"/>
        <circle cx="320" cy="179" r="10" fill="#00f0ff" opacity="0.85"/>
        <text x="275" y="238" fill="#cbd5e1" font-family="JetBrains Mono, monospace" font-size="10">DIGITAL TWIN RIG</text>
        <polygon points="415,150 485,118 555,150 485,182" fill="url(#isoTop)" stroke="#38bdf8" stroke-width="1.5"/>
        <polygon points="415,150 485,182 485,228 415,196" fill="#0b1b3d" stroke="#2563eb" stroke-width="1.2"/>
        <polygon points="555,150 485,182 485,228 555,196" fill="#091532" stroke="#2563eb" stroke-width="1.2"/>
        <polyline points="435,204 450,204 458,190 468,214 476,198 485,204 535,204" fill="none" stroke="#10b981" stroke-width="2"/>
        <text x="96" y="255" fill="#7c95b6" font-family="JetBrains Mono, monospace" font-size="10">IOT SENSORS &amp; ROBOTICS</text>
        <text x="424" y="255" fill="#7c95b6" font-family="JetBrains Mono, monospace" font-size="10">TURBINES &amp; COMPRESSORS</text>
      </svg>
    </div>
    """
    )


def plotly_dark_layout(fig, title: str = "", height: int = 360):
    """Apply consistent dark-navy & cyan styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color="#f0f9ff", size=14)),
        paper_bgcolor="rgba(6, 13, 32, 0.35)",
        plot_bgcolor="rgba(9, 20, 44, 0.65)",
        font=dict(color="#e2e8f0", family="Inter, sans-serif"),
        height=height,
        margin=dict(l=48, r=24, t=50, b=44),
        xaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.12)",
            zerolinecolor="rgba(56,189,248,0.22)",
            tickfont=dict(color="#cbd5e1"),
            title=dict(font=dict(color="#cbd5e1")),
        ),
        yaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.12)",
            zerolinecolor="rgba(56,189,248,0.22)",
            tickfont=dict(color="#cbd5e1"),
            title=dict(font=dict(color="#cbd5e1")),
        ),
        legend=dict(
            bgcolor="rgba(10,22,48,0.75)",
            bordercolor="rgba(0,240,255,0.25)",
            borderwidth=1,
            font=dict(color="#e2e8f0"),
        ),
    )
    return fig
