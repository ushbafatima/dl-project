"""cusp or core? a live demo of the trained model.

    streamlit run app/app.py

every change reruns the real 3-seed network on the chosen galaxy (app/core.py); the plots are drawn from its
posterior draws. only the mcmc, gp and literature columns for sparc galaxies are precomputed (minutes per
galaxy), and they are labelled so.
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402
import figures  # noqa: E402
import views3d  # noqa: E402
from cuspcore.constants import CORE_MAX_SLOPE, CUSP_MIN_SLOPE  # noqa: E402
from cuspcore.simulator.families import Family  # noqa: E402

st.set_page_config(page_title="Cusp or core? Live inference", layout="wide")
FONTS = core.ROOT / "assets" / "fonts"


def css() -> str:
    faces = "".join(
        f"@font-face {{font-family:'Space Grotesk';font-weight:{w};src:url(data:font/ttf;base64,"
        f"{base64.b64encode((FONTS / f'SpaceGrotesk-{n}.ttf').read_bytes()).decode()}) format('truetype');}}"
        for n, w in (("Regular", 400), ("Medium", 500), ("Bold", 700)))
    return faces + """
    html, body, [class*="css"], .stMarkdown, .stText, button, input, select, label {font-family:'Space Grotesk',sans-serif !important;}
    h1, h2, h3 {font-family:'Space Grotesk',sans-serif !important; letter-spacing:-0.01em;}
    .block-container {padding-top:1.6rem; max-width:1300px;}
    /* palette only: carbon #23201B, violet #3F2646, blue #34369B, lavender #7C67A0, sage #C8C693 */
    .hero h1 {font-size:2.5rem; font-weight:700; margin:0; color:#C8C693;}
    .hero p {color:rgba(200,198,147,0.75); font-size:1.05rem; margin:0.3rem 0 1rem 0;}
    /* every card has the same height and three fixed rows (label, value, note), so the rows line up across cards */
    .card {background:#3F2646; border:1px solid rgba(124,103,160,0.35); border-radius:14px; padding:0.9rem 1.1rem; height:7rem;
           box-sizing:border-box; display:flex; flex-direction:column;}
    .card .k {color:rgba(200,198,147,0.6); font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; line-height:1rem;}
    .card .v {color:#C8C693; font-size:1.55rem; font-weight:600; line-height:2.4rem; height:2.4rem; margin-top:0.35rem;
              display:flex; align-items:center; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .card .s {color:rgba(200,198,147,0.6); font-size:0.8rem; line-height:1.1rem; margin-top:auto;
              white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
    .badge {display:inline-block; padding:0.1rem 0.85rem; border-radius:999px; font-weight:700; font-size:1.1rem; line-height:1.6rem;}
    .core {background:#34369B; color:#C8C693;} .cusp {background:#7C67A0; color:#23201B;}
    .undecided, .none {background:transparent; color:#C8C693; box-shadow:inset 0 0 0 1px rgba(200,198,147,0.6);}
    .live {color:#7C67A0; font-size:0.85rem;}
    .pre {color:rgba(200,198,147,0.6); font-size:0.8rem;}
    """


st.markdown(f"<style>{css()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="loading the 3 trained networks")
def models():
    return core.load_ensemble()


@st.cache_data(show_spinner=False)
def sparc_list() -> list[str]:
    return core.sparc_names()


def galaxy(source: str, name: str, family: Family, seed: int):
    return core.sparc_galaxy(name) if source == "sparc" else core.simulated_galaxy(family, seed)


@st.cache_data(show_spinner=False, max_entries=64)
def run(source: str, name: str, family: Family, seed: int, r_min: float, with_fits: bool):
    """the live computation: galaxy, network posterior, summaries, formula fits. cached per setting."""
    data, info = galaxy(source, name, family, seed)
    if r_min > 0:
        data = core.drop_inner(data, r_min)
    t0 = time.perf_counter()
    samples = core.infer(models(), data)
    summary = core.summarize(samples, data)
    t_net = time.perf_counter() - t0
    fits = core.formula_fits(data) if with_fits else None
    return info, summary, fits, t_net, int(data["n_points"][0])


def card(label: str, value: str, sub: str = "") -> str:
    return f"<div class='card'><div class='k'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


def badge(call: str) -> str:
    return f"<span class='badge {call}'>{call}</span>"


# sidebar: what to look at
with st.sidebar:
    st.markdown("### Choose a galaxy")
    source = st.radio("source", ["Real galaxy (SPARC)", "Simulated galaxy (true answer known)"], label_visibility="collapsed")
    source = "sparc" if source.startswith("Real") else "sim"
    names = sparc_list()
    name, family, seed = "DDO154", Family.NFW, 1
    if source == "sparc":
        name = st.selectbox("SPARC galaxy", names, index=names.index("DDO154"))
    else:
        family = st.selectbox("halo type", list(core.FAMILY_NAMES), format_func=lambda f: core.FAMILY_NAMES[f], index=1)
        if "seed" not in st.session_state:
            st.session_state.seed = 1
        if st.button("new random galaxy of this type", width="stretch"):
            st.session_state.seed += 1
        seed = st.session_state.seed
        st.caption(f"galaxy number {seed}, drawn from our simulator")
    st.markdown("### Experiments")
    r_min = st.slider("hide the data inside this radius (kpc)", 0.0, 3.0, 0.0, 0.1,
                      help="removes the innermost points and reruns the model: watch the answer become uncertain")
    with_fits = st.checkbox("compare with NFW and Burkert fits", value=True,
                            help="the quick fits many papers quote, each assuming one halo shape")
    st.markdown("---")
    st.caption("Model: transformer encoder + flow matching, trained on 500,000 simulated galaxies, 3 seeds pooled. "
               "Every change runs it live on this machine.")

st.markdown("<div class='hero'><h1>Cusp or core?</h1><p>Live inference of a galaxy's dark matter profile from its "
            "rotation curve, with honest uncertainty.</p></div>", unsafe_allow_html=True)

with st.spinner("running the trained networks on this galaxy..."):
    info, s, fits, t_net, n_used = run(source, name, family, seed, r_min, with_fits)

lo, med, hi = (float(x) for x in np.quantile(s["slopes"], [0.16, 0.5, 0.84]))
cols = st.columns(5)
cols[0].markdown(card("answer", badge(s["call"]), "needs 95% to decide"), unsafe_allow_html=True)
cols[1].markdown(card("P(core)", f"{s['p_core']:.2f}", f"slope below {CORE_MAX_SLOPE} at 0.5 kpc"), unsafe_allow_html=True)
cols[2].markdown(card("P(cusp)", f"{s['p_cusp']:.2f}", f"slope above {CUSP_MIN_SLOPE} at 0.5 kpc"), unsafe_allow_html=True)
cols[3].markdown(card("slope at 0.5 kpc", f"{med:.2f}", f"68% range {lo:.2f} to {hi:.2f}"), unsafe_allow_html=True)
truth = f"true slope {s['truth']['slope_05']:.2f}" if "truth" in s else f"{n_used} data points used"
cols[4].markdown(card("galaxy", info["name"].replace("simulated ", "sim: ")[:26], truth), unsafe_allow_html=True)
st.markdown(f"<p class='live'>computed live: 1002 posterior draws from the 3 trained networks in {t_net:.1f} s, "
            f"{n_used} data points</p>", unsafe_allow_html=True)

left, right = st.columns(2)
figures.show(left, figures.rotation_curve(s))
figures.show(right, figures.slope_distribution(s, fits))
figures.show(left, figures.density_profile(s))
figures.show(right, figures.slope_profile(s))

st.markdown("### In 3D")
tab_halo, tab_post = st.tabs(["the halo", "why is it uncertain?"])
with tab_halo:
    st.plotly_chart(views3d.halo_figure(s), width="stretch")
    st.caption("Each point is placed so the point density follows the dark matter density the model inferred: "
               "a cusp crowds points into the centre, a core spreads them out. The disk marks the observed radii "
               "(hover for the model's rotation speed). Drag to rotate, scroll to zoom"
               + ("; click 'true halo' in the legend to compare with the truth." if "truth" in s else "."))
with tab_post:
    st.plotly_chart(views3d.posterior_figure(s), width="stretch")
    st.caption("All 1002 posterior draws. Heavier stars (higher M/L) leave less room for dark matter in the "
               "centre, so slope and M/L trade off: the cloud is stretched, and that stretch is the uncertainty.")

if fits:
    st.markdown("### The same galaxy, fitted with one assumed shape")
    fcols = st.columns(3)
    fcols[0].markdown(card("network (no shape assumed)", badge(s["call"]), f"P(core) {s['p_core']:.2f}, P(cusp) {s['p_cusp']:.2f}"), unsafe_allow_html=True)
    for col, key, label in ((fcols[1], "nfw", "NFW fit (assumes a cusp)"), (fcols[2], "burkert", "Burkert fit (assumes a core)")):
        f = fits[key]
        col.markdown(card(label, badge(f["call"]), f"P(core) {f['p_core']:.2f}, P(cusp) {f['p_cusp']:.2f}, "
                          f"reduced chi2 {f['chi2_red']:.1f}"), unsafe_allow_html=True)
    st.caption("Both fits are run live on the points shown (least squares, Laplace errors). Each tends to return the "
               "shape it assumes, often confidently: that is the overconfidence the paper measures.")

if source == "sparc":
    pre = core.precomputed_sparc(name)
    st.markdown("### What else is known about this galaxy")
    st.markdown("<p class='pre'>precomputed in the paper's runs (full MCMC takes minutes per galaxy, too slow to run live)</p>",
                unsafe_allow_html=True)
    pcols = st.columns(5)
    for col, key, label in zip(pcols, ("mcmc_nfw", "mcmc_burkert", "mcmc_gnfw", "mcmc_gp"),
                               ("MCMC NFW", "MCMC Burkert", "MCMC free slope", "Gaussian process")):
        if key in pre:
            col.markdown(card(label, badge(pre[key])), unsafe_allow_html=True)
    if "hayashi_slope" in pre:
        hs = pre["hayashi_slope"]
        call = "core" if hs < CORE_MAX_SLOPE else ("cusp" if hs > CUSP_MIN_SLOPE else "undecided")
        pcols[4].markdown(card("Hayashi et al. 2026", f"{hs:.2f}", f"their slope at 0.5 kpc ({call})"), unsafe_allow_html=True)
    notes = []
    if pre.get("flagged"):
        notes.append("This galaxy is **flagged**: its curve is outside what the model was trained on, or the model cannot "
                     "reproduce it. Treat the answer with care.")
    if "constrained" in pre:
        notes.append("The data **constrain** the slope here (posterior much narrower than the prior)." if pre["constrained"]
                     else "The data do **not** constrain the slope much here: the answer leans on the prior.")
    for n in notes:
        st.markdown(n)

with st.expander("What am I looking at?"):
    st.markdown(
        "- **Rotation curve:** how fast gas orbits at each radius (dots with error bars), the parts explained by stars "
        "and gas (dashed), and the curves the model finds possible (bands).\n"
        "- **Core or cusp:** the model's probability for the dark matter density slope at 0.5 kpc. Below 0.5 is a core "
        "(flat centre), above 0.8 a cusp (rising centre). It only calls one when it is 95% sure.\n"
        "- **Density profile:** the inferred dark matter density at every radius, with 68% and 95% bands. The shaded "
        "strip marks radii with data; outside it the model extrapolates and the band widens.\n"
        "- **How steep is the halo:** the same profile as a slope at every radius.\n"
        "- **Try:** pick a simulated cusp, then slide 'hide the data inside' up to 1 kpc and watch the answer become "
        "undecided: without inner data nobody can tell. Then compare with the NFW and Burkert fits.")
with st.expander("Limits of this model"):
    st.markdown(
        "- It assumes gas moves on circular orbits. With strong non-circular motions it becomes overconfident, and its "
        "warning flag does not catch that; all of its confident SPARC core calls depend on this assumption.\n"
        "- It reports the slope at 0.5 kpc; for halo shapes it never saw, the rest of the profile is less reliable.\n"
        "- Real galaxies are a consistency check, not ground truth.")
