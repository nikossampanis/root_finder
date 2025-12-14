
import streamlit as st
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# -----------------------------
# Helper: build function from user input
# -----------------------------
def build_function(expr_str):
    x = sp.Symbol("x")
    try:
        expr = sp.sympify(expr_str)
        f = sp.lambdify(x, expr, modules=["numpy"])
        return expr, f, None
    except Exception as e:
        return None, None, str(e)

# -----------------------------
# Bisection method (step-by-step)
# -----------------------------
def bisection_steps(f, a, b, max_iter=25, tol=1e-6):
    data = []
    try:
        fa = float(f(a))
        fb = float(f(b))
    except Exception:
        return [], "Η συνάρτηση δεν μπορεί να υπολογιστεί στα άκρα του διαστήματος."

    if np.isnan(fa) or np.isnan(fb) or np.isinf(fa) or np.isinf(fb):
        return [], "Η συνάρτηση δεν είναι καλά ορισμένη στα άκρα του διαστήματος."
    if fa * fb > 0:
        return [], "Η συνθήκη Bolzano f(a)·f(b) < 0 δεν ικανοποιείται στο επιλεγμένο διάστημα."

    for k in range(max_iter + 1):
        m = 0.5 * (a + b)
        fm = float(f(m))
        data.append(
            {
                "k": k,
                "a": a,
                "b": b,
                "m": m,
                "f(a)": fa,
                "f(b)": fb,
                "f(m)": fm,
            }
        )
        # Κριτήρια τερματισμού
        if abs(fm) < tol or abs(b - a) < tol:
            break
        # Επιλογή νέου διαστήματος με βάση Bolzano
        if fa * fm < 0:
            b = m
            fb = fm
        else:
            a = m
            fa = fm

    return data, None

# -----------------------------
# STREAMLIT APP (WOW MODE)
# -----------------------------
st.set_page_config(page_title="Root Finder PRO", page_icon="🎮", layout="wide")

# Custom CSS for WOW UI
st.markdown(
    """
    <style>
    .main {
        background: radial-gradient(circle at top left, #0f172a 0, #020617 45%, #020617 100%);
        color: #e5e7eb;
    }
    .root-header {
        background: linear-gradient(90deg, #0ea5e9, #22c55e, #a855f7);
        padding: 1.2rem 1.8rem;
        border-radius: 18px;
        box-shadow: 0 18px 35px rgba(0,0,0,0.45);
        color: white;
        margin-bottom: 1.5rem;
    }
    .root-header-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: 0.05em;
    }
    .root-header-subtitle {
        font-size: 0.95rem;
        opacity: 0.9;
    }
    .root-badge {
        font-size: 0.75rem;
        padding: 0.1rem 0.6rem;
        border-radius: 999px;
        background: rgba(15,23,42,0.7);
        border: 1px solid rgba(148,163,184,0.8);
        margin-right: 0.5rem;
    }
    .stTabs [role="tablist"] {
        border-bottom: 1px solid rgba(148,163,184,0.4);
    }
    .stTabs [role="tab"] {
        background: transparent;
        border-radius: 999px;
        padding: 0.35rem 0.9rem;
        margin-right: 0.4rem;
        border: 1px solid transparent;
        color: #e5e7eb;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0ea5e9, #22c55e);
        border-color: rgba(34,197,94,0.7);
        color: white !important;
    }
    .card {
        background: rgba(15,23,42,0.85);
        border-radius: 16px;
        padding: 1rem 1.3rem;
        border: 1px solid rgba(148,163,184,0.35);
        box-shadow: 0 16px 30px rgba(0,0,0,0.45);
        margin-bottom: 1rem;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 0.8rem;
        margin-top: 2.8rem;
    }
    .footer span {
        background: linear-gradient(90deg, #0ea5e9, #22c55e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Fancy header
st.markdown(
    """
    <div class="root-header">
        <div class="root-header-title">ROOT FINDER PRO 🎮</div>
        <div class="root-header-subtitle">
            Interactive Bisection Game with Bolzano Check, Live Graphs and Step-by-Step Root Approximation.
        </div>
        <div style="margin-top:0.5rem;">
            <span class="root-badge">Bisection Method</span>
            <span class="root-badge">Inquiry-based Learning</span>
            <span class="root-badge">Game-based Numerical Analysis</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs(["🎯 Bisection Game", "📈 Θεωρία", "ℹ️ Οδηγίες"])

with tabs[0]:
    # Sidebar controls for the game
    st.sidebar.header("🎮 Game Settings")

    default_expr = "x**3 - x - 1"
    expr_str = st.sidebar.text_input(
        "Συνάρτηση f(x):",
        value=default_expr,
        help="Γράψε μια έκφραση σε x, π.χ. x**3 - x - 1 ή sin(x) - x/3"
    )

    col_a, col_b = st.sidebar.columns(2)
    with col_a:
        a = st.number_input("a (αριστερό άκρο)", value=1.0)
    with col_b:
        b = st.number_input("b (δεξί άκρο)", value=2.0)

    max_iter = st.sidebar.slider("Μέγιστος αριθμός βημάτων", min_value=1, max_value=40, value=12)
    tol = st.sidebar.number_input("Ανοχή (tolerance)", value=1e-6, format="%.1e")

    st.sidebar.markdown("---")
    st.sidebar.caption("Developed by **Nikolaos Sampanis**")

    # Build function
    expr, f, err = build_function(expr_str)

    col_top_left, col_top_right = st.columns([1.5, 2])

    with col_top_left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Έλεγχος Bolzano</div>', unsafe_allow_html=True)

        if err is not None:
            st.error(f"Σφάλμα στη συνάρτηση: {err}")
            data = []
            error = "Σφάλμα ορισμού συνάρτησης."
        else:
            st.write("**Συμβολική μορφή f(x):** ", expr)
            try:
                fa = float(f(a))
                fb = float(f(b))
                product = fa * fb
            except Exception:
                fa = fb = product = None

            if fa is None or fb is None or np.isnan(product) or np.isinf(product):
                st.error("Δεν είναι δυνατός ο υπολογισμός f(a), f(b). Δοκίμασε άλλο διάστημα ή συνάρτηση.")
                data = []
                error = "Υπολογιστικό σφάλμα."
            else:
                st.write(f"f(a) = `{fa:.6f}`")
                st.write(f"f(b) = `{fb:.6f}`")
                st.write(f"f(a)·f(b) = `{product:.6f}`")
                if product < 0:
                    st.success("✅ Η συνθήκη Bolzano ικανοποιείται (υπάρχει τουλάχιστον μία ρίζα στο (a,b)).")
                    data, error = bisection_steps(f, a, b, max_iter=max_iter, tol=tol)
                else:
                    st.warning("⚠️ Η συνθήκη Bolzano ΔΕΝ ικανοποιείται. Δοκίμασε άλλο διάστημα.")
                    data, error = [], "Bolzano not satisfied."

        st.markdown('</div>', unsafe_allow_html=True)

    with col_top_right:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Γραφική παράσταση της f(x)</div>', unsafe_allow_html=True)
        left = min(a, b) - 1
        right = max(a, b) + 1
        xs = np.linspace(left, right, 500)
        try:
            ys = f(xs) if err is None else np.zeros_like(xs)
        except Exception:
            ys = np.zeros_like(xs)

        fig, ax = plt.subplots()
        fig.patch.set_facecolor("#020617")
        ax.set_facecolor("#020617")
        ax.axhline(0, color="#6b7280", linewidth=1)
        ax.plot(xs, ys, label="f(x)", linewidth=2)
        ax.set_xlabel("x", color="#e5e7eb")
        ax.set_ylabel("f(x)", color="#e5e7eb")
        ax.tick_params(colors="#9ca3af")
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_color("#4b5563")
        ax.grid(True, alpha=0.2, color="#4b5563")
        ax.legend(facecolor="#020617", edgecolor="#4b5563", labelcolor="#e5e7eb")
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    if expr is not None and len(locals().get("data", [])) > 0 and error is None:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Βήμα-βήμα υλοποίηση της μεθόδου διχοτόμησης</div>', unsafe_allow_html=True)

        max_k = len(data) - 1
        step = st.slider("Εμφάνισε μέχρι το βήμα k", min_value=0, max_value=max_k, value=max_k, step=1)

        shown = data[: step + 1]
        table_dict = {
            "k": [row["k"] for row in shown],
            "a_k": [row["a"] for row in shown],
            "b_k": [row["b"] for row in shown],
            "m_k": [row["m"] for row in shown],
            "f(a_k)": [row["f(a)"] for row in shown],
            "f(b_k)": [row["f(b)"] for row in shown],
            "f(m_k)": [row["f(m)"] for row in shown],
        }
        st.dataframe(table_dict, use_container_width=True)

        current = data[step]
        a_k = current["a"]
        b_k = current["b"]
        m_k = current["m"]

        st.markdown("#### Οπτικοποίηση τρέχοντος βήματος")
        fig2, ax2 = plt.subplots()
        fig2.patch.set_facecolor("#020617")
        ax2.set_facecolor("#020617")
        ax2.axhline(0, color="#6b7280", linewidth=1)
        ax2.plot(xs, ys, label="f(x)", linewidth=2)
        ax2.axvline(a_k, color="#f97316", linestyle="--", linewidth=2, label="a_k")
        ax2.axvline(b_k, color="#22c55e", linestyle="--", linewidth=2, label="b_k")
        ax2.axvline(m_k, color="#0ea5e9", linestyle=":", linewidth=2, label="m_k")
        ax2.set_xlabel("x", color="#e5e7eb")
        ax2.set_ylabel("f(x)", color="#e5e7eb")
        ax2.tick_params(colors="#9ca3af")
        for spine in ["top", "right", "left", "bottom"]:
            ax2.spines[spine].set_color("#4b5563")
        ax2.grid(True, alpha=0.2, color="#4b5563")
        ax2.legend(facecolor="#020617", edgecolor="#4b5563", labelcolor="#e5e7eb")
        st.pyplot(fig2)

        st.info(f"Προσέγγιση ρίζας στο βήμα k={current['k']}: m_k ≈ {m_k:.8f}, f(m_k) ≈ {current['f(m)']:.2e}")
        st.markdown('</div>', unsafe_allow_html=True)

with tabs[1]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Θεωρητικό υπόβαθρο</div>', unsafe_allow_html=True)
    st.write(
        """
        - Η μέθοδος διχοτόμησης βασίζεται στο Θεώρημα Bolzano: αν μια συνεχής συνάρτηση αλλάζει πρόσημο
          σε ένα διάστημα [a,b], τότε υπάρχει τουλάχιστον μία ρίζα στο (a,b).
        - Σε κάθε βήμα υπολογίζεται το μέσο m = (a+b)/2 και ελέγχεται σε ποιο μισό αλλάζει το πρόσημο.
        - Το διάστημα συρρικνώνεται επαναληπτικά, μέχρι η απόσταση b-a ή η τιμή |f(m)| να γίνει πολύ μικρή.
        - Η εφαρμογή αυτή μετατρέπει τον πίνακα των επαναλήψεων σε ένα διαδραστικό ``παιχνίδι ριζών'',
          κατάλληλο για διδασκαλία στο Λύκειο ή σε εισαγωγικά πανεπιστημιακά μαθήματα.
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

with tabs[2]:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Οδηγίες για μαθητές/φοιτητές</div>', unsafe_allow_html=True)
    st.write(
        """
        1. Πληκτρολόγησε τη δική σου συνάρτηση f(x) στο πλαίσιο κειμένου (χρησιμοποίησε `x` ως μεταβλητή).
        2. Επίλεξε ένα διάστημα [a,b] όπου υποψιάζεσαι ότι υπάρχει ρίζα.
        3. Έλεγξε αν η συνθήκη Bolzano ικανοποιείται (f(a)·f(b) < 0).
        4. Αν ναι, χρησιμοποίησε το slider για να δεις βήμα-βήμα πώς το διάστημα «συρρικνώνεται».
        5. Παρατήρησε τη γραφική παράσταση και τις κατακόρυφες γραμμές a_k, b_k και m_k.
        6. Προσπάθησε να προβλέψεις σε ποιο μισό θα μετακινηθεί η ρίζα πριν προχωρήσεις στο επόμενο βήμα.
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown('<div class="footer">Developed by <span>Nikolaos Sampanis</span></div>', unsafe_allow_html=True)
