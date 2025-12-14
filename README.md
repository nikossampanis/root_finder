
# ROOT FINDER PRO – Bisection Game (Streamlit WOW UI)

This project is an **interactive, game-inspired visualization** of the **bisection method** for root finding,
designed for teaching numerical analysis and computational thinking.

## Features

- User-defined function `f(x)` using Sympy syntax (e.g. `x**3 - x - 1`, `sin(x) - x/3`).
- User-defined interval `[a, b]` with automatic **Bolzano check** (`f(a)*f(b) < 0`).
- Step-by-step **bisection method** with:
  - interactive slider over the iteration `k`,
  - live table of iterations,
  - dynamic highlight of `a_k`, `b_k`, `m_k` on the graph.
- Modern, dark-gradient **WOW UI**:
  - gradient header,
  - rounded cards,
  - badges for method tags,
  - tabbed layout: *Bisection Game*, *Theory*, *Instructions*.
- Credit footer: **Developed by Nikolaos Sampanis**.

## How to run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL shown in the terminal (usually http://localhost:8501).

You can upload this project to GitHub and deploy it directly via Streamlit Cloud.
