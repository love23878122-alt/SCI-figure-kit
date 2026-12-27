# Claude Code instructions (`sci-figure-kit`)

Follow `AGENTS.md` and use `SKILL.md` as the quick reference.

- **Low-token rule:** Prefer `make_template.py` (with `--inspect` first if exploring new data, or `make_dashboard.py` for interactive selection) and `make_figures.py` / `make_composite.py` over reading `plot_figures.py` / `paper_style.py` or writing ad-hoc Matplotlib scripts.
- **After any change:** Run `python demo/test_templates.py` (for templates) or `bash demo/run_demo.sh` / `python text_fit.py --out OUT && python verify_figures.py --out OUT` and report the exact PASS/FAIL output.
