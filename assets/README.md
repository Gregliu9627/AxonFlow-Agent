# Workflow Diagram Assets

`workflow_overview.svg` is the editable vector source, `workflow_overview.png` is the 6× high-resolution raster export (`6960 × 6840` px), and `workflow_overview.pdf` preserves full vector graphics and selectable text.

Typography uses standard sans-serif and monospace font stacks (see [FONT-LICENSE.txt](FONT-LICENSE.txt) for bundled font licensing information). The visual color language encodes blue for deterministic local computation, rose for the mandatory human waveform curation gate, emerald for the SHA-256 canonical bundle lock, and purple for personalized downstream modeling and exit validation.

After editing the SVG, re-export PNG and PDF assets from the repository root:

```bash
pip install playwright
playwright install chromium
python scripts/render_workflow.py --scale 6
```

If Chromium or Google Chrome is already installed, pass `--browser-path /path/to/chromium`.

The canvas is designed at `1160 × 1140` px (`19 px` headings, `15 px` body copy). Flow edges reflect `SKILL.md` and the `AxonFlow` project-level CLI: both standard recipes and personalized analyses begin from the hash-locked `bundle_lock.json`, and all custom outputs are delivered only after passing `validate_custom_analysis.py`.
