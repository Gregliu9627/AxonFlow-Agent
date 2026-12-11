"""Export the editable workflow SVG as a high-resolution PNG and vector PDF."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, default=6, choices=range(1, 9))
    parser.add_argument("--browser-path", type=Path, help="Optional Chromium executable.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory for PNG/PDF exports (default: assets/).",
    )
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "playwright is required to render PNG/PDF assets. "
            "Install with: pip install 'axonflow-agent[docs]' && playwright install chromium"
        ) from exc

    assets = Path(__file__).resolve().parents[1] / "assets"
    out_dir = args.output_dir.expanduser().resolve() if args.output_dir is not None else assets
    out_dir.mkdir(parents=True, exist_ok=True)
    source = assets / "workflow_overview.svg"
    markup = source.read_text(encoding="utf-8")
    width, height = map(float, ET.fromstring(markup).attrib["viewBox"].split()[2:])
    markup = re.sub(r"^<\?xml.*?\?>\s*", "", markup, count=1)
    html = (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        f"html,body{{margin:0;padding:0;width:{width}px;height:{height}px}}"
        "svg{display:block}"
        f"@page{{size:{width}px {height}px;margin:0}}"
        "</style></head><body>" + markup + "</body></html>"
    )

    with sync_playwright() as playwright:
        launch_options = {"headless": True}
        if args.browser_path:
            launch_options["executable_path"] = str(args.browser_path)
        browser = playwright.chromium.launch(**launch_options)
        try:
            page = browser.new_page(
                viewport={"width": int(width), "height": int(height)},
                device_scale_factor=args.scale,
            )
            page.set_content(html)
            page.evaluate("document.fonts.ready")
            errors = page.evaluate(
                """() => {
                    const svg = document.querySelector('svg').getBoundingClientRect();
                    return [...document.querySelectorAll('text')].filter(element => {
                        const bounds = element.getBoundingClientRect();
                        return bounds.left < svg.left || bounds.top < svg.top
                            || bounds.right > svg.right || bounds.bottom > svg.bottom;
                    }).map(element => element.textContent);
                }"""
            )
            if errors:
                raise RuntimeError(f"Text extends beyond the SVG canvas: {errors}")

            png_path = out_dir / "workflow_overview.png"
            pdf_path = out_dir / "workflow_overview.pdf"
            page.locator("svg").screenshot(path=str(png_path))
            page.pdf(path=str(pdf_path), print_background=True, prefer_css_page_size=True)
        finally:
            browser.close()

    print(f"PNG {int(width) * args.scale} × {int(height) * args.scale}: {png_path}")
    print(f"Vector PDF: {pdf_path}")


if __name__ == "__main__":
    main()
