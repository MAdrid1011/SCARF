# SCARF project page

The static project page is `docs/index.html`. It uses `site.css`, `site.js`, and
the self-contained assets in `docs/media/`. The page can be previewed locally
with `python3 -m http.server 8765 --directory docs`.

Use the same visual language as the GSPIM project page: warm white background,
purple and gold accents, a compact navigation bar, rounded figure panels,
and a dark artifact section. Keep the existing academic section names, paper
content, figures, and awarded AE badges. Do not add promotional headings,
oversized metric cards, or small-print clarification blocks.

The published URL is `https://madrid1011.github.io/SCARF/`. GitHub Pages uses
**GitHub Actions** as its source. `.github/workflows/pages.yml` validates page
changes in pull requests and deploys changes merged into `main`. It can also
be run manually from the Actions tab.

The deployment package contains only `index.html` and local assets referenced
by the page and its CSS. Other technical documents, figure sources, and asset
generation scripts remain in the repository. Validate and package locally:

```bash
node --check docs/site.js
python3 docs/scripts/build_project_page.py --output _site
```

Use an empty output directory. Keep relative asset paths so the page works
under `/SCARF/`. The canonical URL and sharing metadata in `index.html`, the
README links, and the repository's About website should use the published URL.

The footer shows the page-view count from [Busuanzi](https://busuanzi.ibruce.info/)
starting November 10, 2026. It uses `page_pv`, so other projects under the same
GitHub Pages hostname do not share this count. Views include repeat visits and
reloads; they are not unique visitors. `site.js` loads the provider only at the
public `/SCARF/` URL. The count remains hidden until the provider responds, so
local previews, blocked requests, and outages do not show a fabricated number.
The provider's official script sends the page URL as the request referrer to
identify the page; no account, API secret, or Cloudflare dashboard is involved.

The presentation links in the hero and talk section point to the published
Xiaohongshu video. Its opening frame is stored locally as `media/talk-cover.jpg`
so the page does not depend on a third-party image endpoint.

The bundled paper is the author-confirmed final 17-page MICRO 2026 proceedings
PDF, supplied as `SCARF.pdf` on November 10, 2026 (SHA-256
`a66ae5fd8553889665641bf9a8f739cf75c3e5a52b0c8d255667f975484f62f9`).
Keep this final version when regenerating the figures from the local camera-ready
sources; do not overwrite it with an earlier manuscript build. The Artifact
links use the evaluated SCARF-AE v1.0.4 record,
`https://doi.org/10.5281/zenodo.22434931`.

The method section includes the complete dataflow and architecture figures,
with editable FSDR and SAES schematics in `docs/figures/`. Each schematic has
a separate mobile layout; `picture` selects it below 700px. The BibTeX block
follows the VGGT page's presentation and matches the paper citation in the root
README. Its authors, title, venue, pages 2512--2528 (including the artifact
appendix), and DOI `10.1109/MICRO67795.2026.00172` come from the final proceedings
PDF. The footer identifies SCARF and MICRO 2026 and displays the public page-view
count.

Maintainers can regenerate assets from the repository root in this order.
The PDF exporter requires the original `micro59-camera-ready/figures/`
directory, which is not part of this public checkout. Normal deployment uses
the committed exports and does not require the paper sources or draw.io.

```bash
uv run --no-project --with pymupdf==1.26.3 --with pillow python docs/scripts/prepare_page_assets.py
python3 docs/scripts/build_mechanism_diagrams.py --export
```

The first script reads the camera-ready PDFs without modifying them, extracts
the unframed scene image, and exports full diagrams and qualitative panels.
It expands the qualitative PDF's in-memory bounds to recover clipped axis
labels and uses the original color scale. The second script needs Pillow,
draw.io Desktop (`drawio`), and `xvfb-run`; it writes `.drawio` sources and SVGs,
plus PNG previews in `/tmp/scarf-page-qa/`.
