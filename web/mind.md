# `web/` Mind Map

Static landing site, documentation, Studio workbench UI, fonts, and SEO assets. Embedded into `vector-api` via `include_str!` / `include_bytes!` and deployable standalone on Cloudflare Pages (`web/`).

## Files

* `index.html`: Landing page for `rustorizer.devc.in`, light/dark theme toggle, animated hero preview stage, JSON-LD `SoftwareApplication` schema, Open Graph & Twitter metadata.
* `studio/`: Single unified Studio UI (`index.html`, `worker.js`, `rustorizer.wasm`). Runs natively via `/health` + `/v1/*` when served by `vector-api` (`/studio`), or purely client-side via WebAssembly when hosted statically (`/studio/`).
* `docs/index.html`: Standalone documentation page served at `/docs`.
* `changelog/index.html` & `changelog/releases.json`: Interactive version-list changelog served at `/changelog`. To publish a new release, prepend one JSON object to `web/changelog/releases.json`.
* `font/SaansVariable.woff2`: Primary variable font (`wght` 440 body, 630 bold).
* `logo/`: Brand icon SVGs (`logo.svg`, `wordmark.svg`), favicons (`favicon.ico`, `favicon.svg`, `favicon-*.png`, `apple-touch-icon.png`, `android-chrome-*.png`), and social cards (`og.png`, `studio-og.png`, `docs-og.png`, `changelog-og.png`).
* `robots.txt`, `sitemap.xml`, `site.webmanifest`: Search indexing directives and PWA manifest.

## Adding a New Page Seamlessly

1. Create `web/<name>/index.html` (static hosts like Cloudflare Pages automatically serve `/<name>`).
2. Add one tuple `("/<name>", include_str!("../../../web/<name>/index.html"))` to `PAGES` inside `services/api/src/routes.rs::mount_web_routes`.
3. Optionally add the URL to `web/sitemap.xml`.
