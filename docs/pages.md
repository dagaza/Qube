# Deploy GitHub Pages (docs site)

Publishes a single redirect page (`docs/index.html`) that forwards `https://dagaza.github.io/Qube/` to the official website, **https://www.qubeapp.eu** (canonical link + instant redirect, so search engines consolidate on qubeapp.eu).

## Enable once

1. **GitHub → Settings → Pages**
2. **Source:** GitHub Actions (not “Deploy from branch” — this workflow owns deploy)

## What gets published

- `https://dagaza.github.io/Qube/` → `docs/index.html` (redirects to www.qubeapp.eu)
- Linked assets under `assets/` (screenshots, logo, social preview) via relative paths
- Nothing else from `docs/` is published: user guides are hosted on www.qubeapp.eu/docs (synced by the website's `scripts/sync-user-docs.mjs`)

## Triggers

- Push to `main` when `docs/**` or `assets/screenshots/**` or `assets/logos/**` or `assets/social/**` changes
- Manual: **Actions → Deploy GitHub Pages → Run workflow**

## Before official launch

Re-run [launch documentation guidelines](../docs/launch_documentation_guidelines.md) Phase 4 and verify the live URL after deploy.
