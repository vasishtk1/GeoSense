# CLAUDE.md

Guidelines for working in this repository.

## Project

GeoSense guesses where a photo was taken. The model runs entirely in the browser with TensorFlow.js, so user photos never leave the device. See `README.md` for the overview and `docs/roadmap.md` for the phase plan.

## Git and GitHub

- All git and GitHub work uses the `vasishtk1` account. This repo's local git config is pinned to it. If `gh` is needed, check `gh auth status` and make sure `vasishtk1` is the active account (another account, `vasishtk-alt`, is also logged in on this machine).
- Commits are allowed.
- Commit messages are a single line, written the way a person would write them (for example: `add data download script`). No body, no trailers, no AI attribution, no prefixes like `feat:` unless asked.
- Never push without explicit approval from the user, each time.
- Do not commit datasets, model weights, secrets or `.env` files.

## Writing style (applies to every file in the repo)

- No emojis.
- No em dashes. Use commas, periods, colons or parentheses instead.

## Documentation

- All documentation goes in `docs/`.
- The root `README.md` covers only: project description, how it works (architecture diagram), headline results, tech stack, setup, and how the root directory is organized. Keep its directory section in sync when top-level folders change.

## Working style

- Confirm plans with the user before starting a new phase or making large changes.
- Heavy jobs (model training, large downloads) run on a cloud GPU such as Colab or Kaggle, not on this laptop. Warn before running anything heavy locally.
- Explain ML concepts simply when introducing them; the user is learning as the project goes.
