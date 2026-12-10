# Interface libraries of the guided slides

These files are copied, unchanged, from the published packages, so that `python -m dllabs.tools.guide` works without an internet connection. Nothing here is written for this project. Their licence texts are in `licenses/`.

| Library | Version | Licence | Used for |
|---|---|---|---|
| Bootstrap | 5.3.3 | MIT | layout, cards, tables, badges, the menu, light and dark themes |
| Bootstrap Icons | 1.11.3 | MIT | icons |
| KaTeX | 0.16.11 | MIT | formulas |
| markdown-it | 14.1.0 | MIT | the assistant's answers |
| highlight.js | 11.10.0 | BSD-3-Clause | code blocks |
| Chart.js | 4.4.4 | MIT | training curves, yours over the reference |

To update one: `npm install <name>@<version>` somewhere else and copy the same files from its `dist/` folder. Only the `woff2` fonts are kept. The one edit made is in `bootstrap-icons.min.css`, whose font address was shortened to `fonts/bootstrap-icons.woff2`.
