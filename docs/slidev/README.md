# Welcome to [Slidev](https://github.com/slidevjs/slidev)!

To start the slide show:

- `npm install`
- `npm run dev 20251219_GTDev_Kickoff_edit.md`
- visit <http://localhost:3030>

Edit the [slides.md](./slides_legacy) to see the changes.

To export to pdf: (better read with firefox)
- `npm run export-clicks 20251210_GTDev_Kickoff_edit.md --format pdf --output 20251210_GTDev_Kickoff_edit.pdf`
- `npm run export-clicks 20251219_GTDev.md --format pdf --output 20251219_GTDev.pdf`
- `npm run export-clicks 20251219_GTDev.md --format pdf --output GTDev-latest.pdf`
- `npm run export-clicks 20260113_GTDev.md --format pdf --output GTDev-latest.pdf`
- `npm run export-clicks 20260121_GTDev.md --format pdf --output GTDev-latest.pdf`
- `npm run export-clicks 20260204_GTDev.md --format pdf --output GTDev-latest.pdf`
- `npm run export-clicks 20260218_GTDev.md --format pdf --output GTDev-latest.pdf`
- `npm run export-clicks 20260304_GTDev.md --format pdf --output GTDev-latest.pdf`

For production:

- `npm run build-(root|lab) xxx/slides.md`
- `npm run serve xxx/`

Learn more about Slidev at the [documentation](https://sli.dev/).


To generate dependency graph of paname issues run 

`poetry run python ./docs/slidev/scripts/build_dependency_graph.py`