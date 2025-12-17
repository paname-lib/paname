# Welcome to [Slidev](https://github.com/slidevjs/slidev)!

To start the slide show:

- `npm install`
- `npm run dev 10102025_GTDev_Kickoff.md`
- visit <http://localhost:3030>

Edit the [slides.md](./slides_legacy) to see the changes.

To export to pdf: (better read with firefox)
- `npm run export-clicks 10102025_GTDev_Kickoff.md --format pdf --output 10122025_GTDev_Kickoff.pdf`

For production:

- `npm run build-(root|lab) xxx/slides.md`
- `npm run serve xxx/`

Learn more about Slidev at the [documentation](https://sli.dev/).


To generate dependency graph of paname issues run 

`poetry run python ./docs/slidev/scripts/build_dependency_graph.py`