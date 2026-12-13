# Manuscript figures

The figure modules use frozen results and source rasters from the experiments in the [reproduction guide](../docs/reproduction.md). Each figure module defines its source paths. The batch builders write figures and source-data references beneath `artifacts/reports/publication/`.

| Figure family | Entry point |
| --- | --- |
| Architecture, probability fields, lag attention and sensitivity | [Main builder](build_selected_publication_figures.py) |
| DEF-Historical numerical agreement and morphology | [Component figure](fig_def_historical_components.py), [single-column version](fig_def_historical_single_column.py) |
| Local historical extent, tree canopy cover and land-cover diagnostic panels | [Regional builder](build_regional_validation_figures.py) |
| Historical extent and city-level enrichment summaries | [Historical curves](fig_im_historical_enrichment_curves.py), [city enrichment](fig_city_external_enrichment.py) |

```bash
python plot/build_selected_publication_figures.py --help
python plot/build_regional_validation_figures.py --help
```
