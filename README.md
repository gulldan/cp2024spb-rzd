**English** · [Русский](README.ru.md)

# Making the Russian Railways catalog searchable

We turned product names in the Russian Railways catalog into searchable fields. Both safety vests below have the same classification code (`14.12.30.131`) and size entry. A buyer looking for a winter vest can filter by season.

| Product ID | Size | Season |
| --- | --- | --- |
| `8577000150` | 170-176 | Summer |
| `8577110713` | 170-176 | Winter |

These are rows 8 and 47 of the [submitted workbook](results/answer_dump.xlsx), translated from Russian. It contains **71 products in 10 groups** under one classification code.

Team KvadricepsAI took **second place** in the [Russian Railways challenge at Digital Breakthrough 2024](https://lk.hacks-ai.ru/event/1077380/case).

## How we chose the columns

1. In [pipeline.py](pipeline.py), `ClusterPipe` encodes the text with `intfloat/multilingual-e5-small`. HDBSCAN groups similar entries within each OKPD2 product category.
2. `PipelineManager` passes a sample of the group to `IlyaGusev/saiga_gemma2_9b`. The model suggests a group name and a set of attributes. For a vest, that might include the season and fabric.
3. The model extracts values for each item. The export keeps the product code, original name, marking, group and OKPD2 category alongside those values. Missing values appear as `NODATA` or `NO DATA`.

The first five columns give the original product code (СКМТР), name, marking, assigned group and classification code. The remaining columns vary by group. Some attribute names still differ only by a leading space, so trim the headers before aggregating the results.

[Exploring the catalog](research/EDA.ipynb) · [Choosing attributes](llm/llm_for_params_fields.ipynb) · [Separate supplier data parser · Russian](parser/README.md)

## Before running the code

The [workbook](results/answer_dump.xlsx) is the quickest way to inspect the result. The script runs the experiment even on import, uses CUDA and overwrites local files, including the workbook. Use a fresh working copy and review the [dependencies](req.txt) first.

The code uses a different example from the saved workbook. It processes **cluster 9 in category 10.20.25.190**. The clustering step writes `data/e5_small_clusters_v2.parquet`, while the example reads the separate `data/e5_small_clustered_data_v2.parquet`. Check both paths before trying to reproduce a run.

[Team slides · PDF in Russian](https://drive.google.com/file/d/13QVEvCmamU9xvgb_4q0YPfLK6ZtJtAxQ/view) · [Challenge brief · ZIP](https://lodmedia.hb.bizmrg.com/cases/1144863/%D0%A0%D0%96%D0%94_%D0%9A%D0%B0%D1%82%D0%B0%D0%BB%D0%BE%D0%B3.zip) · [Challenge data · ZIP](https://lodmedia.hb.bizmrg.com/case_files/1144863/train_dataset_train%20%D1%80%D0%B6%D0%B4%20%D0%BA%D0%B0%D1%82%D0%B0%D0%BB%D0%BE%D0%B3.zip) · [Additional files](https://drive.google.com/drive/folders/1lDGBOYgCMRmCBaYRJ2u174OfH3bjmC_P)

Check the organizers’ terms before reusing the catalog data.
