# VRSBench Captioning — Dataset EDA Summary
- Total annotations (all tasks): includes captioning, VQA, referring
- Total captioning samples: **20264**
- Vocabulary size: **5486** unique words across 1074126 word instances

## Caption Length
| Metric | Words | Characters |
|---|---|---|
| Mean | 53.0 | 327.6 |
| Median | 52.0 | 319.0 |
| Min / Max | 7 / 146 | — |

## Image Resolution (sampled)
- Sampled 2000 images (0 missing)
- Most common resolutions: [((512, 512), 2000)]

## Top Caption-Stated Sources
[('GoogleEarth', 12955), ('GF', 1672), ('Google', 1338), ('JL', 666), ('the', 407), ('a', 334), ('trees', 70), ('greenery', 53), ('source', 46), ('buildings', 40)]

## Top 10 Opening Phrases (style consistency check)
[('the high-resolution image', 4096), ('the image, sourced', 2476), ('this high-resolution image', 1803), ('the aerial image', 1335), ('the image from', 1000), ('the image sourced', 690), ('this aerial image', 674), ('the grayscale image', 652), ('aerial view of', 446), ('an aerial view', 337)]
