# Sources, transformations and reuse

The IQ experiments simulate preferences over normalized catalog rows. There are no human-subject interviews. The main CPU workflow uses the stored features, simulated histories, policy parameters, proof objects and evaluation data. The procedures that read private input caches for the optional historical runs are separate.

## Data

| Source | Changes made for IQ | Provenance |
| --- | --- | --- |
| Inside Airbnb. London, England, detailed listings, 17 September 2026. Housing Justice Data Lab. [Dataset](https://insideairbnb.com/get-the-data/) · [Provider policies](https://insideairbnb.com/data-policies/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Filtered and sampled listings. Reversed the price direction to measure affordability. Combined bedrooms, capacity, rating and two groups of amenities into a six-feature representation with affordability. The distributed numerical inputs omit descriptions, contact details and listing identifiers. | [Rental reconstruction](legacy/serial/RENTALS.md) |
| UCI Machine Learning Repository. [Apartment for Rent Classified](https://doi.org/10.24432/C5X623), 2019. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selected Dallas and Denver rentals. Normalized monthly affordability, floor area, bedrooms, bathrooms and two amenity groups. The historical text view can differ from the structured view. Use structured inputs for the rental proofs. | [Source parser](legacy/serial/rental_data.py) |
| New York City Department of Finance. [Annualized sales updates](https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page), 2023 and 2024 borough files. [City terms](https://www.nyc.gov/main/terms-of-use) | Filtered sales by category, year, use, price and size. Kept parcels with one qualifying 2024 sale. Derived percentile features for affordability, interior area, land area and recency. Transformed the disjoint 2023 sample on the same scale. Numeric row indices are local to the experiment. | [2024 source manifest](legacy/nyc/nyc_sales_2024_provenance.json) · [2023 holdout](legacy/nyc/nyc_holdout_2023_provenance.json) |
| Synthetic data and buyers | Seeded catalog generators and model-specific preference simulators supply responses. The 2023 transfer study uses 18 paired seeds. Simulated utilities are used to generate replies and assess outputs. | [Transfer design](experiments/transfer/design.json) · [Selector fixtures](experiments/v14/acquisition/fixtures/manifest.json) |

The v17 tree comparison projects the London catalog to four numerical attributes. The reporting study uses the full six-feature representation. The new NYC profiles and error interventions are simulated. The v17 consistency and cache experiments extend diagnostics from the supplied review of the previous version. The v18 interval, public interface and reporting studies extend diagnostic examples and experiments supplied with the review of v17. The v19 redundancy checks, alternative buyers and column-order tests extend the supplied v18 review diagnostics. The v20 arithmetic, tie, ordering, branch, error-size and report studies extend cases and designs supplied with the v19 review. The package contains the resulting implementations, fixtures and fresh measurements. The review documents themselves are excluded. The new rental proof experiments project London, Dallas and Denver to four columns, and the report experiment retains the full six columns.

The original providers retain the rights applicable to their materials. Preserve attribution and identify modifications when reusing data covered by CC BY 4.0. No provider endorses the analysis. Full provider downloads, listing prose and parcel spreadsheets are excluded. To obtain them for optional reconstruction, use the source-specific instructions and respect the providers' terms. If a historical snapshot is unavailable, the supplied numerical fixtures remain usable for the main experiments.

## Code and dependencies

- Thomas Hoang's original IQ modules retain their [MIT notice](legacy/iq/LICENSE). The [pinned IOD source](legacy/iq/upstream/) has its own [MIT notice](legacy/iq/upstream/LICENSE). Related notices accompany the [frozen learner](experiments/v14/acquisition/engine/IQ_SOURCE_LICENSE), [earlier membership proofs](experiments/v14/archive/proofs/l4/LICENSE-IQ.txt) and [catalog checks](experiments/v14/skip/LICENSE-IQ.txt).
- For the EA and AA training path, the [Wang et al. implementation](https://github.com/WANGWC1996/2025ICDE-Interactive-Search-with-Reinforcement-Learning) is an external dependency. [File digests and commit](legacy/nyc/icde_source/manifest.json) identify the checked version. The repository includes IQ's interfaces and records.
- The [AMPLe catalog adapter](legacy/serial/ample_baseline.py) implements the vol-mo strategy for bounded catalog comparisons. See [Oh et al.](https://aclanthology.org/2025.acl-long.1590/) and the [original implementation](https://github.com/ml-postech/AMPLe/blob/0cad341f6a9e77063ef451c27732bf5c1534c797/main.py) for the language-response setting.
- Language model weights and inference binaries are external. The historical [CPU inference setup](legacy/serial/qwen_assets.py) records the pinned assets. The learned IQ selector weights are bundled separately as numerical parameters.
- The manuscript and its typesetting files are excluded from the software distribution.

This package preserves the supplied licenses. It grants no additional blanket license over the manuscript, data, other code or third-party materials. For reuse outside an existing permission, contact the relevant rights holder.

## Research assistance

The manuscript acknowledges OpenAI's ChatGPT (Codex) for assistance with writing, mathematics, proof discovery, implementation, experiments, figures and verification. The software citation identifies a research version. It makes no claim of acceptance or independent certification by the venue.
