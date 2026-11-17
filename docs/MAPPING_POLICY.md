# Mapping policy: mapping-v2

Mapping files keep the existing seven taxonomy IDs and schema. Validate the keys against both source COCO files with:

```powershell
python scripts/validate_mappings.py
```

## TACO

- `Drink carton` and `Paper cup` map to `paper_cardboard` under a primary-object-material policy; this does not assert that every carton/cup is unlined.
- `Aluminium blister pack`, `Carded blister pack`, `Plastified paper bag`, `Rope & strings`, `Squeezable tube`, and `Unlabeled litter` map to `review`. Their target material/type is uncertain; `Rope & strings` is not automatically plastic because TACO does not certify its material.
- `review` annotations are not used as class labels. Their entire containing image is excluded from ordinary supervised splitting unless it has been manually corrected and re-imported.

## BePLi

- The source documents all annotated targets as plastic, so `rope`, `other_string`, and `other_bottle` map to the appropriate plastic class.
- `others` maps to `review`: the class is heterogeneous and must not silently become `other_trash`; after a documented audit it may be approved as `plastic_other`.
- `fragment` remains `plastic_other`, but masks under four pixels and any other non-faithful polygon export are quarantined at image level and reported by size/class. Do not randomly delete individual fragment masks.
- BePLi's plastic-only annotations cannot show that glass, metal, or paper is absent. Human completeness review is required for every image used as ordinary supervised data.

The exact action mapping is defined in `configs/mappings/taco.yaml` and `configs/mappings/bepli.yaml`. Unknown or invalid annotations, crowd regions, and masks not representable by one sufficiently faithful polygon also quarantine the full image; no visible object may be left as ordinary background.

Mapping-v2 creates a new content-derived dataset version and manifest while retaining frozen split assignments for images that remain eligible. The old A–D artifacts are historical and must not be overwritten. See [QUICKSTART](QUICKSTART.md) for audit commands and [ARCHITECTURE](ARCHITECTURE.md) for implementation boundaries.

References: [TACO dataset](https://github.com/pedropro/TACO); [BePLi v2 class definitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC12320089/).
