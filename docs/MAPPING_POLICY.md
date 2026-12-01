# Taxonomy and mapping policy

The active `config/taxonomy.yaml` defines the ordered class names. YOLO IDs are assigned from that order, starting at zero. Source `mapping.yaml` files map each original COCO category name to an active taxonomy class, `ignore`, or `review`; source IDs and target numeric IDs are never copied across datasets.

Missing source categories and invalid target class names fail clearly. `review` means the category cannot be safely classified for this experiment. `ignore` is an explicit out-of-scope decision. By default both actions quarantine every image containing that annotation, because dropping one object could make it appear as background. This conservative policy avoids training on known-incomplete images.

For sources with incomplete coverage, set `require_complete_audit: true` in `mapping.yaml` and provide an `audit.csv` containing `file_name,status,reviewer,reviewed_at,notes`. Only images marked `complete` with reviewer, date and notes are eligible. This policy is configurable per dataset; the framework does not infer completeness from a dataset name.

Invalid geometry, crowd annotations and masks unsupported by the YOLO polygon representation also prevent the entire image from entering training. Reports contain exclusion counts and reasons. A manual annotation audit remains necessary to find unlabeled visible objects.
