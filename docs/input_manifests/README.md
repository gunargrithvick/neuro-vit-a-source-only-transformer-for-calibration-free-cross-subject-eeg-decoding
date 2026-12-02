# Input inventories

| File | Purpose | How the scripts use it |
| --- | --- | --- |
| verified_downloads.json | OpenBMI recording URLs, relative paths, sizes, and checksums | The fetcher seeds `data/raw/verified_downloads.json`. |
| raw_manifest.json | IV-2a recording URLs, relative paths, sizes, and checksums | The fetcher seeds `data/raw/compact_mi/raw_manifest.json`. |
| reference_manifest.json | Reference titles and DOIs, plus the audited Dreyer recording paths and channel order | The preparation script reads this copy directly. |

Only the entries used by the frozen experiment are included. Get the actual recordings from their providers. The study verifies the prepared inputs using the hashes in the frozen data pins.
