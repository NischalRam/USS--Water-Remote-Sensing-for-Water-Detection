# Dataset changes, December 2026

USS-Water now has 1,481 tiles: 99 file names were corrected and 2 tiles with wrong masks were removed. Every remaining image and mask is byte for byte the 2024 file.

## Changes

| Change | Tiles | Detail | Recorded in |
| --- | --: | --- | --- |
| Wrong state in the file name | 74 | Renamed to the state at the tile's coordinates (US Census Bureau boundaries): 51 New Mexico → Alabama (Baldwin County), 22 Mississippi → Illinois (Cook County), 1 Virginia → North Carolina (Pender County) | `filename_fixes.csv` |
| Hidden space in the file name | 25 | A non-breaking space before `Washington` removed | `filename_fixes.csv` |
| Mask misses visible water | 2 | Tiles removed: `Utah_River_1336` (a shallow, green river channel) and `Florida_Creek_1410` (a creek and open water along two edges) | `removed_tiles.csv` |

## Counts compared with the paper

| Count | Paper | Dataset now |
| --- | --: | --: |
| Tiles | 1,483 | 1,481 |
| Creeks / rivers | 240 / 217 | 239 / 216 |
| Sites (unique coordinates) | 147 | 146 |
| States | 44 (its Table 2 lists 42) | 41 |

## Known issues kept as they are

- 6 tiles are not exactly 1000 × 1000 pixels; each image and its mask have the same size.
- 2 masks contain no water because the image has none (land crops from water sites): `South-Carolina_Ocean_3` and `Oregon_Lake_434`.

## Where the changes are

- **GitHub:** the renames were merged on 4 December 2026 (pull request 1). The removal of the 2 tiles was merged on 6 December 2026 in [pull request 3](https://github.com/NischalRam/USS--Water-Remote-Sensing-for-Water-Detection/pull/3).
- **Package:** both lists ship in `src/usswater/resources/`. The metadata and splits skip the removed tiles.
- **Older copies:** `usswater fix-names --data-root <folder>` renames old files and moves removed tiles to a `removed/` folder; nothing is deleted.
- **Splits:** `random_image_v1` and `site_holdout_v1` keep every other tile on the same side as before. The site hold-out test set went from 166 to 165 tiles.
