# USS--Water-Remote-Sensing-for-Water-Detection

## File name corrections (December 2026)

99 tiles were renamed. Their images and masks are unchanged (byte for byte the same files); only the names
are different. The full list, with the old name, the new name and the reason for each tile, is in
[`filename_fixes.csv`](filename_fixes.csv).

| problem | tiles | fix |
|---|---:|---|
| wrong state in the file name | 74 | renamed to the state at the tile's coordinates (official US Census Bureau boundaries) |
| hidden non-breaking space before `Washington` | 25 | hidden space removed |

The 74 wrong state labels come from ten sites in three places:

| old label | correct state | county | category | tiles |
|---|---|---|---|---:|
| New Mexico | Alabama | Baldwin County | harbor | 51 |
| Mississippi | Illinois | Cook County (Chicago) | lagoon | 22 |
| Virginia (`Virginia-Virginia`) | North Carolina | Pender County | creek | 1 |

If you downloaded the dataset before this change, this renames your copy (run it in the dataset folder, next to
`images/` and `masks/`):

```python
import csv, os

for r in csv.DictReader(open("filename_fixes.csv", encoding="utf-8")):
    for folder, suffix in (("images", ".jpg"), ("masks", "_mask.jpg")):
        old = os.path.join(folder, r["original_filename"][:-4] + suffix)
        if os.path.exists(old):
            os.rename(old, os.path.join(folder, r["filename"][:-4] + suffix))
```
