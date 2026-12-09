# CozyGameData

Game data of the **Petit Planet** client (`live_1.0`), exported automatically by [Starcove](https://starcove.wiki)'s pipeline and structured for clean per-update Git diffs.

> [!NOTE]
> This is an **unofficial fan project** and is **not** affiliated with, endorsed by, sponsored by, or officially connected to HoYoverse, COGNOSPHERE PTE. LTD., or miHoYo. All game data, text, names, and trademarks remain the property of their respective owners.

No licence is granted for the game data: it belongs to its owners. No game binaries, textures, audio, or personal data are included — structured text/JSON game configuration data only.

This snapshot: **`6985807-d1788999-r1788999`** (client build 6985807, data revision 1788999, resource revision 1788999).

## Updates

Starcove's pipeline checks the game's launcher and dispatch servers every 30 minutes. When a new data or resource hotfix is live, it exports this tree and commits it here without a human step, as `data: update to <version key>`. A re-export of the same version published by hand may name its fix instead.

### Version key

`<build>-d<dataRevision>-r<resRevision>`, for example `6985807-d1788999-r1788999`:

| Part | What it is |
|---|---|
| `<build>` | the client build; changes with a full client update |
| `d<dataRevision>` | the revision of the design-data hotfix track |
| `r<resRevision>` | the revision of the resource hotfix track |

A new revision on either track is a new key. The silence track is not part of the key.

## version.json

| Field | This snapshot | What it is |
|---|---|---|
| `build` | 6985807 | client build |
| `dataBranch`, `dataRevision`, `dataSuffix` | `live_1.0`, 1788999, `7e4bf525f6` | design-data track: branch, revision, suffix |
| `resBranch`, `resRevision`, `resSuffix` | `live_1.0`, 1788999, `7e4bf525f6` | resource track: branch, revision, suffix |
| `silenceBranch`, `silenceRevision`, `silenceSuffix` | `live_1.0`, 1788999, `7e4bf525f6` | silence track: branch, revision, suffix |
| `counts.excel.tables` | 724 | files in `ExcelBinOutput/` |
| `counts.excel.rows` | 79,817 | rows in those files |
| `counts.textMap.<LANG>` | table below | strings per language |
| `counts.binOutput.files` | 29,414 | files in `BinOutput/` |
| `counts.binOutput.bytes` | 576,452,138 (576 MB) | size of those files |

| Language | File | Strings |
|---|---|---|
| `CHS` | `TextMap/TextMapCHS.json` | 129,156 |
| `CHT` | `TextMap/TextMapCHT.json` | 117,490 |
| `DE` | `TextMap/TextMapDE.json` | 117,471 |
| `EN` | `TextMap/TextMapEN.json` | 129,007 |
| `ES` | `TextMap/TextMapES.json` | 117,559 |
| `FR` | `TextMap/TextMapFR.json` | 118,168 |
| `ID` | `TextMap/TextMapID.json` | 118,173 |
| `IT` | `TextMap/TextMapIT.json` | 117,541 |
| `JP` | `TextMap/TextMapJP.json` | 129,023 |
| `KR` | `TextMap/TextMapKR.json` | 117,478 |
| `PT` | `TextMap/TextMapPT.json` | 117,489 |
| `RU` | `TextMap/TextMapRU.json` | 118,172 |
| `TH` | `TextMap/TextMapTH.json` | 118,229 |
| `TR` | `TextMap/TextMapTR.json` | 117,486 |
| `VI` | `TextMap/TextMapVI.json` | 117,503 |

## Layout

| Path | Contents |
|---|---|
| `ExcelBinOutput/<Class>.json` | 724 non-empty ExcelData tables (79,817 rows), one JSON array of row objects per client class |
| `TextMap/TextMap<LANG>.json` | the text of one language, keyed by TextMap hash; 15 languages: `CHS`, `CHT`, `DE`, `EN`, `ES`, `FR`, `ID`, `IT`, `JP`, `KR`, `PT`, `RU`, `TH`, `TR`, `VI` |
| `BinOutput/<path>` | 29,414 JSON, SRT and TXT configs from the client's data bundle, at their client path without the leading `Data/`; lip-sync data (`PerformLipData/`) is left out |
| `version.json` | build, revisions and counts of this snapshot (above) |

### ExcelBinOutput

- Column names are the names of the client's own getters.
- Rows are sparse: a cell that holds its default value is left out of the row. Read a missing column as its default (0, false, an empty string or list).
- Duplicate rows (the same id twice) are kept, in file order. The client reads them in order, so the last one wins.
- Some string columns hold Chinese design notes written by the developers, not text players see.

### TextMap

- Keys are the decimal form of a 32-bit TextMap hash; values are the text. Empty texts are left out, so a hash can have text in one language and none in another.
- `textid_*` columns hold the hash as a number: look up `str(row["textid_name"])`.
- Some string columns hold a text key (for example `ActivityBanner_BeforeStart`) instead. Its hash is Java's `String.hashCode` over the key's UTF-8 bytes, read as an unsigned 32-bit number.

## Using the data

The latest snapshot without the history:

```sh
git clone --depth 1 https://github.com/devilr33f/CozyGameData.git
```

Only the folders you need, here the tables and the text (`README.md` and `version.json` always come along):

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/devilr33f/CozyGameData.git
cd CozyGameData
git sparse-checkout set ExcelBinOutput TextMap
```

- Most of a full checkout is `BinOutput/`: 576 MB in 29,414 files. The sparse checkout above leaves it out.
- On Windows, a clone in a deep folder can pass the 260-character path limit in `BinOutput/`. Clone into a short path, run `git config --global core.longpaths true` before cloning, or leave `BinOutput/` out.
- The text of a table row, in Python:

```python
import json

def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def text_hash(key):  # for string columns that hold a text key
    h = 0
    for b in key.encode("utf-8"):
        h = (h * 31 + b) & 0xFFFFFFFF
    return h

text = load("TextMap/TextMapEN.json")
for row in load("ExcelBinOutput/BBuffCfg.json"):
    print(row.get("id", 0), text.get(str(row.get("textid_buffname", 0))))
print(text.get(str(text_hash("ActivityBanner_BeforeStart"))))
```

## Known key collisions

The client finds a `BinOutput/` file by a 32-bit key of its path. In this snapshot, these files share their key with another file of the client's data bundle; each was checked by hand:

| File | Note |
|---|---|
| `BinOutput/Json/Performance/11010082304.json` | key b2cc37ff shared with a Japanese PerformLipData file |
| `BinOutput/Json/Performance/11010133056.json` | key 07092998 shared with a binary lip-sync blob in a later shard |

Tools that read the bundle themselves and keep the last entry per key get another file, or none, at these paths; the files here match their paths. A new collision stops the automatic publish until someone checks it.

## Disclaimer & DMCA

This repository is provided strictly for non-commercial reference, research, and community wiki/tooling purposes. It is not an official distribution and contains no executable code, media assets, or proprietary binaries.

If you are a copyright holder or authorized representative and believe any content in this repository infringes your rights, please contact **`dmca [at] starcove [dot] wiki`** (replace `[at]` with `@` and `[dot]` with `.`) with details of the material in question, and it will be promptly reviewed and removed upon request.
