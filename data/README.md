# data/

## CozyGameData/

A plain copy of [devilr33f/CozyGameData](https://github.com/devilr33f/CozyGameData)
(Petit Planet client game data: `ExcelBinOutput/`, `TextMap/` in 15 languages, `BinOutput/`),
upstream commit `d48750ddc4ca6590b1c0c83c4035865b2865247b`, snapshot `6985807-d1788999-r1788999`
(client build 6985807, `live_1.0`; see `CozyGameData/version.json`).
The upstream README is kept unchanged as `CozyGameData/README.md`.

- Copied with the dump author's permission (a friend of the fork owner agreed to it being included).
- The game data itself belongs to HoYoverse / COGNOSPHERE; the upstream README states that no licence
  is granted for it. Keep this in mind before publishing the fork or proposing it upstream.
- Not shipped: `data/` is outside `scripts/release.py`'s `SOURCE_DIRS`, so release packages do not include it.
- Used by `tools/textmap_lookup.py` to generate `resource/data/game_text.json` (the only runtime artefact).

To refresh: replace the folder with a newer export of the upstream repo, then run
`python tools/textmap_lookup.py --write-table --report docs/english-client/textmap-coverage.md`.