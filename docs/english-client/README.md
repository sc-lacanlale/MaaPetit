# English (and other non-Chinese) client support

MaaPetit's recognition was written against the Simplified Chinese client. This branch adds the
official wording of other client languages next to the Chinese keywords, without removing anything.

## How it works

1. `tools/textmap_lookup.py` collects every Chinese string MaaPetit matches on screen
   (OCR `expected` lists in `resource/pipeline/*.json` and Chinese literals in `agent/**/*.py`,
   skipping log messages, f-strings and docstrings) and looks each one up in the game's TextMap
   (`data/CozyGameData/TextMap`).
2. Exact matches, plus hand-checked entries from `tools/game_text_overrides.json`, are written to
   `resource/data/game_text.json`: `{"entries": {"活动中心": {"en": ["Event Center"], "zh_tw": [...], "ja": [...]}}}`.
   Only languages the bundled PaddleOCR model can read are generated (EN, CHT, JP).
3. `agent/game_text.py` loads the table. `Runtime.find_text` / `click_text` try each Chinese
   pattern first, then its translations, so the ~170 existing call sites work unchanged.
   Code that inspects raw OCR hits uses `text_has` / `text_has_any` instead of `kw in text`.
4. Latin variants match case-insensitively on word boundaries (`Go` never matches `Good`,
   `Claim` never matches `Claimed`), with a space-insensitive fallback for 6+ letter variants
   because the OCR often drops spaces in English.
5. `MAAPETIT_GAME_TEXT_LANGS=en` (comma-separated) limits matching to specific languages.

Safety lists (purchase / top-up / exit / forbidden buttons) are expanded too, and the overrides
remove ambiguous TextMap renderings that would be unsafe (e.g. `兑换` → `Claim`, `关闭` → `Off`,
`领取` → `Accept`).

## Regenerate

```
python tools/textmap_lookup.py --write-table --report docs/english-client/textmap-coverage.md
python tools/textmap_lookup.py --lookup 活动中心 领取全部     # all 15 languages for given strings
```

## Coverage

See `textmap-coverage.md` for the raw TextMap classification (regenerated counts: 1077 extracted
strings, 475 exact, 58 exact with several English renderings, 238 only inside longer strings,
297 not in TextMap, 9 regexes). The runtime table grew from 581 entries to 600 after hand-checked
overrides for real UI fragments (network errors, restart prompts, eat confirm, backpack full,
line snap). Many remaining "missing" strings are MaaPetit's own option labels.

## Image templates that still show Chinese text

These need English crops from the global client (same size and position, 1280x720 reference):

| Template | Chinese | English (TextMap) | Used by |
| --- | --- | --- | --- |
| `resource/image/exploration/cook_explore_btn.png` | 探索菜肴 | Discover Recipe | auto-cooking (`cooking_vision.py`) |
| `resource/image/exploration/cook_start_btn.png` | 开始烹饪 | Cook | auto-cooking |
| `resource/image/exploration/cook_hq_title.png` | 本次烹饪会使用高品质的食材，是否确认？ | You're about to cook with high-quality ingredients for this dish. Continue? | auto-cooking |
| `resource/image/exploration/cook_hq_cancel.png` | 取消 | Cancel | auto-cooking |
| `resource/image/exploration/cook_reward_title.png` | 获得物品 | Item Obtained | auto-cooking |
| `resource/image/exploration/cook_reward_continue.png` | 点击屏幕继续 | Click to continue | auto-cooking |
| `resource/image/exploration/food_no_stamina.png` | 没有力气… | You can't use tools when you're out of Strength. | auto-eat (`food_vision.py`) |
| `resource/image/exploration/pickup_text.png` | 拾取 | Pick Up | auto-pickup (`daily/exploration.py`) |
| `resource/image/rhythm/banner_listen.png` | 记住当前动作 | Remember this move | rhythm challenge (`rhythm_vision.py`) |
| `resource/image/rhythm/banner_play.png` | 一起跳！ | Let's Dance! | rhythm challenge |

## Template variants

Text templates stay at their Chinese filenames. A sibling `name_en.png` (also `_zh_tw`, `_ja`)
is tried only after the Chinese crop misses, and a larger English crop may search a wider
window. Chinese matching is unchanged when the extra file is absent. Capture sizes and ROIs
are in `template-checklist.md`.

## Logs

When MXU sets `PI_CLIENT_LANGUAGE` to `en_us` (also `ja_jp` / `ko_kr`, which use the English
interface file), agent log lines are shown in English. Templates live in
`resource/i18n/agent_log_en.json`. `zh_cn` / `zh_tw` and an unset variable keep the Chinese
line. Task names come from `resource/i18n/en_us.json`.

Language preference `system` uses the Windows display language when the desktop shell can
read it, otherwise the browser's primary language. A locale that is not Chinese, Japanese,
or Korean becomes English. English interface text does not fall back to `zh_cn.json`.

## Not done yet

- The image crops in `template-checklist.md` (nobody has captured the English client here).
- Launcher and account-login text that is not in TextMap (`登录`, `发现新版本`, `密码登录`).
- Gift-code result messages come partly from the server and should be confirmed on the client.
- Some desktop screens are still hardcoded Chinese (route editor, wardrobe, fishing report,
  blessing pages, and a few settings dialogs). They do not go through `resource/i18n`.
