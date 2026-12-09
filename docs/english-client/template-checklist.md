# English template capture checklist

Reference frame is **1280×720** after MaaPetit normalizes the window. Save PNGs next to the
Chinese file. The Chinese crop is tried first; `*_en.png` is used only when that match misses.
A crop that does not fit the listed region is searched in a larger window centered on it, so
the English file may be wider than the Chinese one. Keep the same height band when you can.

| File to add | What the English client shows | Chinese crop | Search region (x, y, w, h) |
| --- | --- | --- | --- |
| `resource/image/exploration/cook_explore_btn_en.png` | **Discover Recipe** | 180×42 | 1030, 632, 230, 72 |
| `resource/image/exploration/cook_start_btn_en.png` | **Cook** | 180×42 | 1030, 632, 230, 72 |
| `resource/image/exploration/cook_hq_title_en.png` | **You're about to cook with high-quality ingredients for this dish. Continue?** | 364×32 | 410, 118, 460, 62 (the sentence is longer; a wider crop is OK) |
| `resource/image/exploration/cook_hq_cancel_en.png` | **Cancel** | 198×40 | 400, 548, 260, 78 |
| `resource/image/exploration/cook_reward_title_en.png` | **Item Obtained** (gold title) | 80×29 | 545, 130, 195, 85 |
| `resource/image/exploration/cook_reward_continue_en.png` | **Click to continue** | 102×21 | 530, 620, 220, 80 |
| `resource/image/exploration/food_no_stamina_en.png` | Strength toast. TextMap: **You can't use tools when you're out of Strength.** The Chinese crop is only the short phrase. | 66×24 | 380, 136, 520, 108. Stay inside this box; it is not expanded. |
| `resource/image/exploration/pickup_text_en.png` | **Pick Up** on the charcoal `[F]` pill. Leave about 22 px of dark pill to the right of the last glyph, same idea as the 80×34 Chinese file. | 80×34 | A 220×52 strip beside the F key. Wider than 220 or taller than 52 will not match. |
| `resource/image/rhythm/banner_listen_en.png` | **Remember this move** | 256×46 | 504, 176, 272, 58 |
| `resource/image/rhythm/banner_play_en.png` | **Let's Dance!** | 148×46 | 552, 176, 164, 58 |

Not in this list: key icons (`interact_f`, `food_z_key`), host poses, fishing icons, and leaf
decorations. Those pixels do not contain Chinese words.

Still needed for Auto Quest, and not shipped:

| File | What to crop |
| --- | --- |
| `resource/image/quest/marker_yellow_en.png` | The round yellow ring with the black center, plus a little transparent or flat margin. Optional. Color detection runs until this exists. |
| A sample of the top-left tracker | White title and yellow objective, for example **First-Day Dinner** / **Talk to Mobai to start the dinner party**. OCR uses the region 16, 36, 460, 150; no template required. |

Other images under `resource/image/` were checked by size. The ten rows above are the ones
whose Chinese crops contain UI words.
