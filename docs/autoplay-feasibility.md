# Autoplay feasibility

MaaPetit is **AGPL-3.0-only**. BetterGI (babalae, GPL-3.0) can be combined with it:
AGPL-3.0 section 13 allows linking with GPL-3.0, and the ported file stays under GPL-3.0.
The derived steering law is only in `agent/quest/track_steer.py`. Map matching, teleport
graphs, and Genshin's skip-button clicker were not copied.

## What the game already gives us

Official PC binds, from in-game Settings screens recorded in `agent/game_keys.py` (not guessed):

| Action | Default |
| --- | --- |
| Move | W A S D |
| Jump / climb | Space |
| Interact and advance dialogue | F (`交互／拾取` and `跳过／推进对话` are the same key) |
| Camera | Mouse look. There is no camera key. Sprint is the right mouse button. |
| Map | M |
| Show cursor | Alt |

The English client draws two readable things on the world view:

- Top-left tracker: quest title and objective in white or yellow (OCR region `16,36,460×150`).
- A yellow ring (about 40 px across, HSV near 25, 141, 255) with a dark inner band and a light center, plus a pale arrow just outside the ring that points at the quest. A distance label under it is optional.

MaaPetit already follows a different marker for neighbors: the map's cyan bullseye
(`agent/navigation/beacon_nav.py`), with W held, mouse `relative_camera`, sprint, and jump.
That path is for a named neighbor, not for the story marker.

`data/CozyGameData` does not contain walkable world coordinates for these steps. Quest rows
such as `BNpcDesignQuestCfg` and `BDailyMissionGroupCfg` store text ids, NPC ids, and stage
ids. They do not store an XYZ the agent can path to. Following the on-screen ring does not
need that dump.

## What was adapted from BetterGI

From `BetterGenshinImpact/GameTask/AutoSkip/AutoTrackTask.cs`, method
`MakeBlueTrackPointDirectlyAbove` (GPL-3.0, main branch):

- Turn the camera by `(marker_x - screen_center) / 8` pixels.
- If that step would be smaller than 10 px but not zero, use 10 px.
- Hold forward only when the nudge is zero or has just changed sign (the aim crossed the marker).
- Treat the marker as aimed when the nudge is under 50 px and the marker is vertically near mid-screen.

Not ported, on purpose:

- `AutoTrackPathTask.cs` minimap matching and teleport-to-nearest-waypoint. Petit Planet has no
  equivalent position feed in this dump, and Genshin's map templates do not apply.
- `AutoSkipTrigger.cs`. Genshin skips by clicking a skip widget. Petit Planet advances with the
  skip key (F by default). Auto Quest reuses the Resident Assist dialogue detector and reads every
  conversation through (`agent/quest/dialogue.py`): it advances plain lines and always answers
  choices, whatever the assist settings say. A choice counts only after three reads over about
  half a second with no `[F]` interact pill on screen. Story answers go before neighbor or shop
  menu items, and a menu that is still there after two picks gets the next option.

## Prototype: Auto Quest (experimental)

Task `follow_quest`, unchecked by default, group "Fishing & Cooking". Action
`maapetit.follow_quest_marker`.

Each objective:

1. OCR the top-left tracker and keep the step under the title (`Talk to Mobai…`),
   dropping the ping (`134ms`) and the quest title. If that step names a neighbor
   from `BNpcCfg` / TextMap (English, Simplified Chinese, Traditional Chinese, or
   Japanese, with a fuzzy English match), call `navigate_to_named_neighbor` — the
   same map-tracking path as Nav_CustomNpc. That follower tracks the cyan map
   bullseye (`nav/beacon_bullseye.png`), not the yellow quest ring.
   A new objective is used only when two reads in a row agree. Scraps (one CJK
   character, fewer than three Latin letters, `Task complete!`) are read again, and
   while the HUD is hidden (cutscene) the task waits. The map is skipped when the
   prompt already names the neighbor, the beacon label reads 3 m or less, or the
   same neighbor was just talked to. Map navigation counts two beacon labels of
   2 m or less as arrival, and a timeout next to the neighbor still goes to the talk.
2. On arrival, press F once the prompt names the target, read the conversation through
   (advance lines, answer choices), then read the tracker again.
3. If no neighbor matches, open the map, press Track on the active quest (or click
   the quest pin: the roundest gold ring with a hollow middle, not the largest yellow
   area), close the map, and follow that same cyan beacon.
4. If the map has no quest track, color-find the yellow ring
   (`agent/quest/marker_vision.py`): light center, pale arrow, hue about 20–32.
   The tracker panel and the corner HUD icons are masked out.
5. If the ring is missing, yaw 45° (360 px), 8 times, then stop. The sweep log
   stops at 8/8. Each tick logs found/center/radius/score/arrow.
6. If the ring is clamped to a screen edge, yaw toward that edge. Otherwise follow
   the arrow when it is not pointing ahead, and use the BetterGI nudge once it is.
7. Hold W once the aim has settled. OCR the label under the ring when it is present.
   Press F at about 2 m or when the `[F]` keycap template matches.
8. If a dialogue is showing, read it through: advance lines with the skip key and answer
   choices. Auto Quest never stops on a choice.
9. Re-read the top-left tracker and log it.
10. If the distance does not drop by 0.4 m over 4 seconds, sidestep, then jump, then stop after
    three tries. The whole task stops at 600 seconds (`timeout`) or 6 interacts. A talk
    that has started may run up to 25 seconds past that.

## What still needs a capture from the English client

- `resource/image/quest/marker_yellow_en.png`: the ring itself, if color detection false-hits
  on other yellow UI. The detector uses the measured ring, light center, and arrow.
- The distance label is optional. The parser still accepts `5m` and `12.5 m` when it is there.
- Turn on **Save marker debug frames** on the Auto Quest task to write `debug/quest/*.png`
  and `*-mask.png` when the ring is never found.
- Confirm F both talks to the NPC and advances a line with no choices. That is what the
  recorded key list says; a rebound key is read from the GameKeys pipeline when the user set one.
- The cooking, pickup, rhythm, and stamina templates in
  `docs/english-client/template-checklist.md` are separate from this task.
