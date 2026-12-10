import rawGameText from '@resource-data/game_text.json';
import type { SupportedLanguage } from '@/i18n';
import { normalizeFishLookupName } from '@/utils/fishRarity';
import { MATERIAL_PRICES } from '@/utils/materialPrices';

type GameTextLanguage = 'en' | 'ja' | 'zh_tw';

const gameTextEntries = (
  rawGameText as unknown as { entries: Record<string, Partial<Record<GameTextLanguage, string[]>>> }
).entries;

const AQUATIC = MATERIAL_PRICES.filter((item) => item.category === 'aquatic');

const FISH_PRICE_MAP = (() => {
  const map = new Map<string, number>();
  const add = (raw: string | undefined, price: number) => {
    const trimmed = raw?.trim();
    if (!trimmed) return;
    map.set(trimmed, price);
    map.set(trimmed.toLowerCase(), price);
  };
  for (const item of AQUATIC) {
    const price = item.sellPrices[0];
    if (!(price > 0)) continue;
    add(item.name, price);
    const translations = gameTextEntries[item.name];
    for (const lang of ['en', 'ja', 'zh_tw'] as const) {
      for (const name of translations?.[lang] ?? []) add(name, price);
    }
  }
  return map;
})();

/** One-star sell price from `resource/data/material_prices.json`, matched by any client-language fish name. */
export function lookupFishSellPrice(name: string): number | null {
  const trimmed = name.trim();
  if (!trimmed) return null;
  const normalized = normalizeFishLookupName(trimmed);
  return (
    FISH_PRICE_MAP.get(trimmed) ??
    (normalized ? FISH_PRICE_MAP.get(normalized) : undefined) ??
    FISH_PRICE_MAP.get(trimmed.toLowerCase()) ??
    null
  );
}

function gameTextLanguage(language: SupportedLanguage): GameTextLanguage | null {
  switch (language) {
    case 'zh-CN':
      return null;
    case 'zh-TW':
      return 'zh_tw';
    case 'ja-JP':
      return 'ja';
    case 'en-US':
    case 'ko-KR':
      return 'en';
    default: {
      const unhandled: never = language;
      return unhandled;
    }
  }
}

/** Ledger fish names are Simplified Chinese; show the official name for the UI language when known. */
export function localizeFishName(name: string, language: SupportedLanguage): string {
  const target = gameTextLanguage(language);
  if (!target) return name;
  const key = normalizeFishLookupName(name) || name.trim();
  return gameTextEntries[key]?.[target]?.[0] ?? name;
}
