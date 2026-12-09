import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Image as ImageIcon, RefreshCw, Search, AlertCircle, Sparkles } from 'lucide-react';
import clsx from 'clsx';
import { toast } from 'sonner';
import i18n from '@/i18n';
import { collectionShareImage } from '@/utils/collectionShareImage';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { collectionSlots as slots, collectionKey as keyOf, getBlessingProgress } from '@/utils/blessingProgress';
import type { ForecastPart } from '@/services/collectionForecast';
import { BlessingForecast, type RainbowPreset } from './BlessingForecast';
import { Card, FeaturePage, Segmented, Stat, StatusBar } from './ui/FeaturePage';

const SUMMARY_URL = 'https://stats.maapetit.cn/v1/summary';
const COLOR_DEFS = [
  { id: 'blue', cp: 0x84dd, fill: '#4f8fe0' },
  { id: 'green', cp: 0x7eff, fill: '#4cae6b' },
  { id: 'purple', cp: 0x7d2b, fill: '#9a6fdc' },
  { id: 'pink', cp: 0x7c89, fill: '#ec7fae' },
  { id: 'yellow', cp: 0x9ec4, fill: '#e6b53c' },
  { id: 'red', cp: 0x7ea2, fill: '#e0625c' },
  { id: 'white', cp: 0x767d, fill: '#d9dde3' },
  { id: 'rainbow', cp: 0x5f69, fill: 'conic-gradient(#e0625c, #e6b53c, #4cae6b, #4f8fe0, #9a6fdc, #e0625c)' },
] as const;
const RAINBOW = String.fromCodePoint(0x5f69);
const COLOR_FILL: Record<string, string> = Object.fromEntries(COLOR_DEFS.map((item) => [String.fromCodePoint(item.cp), item.fill]));
const SLOT_IDS = ['head', 'hands', 'feet'] as const;
const number = (value: number) => value.toLocaleString(i18n.language);
const wan = (value: number) => new Intl.NumberFormat(i18n.language, {
  notation: value >= 10000 ? 'compact' : 'standard',
  maximumFractionDigits: value >= 10000 ? 1 : 0,
}).format(value);
const colorLabel = (name: string) => {
  const item = COLOR_DEFS.find((entry) => String.fromCodePoint(entry.cp) === name);
  return item ? i18n.t(`blessing.color.${item.id}`) : name;
};
const slotLabel = (slot: string) => {
  const index = slots.indexOf(slot);
  return index >= 0 ? i18n.t(`blessing.slot.${SLOT_IDS[index]}`) : slot;
};

function ColorDot({ color, collected, label }: { color: string; collected: boolean; label: string }) {
  return <span role="img" aria-label={label} title={label}
    className={clsx('inline-block h-3.5 w-3.5 shrink-0 rounded-full', collected ? 'ring-1 ring-black/10' : 'border border-dashed border-border-strong')}
    style={collected ? { background: COLOR_FILL[color] ?? 'var(--color-accent)' } : undefined} />;
}

export function BlessingProgressPage({ onClose }: { onClose: () => void }) {
  const { t, i18n: i18nState } = useTranslation();
  const { data, error, loading, refresh } = useAccountStateStore();
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('missing');
  const [community, setCommunity] = useState<{ rate: number; samples: number } | null>(null);
  const snapshot = data?.blessing;
  const progress = useMemo(() => getBlessingProgress(data), [data]);
  const { sets, target, uncertain, rewardPending } = progress;
  const resources = snapshot?.pursuit?.resources;
  const probability = data?.catalog?.probability;
  const rolls = data?.observations?.eureka_rolls;

  useEffect(() => {
    let cancelled = false;
    void fetch(SUMMARY_URL).then((response) => response.ok ? response.json() : null).then((summary: { colors?: { color: string; count: number }[] } | null) => {
      const samples = summary?.colors?.reduce((sum, row) => sum + row.count, 0) ?? 0;
      const rainbow = summary?.colors?.find((row) => row.color === RAINBOW)?.count ?? 0;
      if (!cancelled && samples) setCommunity({ rate: rainbow / samples, samples });
    }).catch(() => { /* The page works offline; only this preset is absent. */ });
    return () => { cancelled = true; };
  }, []);

  const has = (name: string, slot: string, color: string) => progress.owned.has(keyOf({ name, slot, color }));
  const count = (name: string, colors: string[], slot?: string) => (slot ? [slot] : slots)
    .reduce((n, part) => n + colors.filter((color) => has(name, part, color)).length, 0);
  const completeSets = sets.filter((s) => count(s.name, s.colors) === s.colors.length * 3).length;
  const completeParts = sets.reduce((n, s) => n + slots.filter((slot) => count(s.name, s.colors, slot) === s.colors.length).length, 0);
  const rainbowOwned = sets.reduce((n, s) => n + slots.filter((slot) => has(s.name, slot, RAINBOW)).length, 0);
  const rainbowTotal = sets.filter((s) => s.colors.includes(RAINBOW)).length * 3;

  const parts = useMemo<ForecastPart[]>(() => sets.flatMap((s) => slots.map((slot) => {
    const normal = s.colors.filter((color) => color !== RAINBOW);
    return { source: s.source ?? s.name, normalTotal: normal.length,
      normalMissing: normal.filter((color) => !progress.owned.has(keyOf({ name: s.name, slot, color }))).length,
      rainbowMissing: s.colors.includes(RAINBOW) && !progress.owned.has(keyOf({ name: s.name, slot, color: RAINBOW })) };
  })), [sets, progress.owned]);

  const presets = useMemo<RainbowPreset[]>(() => {
    const list: RainbowPreset[] = [];
    const catalogRate = probability?.iridescent ?? 0.054;
    if (community) list.push({ id: 'community', label: i18n.t('blessing.presetCommunity'), rate: community.rate, note: i18n.t('blessing.presetCommunityNote', { value: number(community.samples) }) });
    list.push({ id: 'catalog', label: i18n.t('blessing.presetRumor'), rate: catalogRate, note: i18n.t('blessing.presetRumorNote', { successes: probability?.successes ?? 52, samples: probability?.samples ?? 962 }) });
    list.push({ id: 'low', label: i18n.t('blessing.presetLow'), rate: probability?.scenarios?.[0] ?? 0.0412, note: i18n.t('blessing.presetLowNote') });
    list.push({ id: 'high', label: i18n.t('blessing.presetHigh'), rate: probability?.scenarios?.[2] ?? 0.0697, note: i18n.t('blessing.presetHighNote') });
    if (rolls?.total) list.push({ id: 'own', label: i18n.t('blessing.presetOwn'), rate: Math.max((rolls.colors[RAINBOW] ?? 0) / rolls.total, 0.005), note: i18n.t('blessing.presetOwnNote', { total: rolls.total, rainbow: rolls.colors[RAINBOW] ?? 0 }) });
    return list;
  }, [community, probability, rolls, i18nState.language]);
  // User statistics replace the second-hand figure once they hold more samples than it.
  const defaultPreset = community && community.samples > (probability?.samples ?? 962) ? 'community' : 'catalog';

  const history = useMemo(() => Object.entries(data?.observations?.collection_history ?? {})
    .map(([day, row]) => ({ day, owned: row.owned })).sort((a, b) => a.day.localeCompare(b.day)), [data]);
  const forecastInput = useMemo(() => ({
    parts, bling: resources?.bling ?? 0, particles: resources?.particles ?? 0, duplicates: resources?.duplicates ?? 0,
    embryos: resources?.embryos ?? 0, capacity: resources?.capacity?.[0] ?? progress.owned.size,
    capacityLimit: resources?.capacity?.[1] ?? 1000, decompose: true, blingPerRun: resources?.bling_per_run ?? 80000,
  }), [parts, resources, progress.owned.size]);

  const missingBySource = useMemo(() => {
    const values = new Map<string, number>();
    const rainbow = probability?.iridescent ?? 0.054;
    for (const part of parts) {
      values.set(part.source, (values.get(part.source) ?? 0)
        + part.normalMissing * (1 - rainbow) / part.normalTotal + (part.rainbowMissing ? rainbow : 0));
    }
    return values;
  }, [parts, probability]);
  const nextSource = [...missingBySource].sort((a, b) => b[1] - a[1])[0];
  const needBling = !!resources?.embryos && resources.bling != null && resources.bling < 72000;

  const visible = sets.filter((s) => {
    const owned = count(s.name, s.colors);
    const total = s.colors.length * 3;
    const onlyRainbow = owned < total && slots.every((slot) => s.colors.every((color) => color === RAINBOW || has(s.name, slot, color)));
    return `${s.name} ${s.source}`.includes(search.trim()) && (filter === 'all'
      || filter === 'complete' && owned === total || filter === 'missing' && owned < total || filter === 'rainbow' && onlyRainbow);
  });
  const groups = [...new Set(visible.map((s) => s.source))]
    .sort((a, b) => (missingBySource.get(b ?? '') ?? 0) - (missingBySource.get(a ?? '') ?? 0))
    .map((source) => ({ source, sets: visible.filter((s) => s.source === source) }));
  const updated = snapshot?.record?.updated_at;
  const particleTotal = (resources?.particles ?? 0) + (resources?.duplicates ?? 0) * 300;
  const copyShareImage = async () => {
    try {
      const blob = await collectionShareImage({ owned: progress.owned.size, target, percentage: progress.percentage ?? 0,
        completeSets, totalSets: sets.length, rainbowOwned, rainbowTotal });
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
      toast.success(i18n.t('blessing.shareCopied'));
    } catch {
      toast.error(i18n.t('blessing.shareFailed'));
    }
  };

  return (
    <FeaturePage icon={Sparkles} title={t('blessing.title')} onBack={onClose} actions={<>
        {data?.uid && <span className="text-xs tabular-nums text-text-muted">UID {data.uid}</span>}
        <span className="hidden md:inline text-xs text-text-muted">{updated ? t('blessing.updated', { time: new Date(updated).toLocaleString(i18nState.language, { hour12: false }) }) : t('blessing.noRecord')}</span>
        {progress.known && <button onClick={() => void copyShareImage()}
          className="p-2 rounded-lg hover:bg-bg-hover" title={t('blessing.copyShareTitle')} aria-label={t('blessing.copyShare')}><ImageIcon className="w-4 h-4" /></button>}
        <button onClick={() => void refresh().catch(() => {})} disabled={loading}
          className="p-2 rounded-lg hover:bg-bg-hover disabled:opacity-50" title={t('blessing.refresh')} aria-label={t('blessing.refresh')}><RefreshCw className={clsx('w-4 h-4', loading && 'animate-spin')} /></button>
      </>}>
          {error && <div className="rounded-lg border border-error/30 bg-error/5 p-3 text-xs text-error" role="alert">{t('blessing.readError', { error })}</div>}
          {!error && !progress.known && <div className="rounded-lg border border-border bg-bg-secondary p-3 text-sm text-text-secondary">{loading ? t('blessing.loading') : t('blessing.empty')}</div>}
          {uncertain && <p className="flex items-center gap-1.5 text-xs text-warning"><AlertCircle className="w-3.5 h-3.5" />{t('blessing.uncertain')}</p>}
          {rewardPending && <p className="flex items-center gap-1.5 text-xs text-warning"><AlertCircle className="w-3.5 h-3.5" />{t('blessing.rewardPending')}</p>}

          {progress.known && <StatusBar tone={needBling ? 'warn' : 'ok'} title={needBling ? t('blessing.suggestBling') : nextSource?.[1] ? t('blessing.suggestSource', { name: nextSource[0] }) : t('blessing.colorsDone')}
            detail={needBling ? t('blessing.blingDetail') : nextSource?.[1] ? t('blessing.sourceDetail') : t('blessing.otherRealm')} />}

          <section className="grid gap-3 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,2fr)]">
            <div className="rounded-xl border border-border bg-bg-secondary p-4">
              <p className="text-xs text-text-secondary">{t('blessing.collectedColors')}</p>
              <p className="mt-1 flex items-baseline gap-2"><strong className="text-4xl font-semibold tabular-nums">{progress.known ? progress.owned.size : '—'}</strong>
                <span className="text-sm text-text-secondary tabular-nums">/ {target || '—'}</span>
                <span className="ml-auto text-lg font-semibold tabular-nums text-accent">{progress.percentage ?? '—'}%</span></p>
              <div className="mt-3 h-2 overflow-hidden rounded-full bg-bg-tertiary"><div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${progress.percentage ?? 0}%` }} /></div>
              <dl className="mt-3 grid grid-cols-3 gap-2 text-xs text-text-secondary">
                <div><dt>{t('blessing.partsDone')}</dt><dd className="mt-0.5 text-sm font-medium tabular-nums text-text-primary">{completeParts}/{sets.length * 3}</dd></div>
                <div><dt>{t('blessing.setsDone')}</dt><dd className="mt-0.5 text-sm font-medium tabular-nums text-text-primary">{completeSets}/{sets.length}</dd></div>
                <div><dt>{t('blessing.rainbow')}</dt><dd className="mt-0.5 text-sm font-medium tabular-nums text-text-primary">{rainbowOwned}/{rainbowTotal}</dd></div>
              </dl>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              <Stat label={t('blessing.statBling')} value={resources?.bling == null ? t('blessing.pendingRead') : wan(resources.bling)} detail={resources?.bling == null ? t('blessing.nextUpgradeRead') : t('blessing.upgradeCount', { count: Math.floor(resources.bling / 72000) })} warn={needBling} />
              <Stat label={t('blessing.statParticles')} value={resources?.particles == null ? t('blessing.pendingRead') : wan(particleTotal)} detail={resources?.particles == null ? t('blessing.nextSalvageRead') : t('blessing.maxUpgradeCount', { count: Math.floor(particleTotal / 360) })} />
              <Stat label={t('blessing.statEmbryos')} value={resources ? number(resources.embryos ?? 0) : '—'} detail={t('blessing.embryoDetail')} />
              <Stat label={t('blessing.statDupes')} value={resources ? t('blessing.dupeValue', { value: number(resources.duplicates ?? 0) }) : '—'} detail={t('blessing.dupeDetail')} />
              <Stat label={t('blessing.statWardrobe')} value={resources?.capacity ? `${number(resources.capacity[0])}/${number(resources.capacity[1])}` : t('blessing.pendingRead')} detail={t('blessing.wardrobeDetail')} warn={!!resources?.capacity && resources.capacity[0] >= resources.capacity[1]} />
              <Stat label={t('blessing.statAccountRainbow')} value={rolls?.total ? t('blessing.rainbowTimes', { count: rolls.colors[RAINBOW] ?? 0 }) : '—'}
                detail={rolls?.total ? t('blessing.rainbowDetail', { total: number(rolls.total), rate: ((probability?.iridescent ?? 0.054) * 100).toFixed(1), expected: (rolls.total * (probability?.iridescent ?? 0.054)).toFixed(1) }) : t('blessing.rainbowEmpty')} />
            </div>
          </section>

          {progress.known && <BlessingForecast input={forecastInput} presets={presets} defaultPreset={defaultPreset} history={history} />}

          <section className="space-y-3" aria-label={t('blessing.detailTitle')}>
            <div className="flex flex-wrap items-center gap-3">
              <h2 className="text-sm font-semibold">{t('blessing.detailTitle')}</h2>
              <Segmented label={t('blessing.filterLabel')} value={filter} onChange={setFilter}
                options={[['missing', t('blessing.filterMissing')], ['rainbow', t('blessing.filterRainbow')], ['complete', t('blessing.filterComplete')], ['all', t('blessing.filterAll')]]} />
              <label className="flex items-center gap-2 rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs focus-within:border-accent/50">
                <Search className="w-3.5 h-3.5 text-text-muted" /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder={t('blessing.search')} aria-label={t('blessing.search')} className="w-28 bg-transparent outline-none" />
              </label>
              <div className="ml-auto flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-text-secondary">
                {COLOR_DEFS.map((item) => {
                  const name = String.fromCodePoint(item.cp);
                  const label = colorLabel(name);
                  return <span key={item.id} className="flex items-center gap-1"><ColorDot color={name} collected label={label} />{label}</span>;
                })}
                <span className="flex items-center gap-1"><span className="h-3.5 w-3.5 rounded-full border border-dashed border-border-strong" />{t('blessing.notCollected')}</span>
              </div>
            </div>
            <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-2">
              {groups.map((group) => {
                const all = sets.filter((s) => s.source === group.source);
                const groupCount = all.reduce((n, s) => n + count(s.name, s.colors), 0);
                const groupTarget = all.reduce((n, s) => n + s.colors.length * 3, 0);
                return <Card key={group.source} title={<span className="block truncate">{group.source}</span>} aside={<>
                    {group.source === nextSource?.[0] && !needBling && <span className="rounded-lg bg-accent/10 px-1.5 py-0.5 text-[11px] text-accent">{t('blessing.recommended')}</span>}
                    <span className="text-xs tabular-nums text-text-secondary">{progress.known ? groupCount : '—'} / {groupTarget}</span>
                    <div className="h-1 w-14 overflow-hidden rounded-full bg-bg-tertiary"><div className="h-full rounded-full bg-accent" style={{ width: `${groupCount / groupTarget * 100}%` }} /></div>
                  </>}>
                  <table className="w-full table-fixed text-xs">
                    <thead className="text-text-muted"><tr><th className="w-24 px-3 py-1.5 text-left font-normal">{t('blessing.setColumn')}</th>{slots.map((slot) => <th key={slot} className="py-1.5 font-normal">{slotLabel(slot)}</th>)}</tr></thead>
                    <tbody>{group.sets.map((set) => <tr key={set.name} className="border-t border-border/50 hover:bg-bg-hover/30">
                      <th scope="row" className="truncate px-3 py-2 text-left text-sm font-normal" title={set.name}>{set.name}</th>
                      {slots.map((slot) => <td key={slot} className="py-2"><div className="flex justify-center gap-1">{set.colors.map((color) => {
                        const collected = has(set.name, slot, color);
                        const state = collected ? t('blessing.collected') : progress.known ? t('blessing.notCollected') : t('blessing.unrecorded');
                        return <ColorDot key={color} color={color} collected={collected} label={t('blessing.colorState', { name: set.name, slot: slotLabel(slot), color: colorLabel(color), state })} />;
                      })}</div></td>)}
                    </tr>)}</tbody>
                  </table>
                </Card>;
              })}
            </div>
            {data && !groups.length && <p className="py-6 text-center text-xs text-text-muted">{t('blessing.noMatch')}</p>}
          </section>
    </FeaturePage>
  );
}
