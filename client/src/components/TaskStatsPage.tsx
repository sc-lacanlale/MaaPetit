import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import i18n from '@/i18n';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import clsx from 'clsx';
import { toast } from 'sonner';
import {
  ArrowLeft,
  Award,
  BarChart3,
  CalendarHeart,
  Clock,
  Fish,
  RefreshCw,
  Search,
  Sparkles,
} from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { useExplorationStore } from '@/services/explorationService';
import { apiGet, apiPost } from '@/utils/backendApi';
import { isTauri } from '@/utils/paths';
import {
  calcCatchesPerHour,
  FishingReportPanel,
  FishRarityBadge,
  MODE_META,
  RadiantBadge,
  type FishingMode,
  type FishingStatsResponse,
} from './FishingReportPanel';
import {
  countFishMapByRarity,
  FISH_RARITY_META,
  getFishRarity,
  raritySortRank,
  type FishRarity,
} from '@/utils/fishRarity';
import { Segmented } from './ui/FeaturePage';

const MODE_ORDER: readonly FishingMode[] = ['coastal', 'bazaar_bridge', 'spot', 'assist'];
const MODE_TEXT = {
  spot: { label: 'taskStats.modeSpot', short: 'taskStats.modeSpotShort', desc: 'taskStats.modeSpotDesc' },
  coastal: { label: 'taskStats.modeCoastal', short: 'taskStats.modeCoastalShort', desc: 'taskStats.modeCoastalDesc' },
  bazaar_bridge: { label: 'taskStats.modeBazaar', short: 'taskStats.modeBazaarShort', desc: 'taskStats.modeBazaarDesc' },
  assist: { label: 'taskStats.modeAssist', short: 'taskStats.modeAssistShort', desc: 'taskStats.modeAssistDesc' },
} as const satisfies Record<FishingMode, { label: string; short: string; desc: string }>;
type SpeciesRarityFilter = 'all' | 'rare' | 'gold' | 'purple' | 'radiant';

function formatCount(value: number): string {
  return value.toLocaleString(i18n.language);
}

function formatStatsDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  if (safe < 60) return i18n.t('taskStats.seconds', { n: safe });
  const hours = Math.floor(safe / 3600);
  const minutes = Math.max(1, Math.round((safe % 3600) / 60));
  if (hours === 0) return i18n.t('taskStats.minutes', { n: minutes });
  return i18n.t('taskStats.hoursMinutes', { hours, minutes });
}

function formatStatsDateTime(iso?: string | null): string {
  if (!iso) return i18n.t('taskStats.noRecord');
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(i18n.language, { hour12: false });
}

function companionDays(firstIso?: string | null, activeDaysCount = 0): number {
  if (!firstIso) return activeDaysCount;
  const start = new Date(firstIso);
  if (Number.isNaN(start.getTime())) return activeDaysCount;
  const diffDays = Math.floor((Date.now() - start.getTime()) / (24 * 3600 * 1000)) + 1;
  return Math.max(1, activeDaysCount, diffDays);
}

export function TaskStatsPage({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const anyTaskRunning = useAppStore((state) => state.instances.some((inst) => inst.isRunning));
  const assistRunning = useExplorationStore((state) => state.enabled && state.status === 'running');
  const liveActive = anyTaskRunning || assistRunning;

  const [activeTab, setActiveTab] = useState<'daily' | 'overview'>('daily');
  const [data, setData] = useState<FishingStatsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [clearing, setClearing] = useState(false);
  const [error, setError] = useState('');
  const [speciesQuery, setSpeciesQuery] = useState('');
  const [speciesSort, setSpeciesSort] = useState<'count' | 'rarity' | 'recent'>('count');
  const [speciesRarityFilter, setSpeciesRarityFilter] = useState<SpeciesRarityFilter>('all');

  const loadStats = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const res = isTauri()
        ? await invoke<FishingStatsResponse>('get_fishing_stats', { accountKey: null })
        : await apiGet<FishingStatsResponse>('/fishing-stats');
      setData(res);
      setError('');
    } catch (err) {
      setError(String(err));
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  const handleClear = useCallback(async () => {
    setClearing(true);
    try {
      const res = isTauri()
        ? await invoke<FishingStatsResponse>('clear_fishing_stats', { accountKey: null })
        : await apiPost<FishingStatsResponse>('/fishing-stats/clear', {});
      setData(res);
      setError('');
      toast.success(t('taskStats.cleared'));
    } catch (err) {
      toast.error(t('taskStats.clearFailed', { error: String(err) }));
    } finally {
      setClearing(false);
    }
  }, [t]);

  useEffect(() => {
    void loadStats();
    if (!isTauri()) return;
    let dispose: (() => void) | undefined;
    void listen('fishing-stats-changed', () => {
      void loadStats(true);
    }).then((fn) => {
      dispose = fn;
    });
    return () => dispose?.();
  }, [loadStats]);

  // 钓鱼任务或常驻辅助运行中时每 5 秒轻量刷新一次，实时展示最新渔获
  useEffect(() => {
    if (!liveActive) return;
    const timer = window.setInterval(() => {
      void loadStats(true);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [liveActive, loadStats]);

  const totals = data?.stats?.totals;
  const totalCatches = totals?.total_catches ?? 0;
  const totalCasts = totals?.total_casts ?? 0;
  const totalGold = totals?.total_gold_catches ?? 0;
  const totalRadiant = totals?.total_radiant_catches ?? 0;
  const totalNew = totals?.total_new_catches ?? 0;
  const totalDuration = totals?.total_duration_secs ?? 0;
  const totalSessions = totals?.total_sessions ?? 0;
  const activeDays = totals?.active_days ?? 0;
  const bestCph = totals?.best_catches_per_hour ?? 0;
  const avgCph = calcCatchesPerHour(totalCatches, totalDuration);
  const catchRate = totalCasts > 0 ? Math.round((totalCatches / totalCasts) * 100) : 0;
  const goldRate = totalCatches > 0 ? Math.round((totalGold / totalCatches) * 100) : 0;
  const daysWithUser = companionDays(totals?.first_recorded_at, activeDays);

  const allSpeciesRows = useMemo(() => {
    return Object.entries(totals?.fish ?? {}).map(([name, info]) => ({
      name,
      count: info.count ?? 0,
      radiantCount: info.radiant_count ?? 0,
      lastCaughtAt: info.last_caught_at ?? null,
      rarity: getFishRarity(name, info.rarity) as FishRarity,
    }));
  }, [totals?.fish]);

  const raritySummary = useMemo(() => {
    let goldCount = 0;
    let purpleCount = 0;
    let goldSpecies = 0;
    let purpleSpecies = 0;
    for (const item of allSpeciesRows) {
      if (item.rarity === 'gold') {
        goldCount += item.count;
        goldSpecies += 1;
      } else if (item.rarity === 'purple') {
        purpleCount += item.count;
        purpleSpecies += 1;
      }
    }
    return {
      goldCount: Math.max(goldCount, totals?.total_gold_rarity_catches ?? 0),
      purpleCount: Math.max(purpleCount, totals?.total_purple_catches ?? 0),
      goldSpecies,
      purpleSpecies,
    };
  }, [allSpeciesRows, totals?.total_gold_rarity_catches, totals?.total_purple_catches]);

  const speciesRows = useMemo(() => {
    const query = speciesQuery.trim().toLowerCase();
    const filtered = allSpeciesRows.filter((item) => {
      if (speciesRarityFilter === 'rare' && item.rarity === 'normal') return false;
      if (speciesRarityFilter === 'gold' && item.rarity !== 'gold') return false;
      if (speciesRarityFilter === 'purple' && item.rarity !== 'purple') return false;
      if (speciesRarityFilter === 'radiant' && item.radiantCount <= 0) return false;
      if (query && !item.name.toLowerCase().includes(query)) return false;
      return true;
    });
    return filtered.sort((a, b) => {
      if (speciesSort === 'rarity') {
        const ra = raritySortRank(a.rarity);
        const rb = raritySortRank(b.rarity);
        if (ra !== rb) return ra - rb;
      } else if (speciesSort === 'recent') {
        const ta = a.lastCaughtAt ?? '';
        const tb = b.lastCaughtAt ?? '';
        if (tb !== ta) return tb.localeCompare(ta);
      }
      return b.count - a.count || a.name.localeCompare(b.name, 'zh-CN');
    });
  }, [allSpeciesRows, speciesQuery, speciesRarityFilter, speciesSort]);

  const maxSpeciesCount = useMemo(
    () => speciesRows.reduce((maxVal, item) => Math.max(maxVal, item.count), 1),
    [speciesRows],
  );

  const namedTotal = useMemo(
    () => Object.values(totals?.fish ?? {}).reduce((sum, item) => sum + (item.count ?? 0), 0),
    [totals?.fish],
  );

  const modeRarityTotals = useMemo(() => {
    const acc: Record<string, { gold: number; purple: number }> = {};
    for (const dayDoc of Object.values(data?.stats?.days ?? {})) {
      for (const session of dayDoc.sessions ?? []) {
        const mode = String(session.mode || 'spot');
        const bucket = acc[mode] ?? { gold: 0, purple: 0 };
        const rc = countFishMapByRarity(session.fish, session.fish_rarity ?? dayDoc.fish_rarity);
        bucket.gold += Math.max(rc.gold, session.gold_rarity_catches ?? 0);
        bucket.purple += Math.max(rc.purple, session.purple_catches ?? 0);
        acc[mode] = bucket;
      }
    }
    return acc;
  }, [data?.stats?.days]);

  const modeRows = useMemo(() => {
    const map = totals?.by_mode ?? {};
    return MODE_ORDER.map((mode) => {
      const rec = map[mode] ?? {
        sessions: 0,
        completed: 0,
        casts: 0,
        catches: 0,
        gold_catches: 0,
        purple_catches: 0,
        gold_rarity_catches: 0,
        new_catches: 0,
        unidentified_catches: 0,
        eats: 0,
        escaped: 0,
        timeouts: 0,
        duration_secs: 0,
        last_run_at: null,
      };
      const rareCounts = modeRarityTotals[mode] ?? { gold: 0, purple: 0 };
      return {
        mode,
        meta: MODE_META[mode],
        record: rec,
        goldQuality: Math.max(rareCounts.gold, rec.gold_rarity_catches ?? 0),
        purpleQuality: Math.max(rareCounts.purple, rec.purple_catches ?? 0),
        cph: calcCatchesPerHour(rec.catches, rec.duration_secs),
        goldRate: rec.catches > 0 ? Math.round((rec.gold_catches / rec.catches) * 100) : 0,
      };
    });
  }, [modeRarityTotals, totals?.by_mode]);

  return (
    <div className="flex flex-1 min-h-0 flex-col overflow-hidden bg-bg-primary text-text-primary">
      {/* 页面顶栏 */}
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-border bg-bg-secondary px-4">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onClose}
            aria-label={t('taskStats.back')}
            className="rounded-lg p-1.5 hover:bg-bg-hover"
          >
            <ArrowLeft className="h-5 w-5 text-text-secondary" />
          </button>
          <BarChart3 className="h-5 w-5 text-accent" />
          <h1 className="text-base font-semibold text-text-primary">{t('taskStats.title')}</h1>
          {liveActive && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-accent/15 px-2 py-0.5 text-[11px] font-medium text-accent">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
              {t('taskStats.live')}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <Segmented
            label={t('taskStats.viewLabel')}
            value={activeTab}
            onChange={setActiveTab}
            options={
              [
                ['daily', t('taskStats.daily')],
                ['overview', t('taskStats.overview')],
              ] as const
            }
          />
          {activeTab === 'overview' && (
            <button
              type="button"
              onClick={() => void loadStats()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-bg-primary px-2.5 py-1 text-xs font-medium text-text-secondary transition-colors hover:bg-bg-hover"
            >
              <RefreshCw className={clsx('h-3.5 w-3.5', loading && 'animate-spin')} />
              <span>{t('aggregator.refresh')}</span>
            </button>
          )}
        </div>
      </div>

      {/* 主滚动区域 */}
      <div className="flex-1 overflow-y-auto p-6">
        {activeTab === 'daily' ? (
          <div className="mx-auto max-w-5xl">
            <FishingReportPanel
              data={data}
              loading={loading}
              error={error}
              onRefresh={() => void loadStats()}
              onClear={handleClear}
              clearing={clearing}
            />
          </div>
        ) : (
          <div className="mx-auto max-w-5xl space-y-5">
            {/* 累计里程碑卡片 */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-border bg-bg-secondary p-4">
                <div className="flex items-center gap-2 text-xs text-text-muted">
                  <Fish className="h-4 w-4 text-accent" />
                  <span>{t('taskStats.totalCatches')}</span>
                </div>
                <div className="mt-2 text-2xl font-bold tabular-nums text-text-primary">
                  {formatCount(totalCatches)}{' '}
                  <span className="text-sm font-normal text-text-secondary">{t('taskStats.fishUnit')}</span>
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-x-1.5 text-xs text-text-muted">
                  <span className={clsx('font-medium', FISH_RARITY_META.gold.textClass)}>
                    {t('taskStats.goldCount', { value: formatCount(raritySummary.goldCount) })}
                  </span>
                  <span>·</span>
                  <span className={clsx('font-medium', FISH_RARITY_META.purple.textClass)}>
                    {t('taskStats.purpleCount', { value: formatCount(raritySummary.purpleCount) })}
                  </span>
                  <span>·</span>
                  <span className="font-medium text-fuchsia-700 dark:text-fuchsia-300">
                    {t('taskStats.radiantCount', { value: formatCount(totalRadiant) })}
                  </span>
                  {totalGold > 0 && (
                    <>
                      <span>·</span>
                      <span>
                        {t('taskStats.goldBorder', { value: formatCount(totalGold), percent: goldRate })}
                      </span>
                    </>
                  )}
                  {totalNew > 0 && (
                    <>
                      <span>·</span>
                      <span>{t('taskStats.newDex', { count: totalNew })}</span>
                    </>
                  )}
                </div>
              </div>

              <div className="rounded-xl border border-border bg-bg-secondary p-4">
                <div className="flex items-center gap-2 text-xs text-text-muted">
                  <Clock className="h-4 w-4 text-accent" />
                  <span>{t('taskStats.durationTitle')}</span>
                </div>
                <div className="mt-2 text-2xl font-bold tabular-nums text-text-primary">
                  {formatStatsDuration(totalDuration)}
                </div>
                <div className="mt-1 text-xs text-text-muted">
                  {avgCph > 0
                    ? t('taskStats.avgBest', {
                        avg: t('taskStats.perHour', { count: avgCph }),
                        best: bestCph > 0 ? t('taskStats.perHour', { count: bestCph }) : '—',
                      })
                    : t('taskStats.durationHint')}
                </div>
              </div>

              <div className="rounded-xl border border-border bg-bg-secondary p-4">
                <div className="flex items-center gap-2 text-xs text-text-muted">
                  <CalendarHeart className="h-4 w-4 text-accent" />
                  <span>{t('taskStats.sessionsTitle')}</span>
                </div>
                <div className="mt-2 text-2xl font-bold tabular-nums text-text-primary">
                  {formatCount(totalSessions)}{' '}
                  <span className="text-sm font-normal text-text-secondary">{t('taskStats.sessionUnit')}</span>
                </div>
                <div className="mt-1 text-xs text-text-muted">
                  {activeDays > 0
                    ? t('taskStats.sessionDetail', { days: daysWithUser, active: activeDays, rate: catchRate })
                    : t('taskStats.sessionEmpty')}
                </div>
              </div>

              <div className="rounded-xl border border-border bg-bg-secondary p-4">
                <div className="flex items-center gap-2 text-xs text-text-muted">
                  <Award className="h-4 w-4 text-accent" />
                  <span>{t('taskStats.speciesTitle')}</span>
                </div>
                <div className="mt-2 text-2xl font-bold tabular-nums text-text-primary">
                  {Object.keys(totals?.fish ?? {}).length}{' '}
                  <span className="text-sm font-normal text-text-secondary">{t('taskStats.speciesUnit')}</span>
                </div>
                <div className="mt-1 text-xs text-text-muted">
                  {namedTotal > 0 ? (
                    <span className="inline-flex flex-wrap items-center gap-x-1.5">
                      <span className={clsx('font-medium', FISH_RARITY_META.gold.textClass)}>
                        {t('taskStats.goldSpecies', { count: raritySummary.goldSpecies })}
                      </span>
                      <span>·</span>
                      <span className={clsx('font-medium', FISH_RARITY_META.purple.textClass)}>
                        {t('taskStats.purpleSpecies', { count: raritySummary.purpleSpecies })}
                      </span>
                      <span>·</span>
                      <span>{t('taskStats.namedCount', { value: formatCount(namedTotal) })}</span>
                    </span>
                  ) : (
                    t('taskStats.speciesEmpty')
                  )}
                </div>
              </div>
            </div>

            {/* 鱼种累计排行榜 */}
            <div className="rounded-xl border border-border bg-bg-secondary p-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-sm font-semibold text-text-primary">{t('taskStats.leaderboard')}</h2>
                  <p className="mt-0.5 text-xs text-text-muted">
                    {t('taskStats.leaderboardHint')}
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-text-muted" />
                    <input
                      type="text"
                      value={speciesQuery}
                      onChange={(e) => setSpeciesQuery(e.target.value)}
                      placeholder={t('taskStats.searchPlaceholder')}
                      className="w-36 rounded-lg border border-border bg-bg-primary py-1 pl-8 pr-2.5 text-xs text-text-primary outline-none focus:border-accent"
                    />
                  </div>
                  <Segmented
                    label={t('taskStats.filterLabel')}
                    value={speciesRarityFilter}
                    onChange={setSpeciesRarityFilter}
                    options={
                      [
                        ['all', t('taskStats.filterAll')],
                        ['rare', t('taskStats.filterRare')],
                        ['gold', t('taskStats.filterGold')],
                        ['purple', t('taskStats.filterPurple')],
                        ['radiant', t('taskStats.filterRadiant')],
                      ] as const
                    }
                  />
                  <Segmented
                    label={t('taskStats.sortLabel')}
                    value={speciesSort}
                    onChange={setSpeciesSort}
                    options={
                      [
                        ['count', t('taskStats.sortCount')],
                        ['rarity', t('taskStats.sortRarity')],
                        ['recent', t('taskStats.sortRecent')],
                      ] as const
                    }
                  />
                </div>
              </div>

              {loading && !data ? (
                <div className="py-10 text-center text-sm text-text-muted">{t('taskStats.loading')}</div>
              ) : speciesRows.length === 0 ? (
                <div className="mt-4 rounded-lg border border-dashed border-border bg-bg-primary/40 p-6 text-center text-xs text-text-muted">
                  <Sparkles className="mx-auto mb-2 h-6 w-6 text-text-muted/60" />
                  <p>
                    {speciesQuery || speciesRarityFilter !== 'all'
                      ? t('taskStats.noFilterMatch')
                      : t('taskStats.noSpecies')}
                  </p>
                </div>
              ) : (
                <div className="mt-4 divide-y divide-border">
                  {speciesRows.map((row, idx) => {
                    const sharePct =
                      namedTotal > 0 ? Math.round((row.count / namedTotal) * 1000) / 10 : 0;
                    const barPct =
                      namedTotal > 0
                        ? Math.min(100, Math.max(3, Math.round((row.count / maxSpeciesCount) * 100)))
                        : 0;
                    const rareMeta = row.rarity !== 'normal' ? FISH_RARITY_META[row.rarity] : null;
                    return (
                      <div key={row.name} className="py-3 first:pt-0 last:pb-0">
                        <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                          <div className="flex items-center gap-2">
                            <span className="w-6 text-xs font-semibold tabular-nums text-text-muted">
                              #{idx + 1}
                            </span>
                            <FishRarityBadge rarity={row.rarity} verbose />
                            <span
                              className={clsx(
                                'font-medium',
                                rareMeta ? rareMeta.textClass : 'text-text-primary',
                              )}
                            >
                              {row.name}
                            </span>
                            <RadiantBadge count={row.radiantCount} />
                          </div>
                          <div className="flex items-center gap-4 text-xs tabular-nums text-text-secondary">
                            <span>
                              <strong
                                className={
                                  rareMeta ? rareMeta.countClass : 'font-semibold text-accent'
                                }
                              >
                                {formatCount(row.count)}
                              </strong>{' '}
                              {t('taskStats.countShare', { percent: sharePct })}
                            </span>
                            <span className="text-text-muted">
                              {t('taskStats.recent', { time: formatStatsDateTime(row.lastCaughtAt) })}
                            </span>
                          </div>
                        </div>
                        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-bg-tertiary">
                          <div
                            className={clsx(
                              'h-full rounded-full transition-all',
                              rareMeta ? rareMeta.barClass : 'bg-accent',
                            )}
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* 分模式效率对比 */}
            <div className="rounded-xl border border-border bg-bg-secondary p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-text-primary">{t('taskStats.modeCompare')}</h2>
                  <p className="mt-0.5 text-xs text-text-muted">
                    {t('taskStats.modeCompareHint')}
                  </p>
                </div>
                {totals?.first_recorded_at && (
                  <span className="text-xs text-text-muted">
                    {t('taskStats.firstRecorded', { time: formatStatsDateTime(totals.first_recorded_at) })}
                  </span>
                )}
              </div>

              <div className="mt-4 divide-y divide-border rounded-lg border border-border bg-bg-primary px-4">
                {modeRows.map(
                  ({ mode, meta, record, goldQuality, purpleQuality, cph, goldRate: modeGoldRate }) => (
                    <div
                      key={mode}
                      className="flex flex-wrap items-center justify-between gap-3 py-3 text-sm"
                    >
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={clsx('rounded px-1.5 py-0.5 text-[11px] font-medium', meta.tone)}>
                            {t(MODE_TEXT[mode].short)}
                          </span>
                          <span className="font-medium text-text-primary">{t(MODE_TEXT[mode].label)}</span>
                          <span className="rounded-md bg-bg-tertiary px-2 py-0.5 text-xs tabular-nums text-text-secondary">
                            {t('taskStats.runCount', { count: record.sessions })}
                          </span>
                        </div>
                        <p className="mt-0.5 text-xs text-text-muted">{t(MODE_TEXT[mode].desc)}</p>
                      </div>
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs tabular-nums text-text-secondary">
                        <span>
                          {t('taskStats.caught')}{' '}
                          <strong className="font-semibold text-accent">
                            {formatCount(record.catches)}
                          </strong>{' '}
                          {t('taskStats.fishUnit')}
                        </span>
                        {goldQuality > 0 && (
                          <span className={clsx('font-medium', FISH_RARITY_META.gold.textClass)}>
                            {t('taskStats.goldCount', { value: formatCount(goldQuality) })}
                          </span>
                        )}
                        {purpleQuality > 0 && (
                          <span className={clsx('font-medium', FISH_RARITY_META.purple.textClass)}>
                            {t('taskStats.purpleCount', { value: formatCount(purpleQuality) })}
                          </span>
                        )}
                        {(record.radiant_catches ?? 0) > 0 && (
                          <span className="font-medium text-fuchsia-700 dark:text-fuchsia-300">
                            {t('taskStats.radiantCount', { value: formatCount(record.radiant_catches!) })}
                          </span>
                        )}
                        {record.gold_catches > 0 && (
                          <span className="font-medium text-amber-700 dark:text-amber-300">
                            {t('taskStats.goldBorder', { value: record.gold_catches, percent: modeGoldRate })}
                          </span>
                        )}
                        {cph > 0 && <span>{t('taskStats.perHourLong', { count: cph })}</span>}
                        <span>{t('taskStats.durationSpent', { time: formatStatsDuration(record.duration_secs) })}</span>
                        <span className="text-text-muted">
                          {t('taskStats.recent', { time: formatStatsDateTime(record.last_run_at) })}
                        </span>
                      </div>
                    </div>
                  ),
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
