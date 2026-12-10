import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import i18n from '@/i18n';
import {
  CalendarDays,
  ChevronLeft,
  ChevronRight,
  Download,
  Filter,
  Fish,
  Flame,
  RefreshCw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { petitServerDayKey } from '@/stores/accountStateStore';
import {
  countFishMapByRarity,
  FISH_RARITY_META,
  getFishRarity,
  raritySortRank,
  type FishRarity,
} from '@/utils/fishRarity';
import { ConfirmDialog } from './ConfirmDialog';
import { Card, Segmented, Stat } from './ui/FeaturePage';

export type FishingMode = 'spot' | 'coastal' | 'bazaar_bridge' | 'assist';

export interface FishingModeBucket {
  sessions: number;
  completed: number;
  casts: number;
  catches: number;
  gold_catches: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches: number;
  unidentified_catches: number;
  eats: number;
  escaped: number;
  timeouts: number;
  duration_secs: number;
  last_run_at?: string | null;
}

export interface FishingHourlyBucket {
  catches: number;
  active_secs: number;
}

export interface FishingLastCatch {
  time: string;
  name: string;
  rarity?: string | null;
  radiant?: boolean;
  cast_no?: number;
}

export interface FishingSessionEntry {
  id: string;
  session_id: string;
  mode: FishingMode | string;
  started_at: string;
  updated_at?: string | null;
  ended_at?: string | null;
  duration_secs: number;
  status: 'running' | 'completed' | 'stopped' | 'interrupted' | string;
  stop_reason?: string;
  casts: number;
  catches: number;
  gold_catches: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches: number;
  unidentified_catches?: number;
  eats: number;
  escaped: number;
  timeouts: number;
  red_pauses?: number;
  record_harvest?: boolean;
  fish?: Record<string, number>;
  fish_rarity?: Record<string, string>;
  radiant_fish?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: FishingLastCatch | null;
  meta?: Record<string, unknown>;
}

export interface FishingDaySummary {
  sessions?: number;
  completed_sessions?: number;
  casts?: number;
  catches?: number;
  gold_catches?: number;
  purple_catches?: number;
  gold_rarity_catches?: number;
  radiant_catches?: number;
  new_catches?: number;
  unidentified_catches?: number;
  eats?: number;
  escaped?: number;
  timeouts?: number;
  duration_secs?: number;
  by_mode?: Record<string, FishingModeBucket>;
}

export interface FishingDayDoc {
  summary?: FishingDaySummary;
  fish?: Record<string, number>;
  fish_rarity?: Record<string, string>;
  radiant_fish?: Record<string, number>;
  hourly?: Record<string, FishingHourlyBucket>;
  last_catch?: FishingLastCatch | null;
  sessions?: FishingSessionEntry[];
}

export interface FishingTotals {
  first_recorded_at?: string | null;
  active_days: number;
  total_sessions: number;
  completed_sessions: number;
  total_casts: number;
  total_catches: number;
  total_gold_catches: number;
  total_purple_catches?: number;
  total_gold_rarity_catches?: number;
  total_radiant_catches?: number;
  total_new_catches: number;
  total_unidentified_catches: number;
  total_eats: number;
  total_escaped: number;
  total_timeouts: number;
  total_duration_secs: number;
  best_catches_per_hour: number;
  fish?: Record<
    string,
    {
      count: number;
      last_caught_at?: string | null;
      rarity?: string | null;
      radiant_count?: number;
    }
  >;
  by_mode?: Record<string, FishingModeBucket>;
}

export function RadiantBadge({ count }: { count?: number }) {
  const { t } = useTranslation();
  if (count !== undefined && count <= 0) return null;
  return (
    <span
      title={count && count > 1 ? t('fishingReport.radiantTitleMany', { count }) : t('fishingReport.radiantTitle')}
      className="inline-flex shrink-0 items-center rounded border border-warning/40 bg-warning/15 px-1 py-0.5 text-[10px] font-semibold leading-none text-warning"
    >
      {count && count > 1 ? t('fishingReport.radiantMany', { count }) : t('fishingReport.radiant')}
    </span>
  );
}

export function FishRarityBadge({
  rarity,
  verbose = false,
}: {
  rarity: FishRarity;
  verbose?: boolean;
}) {
  const { t } = useTranslation();
  if (rarity === 'normal') return null;
  const meta = FISH_RARITY_META[rarity];
  const label = rarity === 'gold' ? t('fishingReport.goldQuality') : t('fishingReport.purpleQuality');
  const short = rarity === 'gold' ? t('fishingReport.goldShort') : t('fishingReport.purpleShort');
  return (
    <span
      title={label}
      className={clsx(
        'inline-flex shrink-0 items-center rounded px-1 py-0.5 text-[10px] font-bold leading-none',
        meta.badgeClass,
      )}
    >
      {verbose ? label : short}
    </span>
  );
}

export interface FishingStatsAccount {
  key: string;
  uid?: string | null;
  label: string;
  days_count: number;
  updated_at?: string | null;
}

export interface FishingStatsResponse {
  selected_key: string;
  accounts: FishingStatsAccount[];
  stats: {
    schema_version: number;
    scope: string;
    account_key: string;
    updated_at?: string | null;
    totals?: FishingTotals;
    days: Record<string, FishingDayDoc>;
  };
}

const MODE_TONE: Record<FishingMode, string> = {
  spot: 'bg-sky-500/15 text-sky-700 dark:text-sky-300',
  coastal: 'bg-accent/15 text-accent',
  bazaar_bridge: 'bg-purple-500/15 text-purple-700 dark:text-purple-300',
  assist: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
};

function modeEntry(mode: FishingMode) {
  return {
    get label() { return i18n.t(`fishingReport.mode.${mode}.label`); },
    get shortLabel() { return i18n.t(`fishingReport.mode.${mode}.short`); },
    get desc() { return i18n.t(`fishingReport.mode.${mode}.desc`); },
    tone: MODE_TONE[mode],
  };
}

export const MODE_META: Record<
  FishingMode,
  { label: string; shortLabel: string; desc: string; tone: string }
> = {
  spot: modeEntry('spot'),
  coastal: modeEntry('coastal'),
  bazaar_bridge: modeEntry('bazaar_bridge'),
  assist: modeEntry('assist'),
};

export function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.round(seconds));
  if (safe < 60) return i18n.t('fishingReport.seconds', { count: safe });
  const hours = Math.floor(safe / 3600);
  const minutes = Math.max(1, Math.round((safe % 3600) / 60));
  if (hours === 0) return i18n.t('fishingReport.minutes', { count: minutes });
  return i18n.t('fishingReport.hoursMinutes', { hours, minutes });
}

export function formatTimeOnly(iso?: string | null): string {
  if (!iso) return '--:--:--';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso.slice(11, 19) || iso;
  return date.toLocaleTimeString(i18n.language, { hour12: false });
}

export function formatDateTime(iso?: string | null): string {
  if (!iso) return i18n.t('fishingReport.noRecord');
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(i18n.language, { hour12: false });
}

export function calcCatchesPerHour(catches: number, durationSecs: number): number {
  if (catches <= 0 || durationSecs < 30) return 0;
  return Number((catches / (durationSecs / 3600)).toFixed(1));
}

type ChartMetric = 'catches' | 'rare' | 'duration' | 'rate';
type ModeFilter = 'all' | FishingMode;

const WEEKDAY_IDS = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'] as const;

function monthDaysList(monthKey: string): string[] {
  const [y, m] = monthKey.split('-').map(Number);
  if (!y || !m) return [];
  const total = new Date(Date.UTC(y, m, 0)).getUTCDate();
  return Array.from({ length: total }, (_, idx) => `${monthKey}-${String(idx + 1).padStart(2, '0')}`);
}

function shiftMonth(monthKey: string, delta: number): string {
  const [y, m] = monthKey.split('-').map(Number);
  const d = new Date(Date.UTC(y, (m || 1) - 1 + delta, 1));
  return d.toISOString().slice(0, 7);
}

function formatMonthLabel(monthKey: string): string {
  const [y, m] = monthKey.split('-').map(Number);
  return i18n.t('fishingReport.month', { year: y, month: m });
}

function formatCompactCount(val: number): string {
  if (val >= 10000) {
    return new Intl.NumberFormat(i18n.language, { notation: 'compact', maximumFractionDigits: 1 }).format(val);
  }
  return val.toLocaleString(i18n.language);
}

function dayRarityCounts(
  day: FishingDayDoc | undefined,
  knownRarity: Record<string, string>,
): { gold: number; purple: number } {
  if (!day) return { gold: 0, purple: 0 };
  const mergedHint = day.fish_rarity ? { ...knownRarity, ...day.fish_rarity } : knownRarity;
  const fromNames = countFishMapByRarity(day.fish, mergedHint);
  return {
    gold: Math.max(fromNames.gold, day.summary?.gold_rarity_catches ?? 0),
    purple: Math.max(fromNames.purple, day.summary?.purple_catches ?? 0),
  };
}

function dayMetricValue(
  day: FishingDayDoc | undefined,
  metric: ChartMetric,
  fishFilter: string,
  knownRarity: Record<string, string>,
): number {
  if (!day) return 0;
  if (fishFilter !== 'all' && metric === 'catches') {
    return day.fish?.[fishFilter] ?? 0;
  }
  const s = day.summary;
  if (!s) return 0;
  if (metric === 'catches') return s.catches ?? 0;
  if (metric === 'rare') {
    const rc = dayRarityCounts(day, knownRarity);
    return rc.gold + rc.purple;
  }
  if (metric === 'duration') return Math.round((s.duration_secs ?? 0) / 60);
  return calcCatchesPerHour(s.catches ?? 0, s.duration_secs ?? 0);
}

export function FishingReportPanel({
  data,
  loading,
  error,
  onRefresh,
  onClear,
  clearing,
}: {
  data: FishingStatsResponse | null;
  loading: boolean;
  error: string;
  onRefresh: () => void;
  onClear: () => Promise<void>;
  clearing: boolean;
}) {
  const { t } = useTranslation();
  const todayKey = petitServerDayKey();
  const weekdays = WEEKDAY_IDS.map((id) => t(`fishingReport.weekday.${id}`));
  const daysMap = data?.stats?.days ?? {};
  const availableDayKeys = useMemo(() => Object.keys(daysMap).sort(), [daysMap]);

  const [monthKey, setMonthKey] = useState<string>(() => todayKey.slice(0, 7));
  const [selectedDay, setSelectedDay] = useState<string>(todayKey);
  const [metric, setMetric] = useState<ChartMetric>('catches');
  const [fishFilter, setFishFilter] = useState<string>('all');
  const [modeFilter, setModeFilter] = useState<ModeFilter>('all');
  const [hoverDay, setHoverDay] = useState<string | null>(null);
  const [clearConfirmOpen, setClearConfirmOpen] = useState(false);

  const monthDays = useMemo(() => monthDaysList(monthKey), [monthKey]);
  const leadingEmptyCells = useMemo(() => {
    if (!monthDays.length) return 0;
    const [y, m] = monthKey.split('-').map(Number);
    const weekday = new Date(Date.UTC(y, m - 1, 1)).getUTCDay();
    return (weekday + 6) % 7;
  }, [monthDays.length, monthKey]);

  const knownFishRarity = useMemo(() => {
    const map: Record<string, string> = {};
    for (const [name, info] of Object.entries(data?.stats?.totals?.fish ?? {})) {
      if (info?.rarity === 'gold' || info?.rarity === 'purple') {
        map[name] = info.rarity;
      }
    }
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, r] of Object.entries(dayDoc.fish_rarity ?? {})) {
        if (r === 'gold' || (r === 'purple' && map[name] !== 'gold')) {
          map[name] = r;
        }
      }
    }
    return map;
  }, [data?.stats?.totals?.fish, daysMap]);

  const availableSpecies = useMemo(() => {
    const totals = new Map<string, number>();
    for (const dayDoc of Object.values(daysMap)) {
      for (const [name, qty] of Object.entries(dayDoc.fish ?? {})) {
        if (qty > 0) totals.set(name, (totals.get(name) ?? 0) + qty);
      }
    }
    return [...totals.entries()].sort((a, b) => {
      const ra = raritySortRank(getFishRarity(a[0], knownFishRarity[a[0]]));
      const rb = raritySortRank(getFishRarity(b[0], knownFishRarity[b[0]]));
      if (ra !== rb) return ra - rb;
      return b[1] - a[1] || a[0].localeCompare(b[0], 'zh-CN');
    });
  }, [daysMap, knownFishRarity]);

  const monthTotals = useMemo(() => {
    let casts = 0;
    let catches = 0;
    let gold = 0;
    let goldQuality = 0;
    let purpleQuality = 0;
    let radiant = 0;
    let newCatches = 0;
    let eats = 0;
    let escaped = 0;
    let timeouts = 0;
    let durationSecs = 0;
    let activeDays = 0;
    let filteredFishTotal = 0;
    const monthFish = new Map<string, number>();

    for (const day of monthDays) {
      const doc = daysMap[day];
      if (!doc) continue;
      const s = doc.summary ?? {};
      const rc = dayRarityCounts(doc, knownFishRarity);
      if ((s.sessions ?? doc.sessions?.length ?? 0) > 0) activeDays += 1;
      casts += s.casts ?? 0;
      catches += s.catches ?? 0;
      gold += s.gold_catches ?? 0;
      goldQuality += rc.gold;
      purpleQuality += rc.purple;
      radiant += s.radiant_catches ?? 0;
      newCatches += s.new_catches ?? 0;
      eats += s.eats ?? 0;
      escaped += s.escaped ?? 0;
      timeouts += s.timeouts ?? 0;
      durationSecs += s.duration_secs ?? 0;
      if (fishFilter !== 'all') {
        filteredFishTotal += doc.fish?.[fishFilter] ?? 0;
      }
      for (const [fname, qty] of Object.entries(doc.fish ?? {})) {
        if (qty > 0) monthFish.set(fname, (monthFish.get(fname) ?? 0) + qty);
      }
    }
    const topSpecies = [...monthFish.entries()].sort(
      (a, b) => b[1] - a[1] || a[0].localeCompare(b[0], 'zh-CN'),
    )[0];

    return {
      casts,
      catches,
      gold,
      goldQuality,
      purpleQuality,
      radiant,
      newCatches,
      eats,
      escaped,
      timeouts,
      durationSecs,
      activeDays,
      filteredFishTotal,
      topSpecies,
      catchRate: casts > 0 ? Math.round((catches / casts) * 100) : 0,
      goldRate: catches > 0 ? Math.round((gold / catches) * 100) : 0,
      cph: calcCatchesPerHour(catches, durationSecs),
    };
  }, [daysMap, fishFilter, knownFishRarity, monthDays]);

  const selectedDoc = daysMap[selectedDay];

  const chartPeak = useMemo(() => {
    let maxVal = 1;
    for (const day of monthDays) {
      const v = dayMetricValue(daysMap[day], metric, fishFilter, knownFishRarity);
      if (v > maxVal) maxVal = v;
    }
    return maxVal;
  }, [daysMap, fishFilter, knownFishRarity, metric, monthDays]);

  const calendarPeak = useMemo(() => {
    let maxVal = 1;
    for (const day of monthDays) {
      const doc = daysMap[day];
      const v =
        fishFilter !== 'all' ? (doc?.fish?.[fishFilter] ?? 0) : (doc?.summary?.catches ?? 0);
      if (v > maxVal) maxVal = v;
    }
    return maxVal;
  }, [daysMap, fishFilter, monthDays]);

  const selectedDayRarityMap = useMemo(
    () => (selectedDoc?.fish_rarity ? { ...knownFishRarity, ...selectedDoc.fish_rarity } : knownFishRarity),
    [knownFishRarity, selectedDoc?.fish_rarity],
  );

  const selectedDayRarityCounts = useMemo(
    () => dayRarityCounts(selectedDoc, knownFishRarity),
    [knownFishRarity, selectedDoc],
  );

  const selectedDayFish = useMemo(() => {
    const entries = Object.entries(selectedDoc?.fish ?? {}).filter(([, qty]) => qty > 0);
    return entries.sort((a, b) => {
      const ra = raritySortRank(getFishRarity(a[0], selectedDayRarityMap[a[0]]));
      const rb = raritySortRank(getFishRarity(b[0], selectedDayRarityMap[b[0]]));
      if (ra !== rb) return ra - rb;
      return b[1] - a[1] || a[0].localeCompare(b[0], 'zh-CN');
    });
  }, [selectedDoc?.fish, selectedDayRarityMap]);

  const filteredSessions = useMemo(() => {
    const raw = [...(selectedDoc?.sessions ?? [])].reverse();
    return raw.filter((session) => {
      if (modeFilter !== 'all' && session.mode !== modeFilter) return false;
      if (fishFilter !== 'all' && !(session.fish && (session.fish[fishFilter] ?? 0) > 0)) {
        return false;
      }
      return true;
    });
  }, [fishFilter, modeFilter, selectedDoc?.sessions]);

  const activeHoverDay = hoverDay ?? selectedDay;
  const activeHoverVal = dayMetricValue(daysMap[activeHoverDay], metric, fishFilter, knownFishRarity);
  const activeHoverRarity = dayRarityCounts(daysMap[activeHoverDay], knownFishRarity);

  const handleExportJson = () => {
    if (!data?.stats) return;
    const blob = new Blob([JSON.stringify(data.stats, null, 2)], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `maapetit-fishing-stats-${todayKey}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const latestRecordedDay = availableDayKeys[availableDayKeys.length - 1];

  return (
    <div className="space-y-4">
      {/* 顶部控制条：月份导航 + 导出/清空/刷新 */}
      <div className="flex flex-wrap items-center gap-2 rounded-xl border border-border bg-bg-secondary px-4 py-3">
        <div className="flex items-center gap-2">
          <CalendarDays className="h-4 w-4 text-accent" />
          <span className="text-sm font-semibold text-text-primary">{t('fishingReport.title')}</span>
          <span className="hidden text-xs text-text-muted sm:inline">
            {t('fishingReport.subtitle')}
          </span>
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center rounded-lg border border-border bg-bg-primary">
            <button
              type="button"
              onClick={() => setMonthKey((prev) => shiftMonth(prev, -1))}
              aria-label={t('fishingReport.prevMonth')}
              className="rounded-l-lg p-1.5 text-text-secondary hover:bg-bg-hover"
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <span className="min-w-24 px-2 text-center text-xs font-medium tabular-nums text-text-primary">
              {formatMonthLabel(monthKey)}
            </span>
            <button
              type="button"
              onClick={() => setMonthKey((prev) => shiftMonth(prev, 1))}
              aria-label={t('fishingReport.nextMonth')}
              className="rounded-r-lg p-1.5 text-text-secondary hover:bg-bg-hover"
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <button
            type="button"
            onClick={() => {
              setMonthKey(todayKey.slice(0, 7));
              setSelectedDay(todayKey);
            }}
            className="rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover"
          >
            {t('fishingReport.today')}
          </button>
          {latestRecordedDay && latestRecordedDay !== selectedDay && (
            <button
              type="button"
              onClick={() => {
                setMonthKey(latestRecordedDay.slice(0, 7));
                setSelectedDay(latestRecordedDay);
              }}
              className="rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover"
            >
              {t('fishingReport.latest')}
            </button>
          )}
          <button
            type="button"
            onClick={handleExportJson}
            disabled={!availableDayKeys.length}
            title={t('fishingReport.exportTitle')}
            className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            <span>{t('fishingReport.export')}</span>
          </button>
          <button
            type="button"
            onClick={() => setClearConfirmOpen(true)}
            disabled={clearing || !availableDayKeys.length}
            title={t('fishingReport.clearTitle')}
            className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:border-error/40 hover:text-error disabled:opacity-40"
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>{t('fishingReport.clear')}</span>
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover disabled:opacity-50"
          >
            <RefreshCw className={clsx('h-3.5 w-3.5', loading && 'animate-spin')} />
            <span>{t('fishingReport.refresh')}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-warning/30 bg-warning/10 px-4 py-3 text-xs text-warning">
          {t('fishingReport.loadError', { error })}
        </div>
      )}

      {/* 本月核心指标卡片 */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat
          label={t('fishingReport.monthCatches')}
          value={
            <>
              {monthTotals.catches.toLocaleString(i18n.language)}{' '}
              <span className="text-xs font-normal text-text-secondary">{t('fishingReport.fishUnit')}</span>
            </>
          }
          detail={
            <span className="inline-flex flex-wrap items-center gap-x-1.5">
              <span className={clsx('font-medium', FISH_RARITY_META.gold.textClass)}>
                {t('fishingReport.gold')} {monthTotals.goldQuality.toLocaleString(i18n.language)}
              </span>
              <span>·</span>
              <span className={clsx('font-medium', FISH_RARITY_META.purple.textClass)}>
                {t('fishingReport.purple')} {monthTotals.purpleQuality.toLocaleString(i18n.language)}
              </span>
              <span>·</span>
              <span className="font-medium text-fuchsia-700 dark:text-fuchsia-300">
                {t('fishingReport.radiant')} {monthTotals.radiant.toLocaleString(i18n.language)}
              </span>
              {monthTotals.gold > 0 && (
                <>
                  <span>·</span>
                  <span>{t('fishingReport.goldEdge')} {monthTotals.gold}</span>
                </>
              )}
              {monthTotals.newCatches > 0 && (
                <>
                  <span>·</span>
                  <span>{t('fishingReport.newDex')} {monthTotals.newCatches}</span>
                </>
              )}
            </span>
          }
        />
        <Stat
          label={t('fishingReport.monthCasts')}
          value={
            <>
              {monthTotals.casts.toLocaleString(i18n.language)}{' '}
              <span className="text-xs font-normal text-text-secondary">{t('fishingReport.castUnit')}</span>
            </>
          }
          detail={
            monthTotals.casts > 0
              ? t('fishingReport.castDetail', { rate: monthTotals.catchRate, escaped: monthTotals.escaped, timeouts: monthTotals.timeouts })
              : t('fishingReport.noCasts')
          }
        />
        <Stat
          label={t('fishingReport.monthTime')}
          value={formatDuration(monthTotals.durationSecs)}
          detail={
            monthTotals.cph > 0
              ? t('fishingReport.paceDetail', { rate: monthTotals.cph, days: monthTotals.activeDays })
              : t('fishingReport.activeEats', { days: monthTotals.activeDays, eats: monthTotals.eats })
          }
        />
        <Stat
          label={fishFilter === 'all' ? t('fishingReport.topSpecies') : t('fishingReport.monthSpecies', { name: fishFilter })}
          value={
            fishFilter === 'all' ? (
              monthTotals.topSpecies ? (
                <span className="inline-flex items-center gap-1.5">
                  <FishRarityBadge
                    rarity={getFishRarity(
                      monthTotals.topSpecies[0],
                      knownFishRarity[monthTotals.topSpecies[0]],
                    )}
                  />
                  <span>{monthTotals.topSpecies[0]}</span>
                  <span className="text-xs font-normal text-accent">
                    ×{monthTotals.topSpecies[1]}
                  </span>
                </span>
              ) : (
                <span className="text-base font-normal text-text-muted">{t('fishingReport.noSpecies')}</span>
              )
            ) : (
              <span className="inline-flex items-center gap-1.5">
                <FishRarityBadge rarity={getFishRarity(fishFilter, knownFishRarity[fishFilter])} />
                <span>{monthTotals.filteredFishTotal.toLocaleString(i18n.language)}</span>
                <span className="text-xs font-normal text-text-secondary">{t('fishingReport.fishUnit')}</span>
              </span>
            )
          }
          detail={
            fishFilter === 'all'
              ? t('fishingReport.speciesKnown', { count: availableSpecies.length })
              : t('fishingReport.filterHint')
          }
        />
      </div>

      {/* 日历热力图 + 每日趋势柱状图 */}
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1.15fr)]">
        <Card
          icon={CalendarDays}
          title={t('fishingReport.dailyTitle', { month: formatMonthLabel(monthKey) })}
          aside={<span className="text-xs text-text-muted">{t('fishingReport.clickDay')}</span>}
        >
          <div className="p-3">
            <div className="mb-1.5 grid grid-cols-7 gap-1 text-center text-[11px] font-medium text-text-muted">
              {weekdays.map((wd) => (
                <div key={wd} className="py-1">
                  {wd}
                </div>
              ))}
            </div>
            <div className="grid grid-cols-7 gap-1">
              {Array.from({ length: leadingEmptyCells }).map((_, idx) => (
                <div key={`pad-${idx}`} className="h-14 rounded-lg bg-bg-primary/30" />
              ))}
              {monthDays.map((day) => {
                const dayNum = Number(day.slice(8, 10));
                const doc = daysMap[day];
                const s = doc?.summary;
                const filteredQty = fishFilter !== 'all' ? (doc?.fish?.[fishFilter] ?? 0) : 0;
                const intensityRaw = fishFilter !== 'all' ? filteredQty : (s?.catches ?? 0);
                const hasActivity =
                  fishFilter !== 'all'
                    ? filteredQty > 0
                    : (s?.sessions ?? doc?.sessions?.length ?? 0) > 0;
                const ratio = intensityRaw > 0 ? Math.min(1, intensityRaw / calendarPeak) : 0;
                const isSelected = day === selectedDay;
                const isToday = day === todayKey;
                const rc = dayRarityCounts(doc, knownFishRarity);
                const hasGoldFish = rc.gold > 0;
                const hasPurpleFish = rc.purple > 0;
                const hasRadiantFish = (s?.radiant_catches ?? 0) > 0;
                const hasGoldShadow = (s?.gold_catches ?? 0) > 0;
                return (
                  <button
                    key={day}
                    type="button"
                    onClick={() => setSelectedDay(day)}
                    className={clsx(
                      'relative flex h-14 flex-col justify-between rounded-lg border p-1.5 text-left transition-all',
                      isSelected
                        ? 'border-accent bg-accent/15 ring-1 ring-accent'
                        : hasActivity
                          ? 'border-border/80 bg-bg-primary hover:border-accent/50'
                          : 'border-border/40 bg-bg-primary/40 text-text-muted hover:bg-bg-hover/40',
                    )}
                    style={
                      !isSelected && ratio > 0
                        ? {
                            backgroundColor: `color-mix(in srgb, var(--color-accent) ${Math.round(8 + ratio * 20)}%, transparent)`,
                          }
                        : undefined
                    }
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className={clsx(
                          'text-[11px] font-semibold tabular-nums',
                          isToday ? 'text-accent' : 'text-text-primary',
                        )}
                      >
                        {dayNum}
                      </span>
                      {(hasGoldFish || hasPurpleFish || hasRadiantFish || hasGoldShadow) && (
                        <span className="inline-flex items-center gap-0.5">
                          {hasRadiantFish && (
                            <span
                              className="h-1.5 w-1.5 rounded-full bg-fuchsia-400"
                              title={t('fishingReport.dayRadiant', { count: s!.radiant_catches })}
                            />
                          )}
                          {(hasGoldFish || hasGoldShadow) && (
                            <span
                              className="h-1.5 w-1.5 rounded-full bg-amber-400"
                              title={
                                hasGoldFish
                                  ? `${t('fishingReport.dayGold', { count: rc.gold })}${hasGoldShadow ? t('fishingReport.dayGoldEdge', { count: s!.gold_catches }) : ''}`
                                  : t('fishingReport.dayGoldEdgeOnly', { count: s!.gold_catches })
                              }
                            />
                          )}
                          {hasPurpleFish && (
                            <span
                              className="h-1.5 w-1.5 rounded-full bg-purple-400"
                              title={t('fishingReport.dayPurple', { count: rc.purple })}
                            />
                          )}
                        </span>
                      )}
                    </div>
                    <div className="truncate text-[10px] font-medium tabular-nums text-text-secondary">
                      {fishFilter !== 'all'
                        ? filteredQty > 0
                          ? `×${formatCompactCount(filteredQty)}`
                          : ''
                        : (s?.catches ?? 0) > 0
                          ? t('fishingReport.compactFish', { value: formatCompactCount(s!.catches!) })
                          : hasActivity
                            ? '·'
                            : ''}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </Card>

        <Card
          icon={Flame}
          title={
            fishFilter !== 'all' && metric === 'catches'
              ? t('fishingReport.speciesDaily', { name: fishFilter })
              : t('fishingReport.trendTitle')
          }
          aside={
            <Segmented
              label={t('fishingReport.chartMetric')}
              value={metric}
              onChange={setMetric}
              options={
                [
                  ['catches', t('fishingReport.metricCatches')],
                  ['rare', t('fishingReport.metricRare')],
                  ['duration', t('fishingReport.metricDuration')],
                  ['rate', t('fishingReport.metricRate')],
                ] as const
              }
            />
          }
        >
          <div className="flex h-full flex-col justify-between p-4">
            <div className="mb-2 flex items-center justify-between text-xs text-text-secondary">
              <span className="tabular-nums">{activeHoverDay}</span>
              <span className="font-medium tabular-nums text-text-primary">
                {metric === 'catches' && t('fishingReport.countFish', { value: activeHoverVal.toLocaleString(i18n.language) })}
                {metric === 'rare' && (
                  <span className="inline-flex items-center gap-1.5">
                    <span>{t('fishingReport.countFish', { value: activeHoverVal.toLocaleString(i18n.language) })}</span>
                    {activeHoverVal > 0 && (
                      <span className="text-[11px] font-normal">
                        （
                        <span className={FISH_RARITY_META.gold.textClass}>
                          {t('fishingReport.goldShort')} {activeHoverRarity.gold}
                        </span>
                        {' · '}
                        <span className={FISH_RARITY_META.purple.textClass}>
                          {t('fishingReport.purpleShort')} {activeHoverRarity.purple}
                        </span>
                        ）
                      </span>
                    )}
                  </span>
                )}
                {metric === 'duration' && t('fishingReport.minutes', { count: activeHoverVal })}
                {metric === 'rate' && t('fishingReport.perHour', { count: activeHoverVal })}
              </span>
            </div>
            <div
              className="flex h-44 items-end gap-1"
              onMouseLeave={() => setHoverDay(null)}
            >
              {monthDays.map((day) => {
                const val = dayMetricValue(daysMap[day], metric, fishFilter, knownFishRarity);
                const heightPct = val > 0 ? Math.max(4, Math.round((val / chartPeak) * 100)) : 0;
                const isSelected = day === selectedDay;
                const isHovered = day === hoverDay;
                return (
                  <button
                    key={day}
                    type="button"
                    onMouseEnter={() => setHoverDay(day)}
                    onClick={() => setSelectedDay(day)}
                    title={t('fishingReport.dayValue', { day, value: val.toLocaleString(i18n.language) })}
                    className="group flex h-full min-w-0 flex-1 flex-col justify-end"
                  >
                    <div
                      className={clsx(
                        'w-full rounded-t transition-all',
                        metric === 'rare'
                          ? isSelected
                            ? 'bg-purple-500'
                            : isHovered
                              ? 'bg-purple-500/80'
                              : val > 0
                                ? 'bg-purple-500/50 group-hover:bg-purple-500/75'
                                : 'bg-border/35'
                          : isSelected
                            ? 'bg-accent'
                            : isHovered
                              ? 'bg-accent/80'
                              : val > 0
                                ? 'bg-accent/45 group-hover:bg-accent/70'
                                : 'bg-border/35',
                      )}
                      style={{ height: val > 0 ? `${heightPct}%` : '2px' }}
                    />
                  </button>
                );
              })}
            </div>
            <div className="mt-1.5 flex gap-1 border-t border-border pt-1.5 text-[10px] tabular-nums text-text-muted">
              {monthDays.map((day, idx) => {
                const dayNum = idx + 1;
                const show = dayNum === 1 || dayNum % 5 === 0 || dayNum === monthDays.length;
                return (
                  <span key={day} className="min-w-0 flex-1 text-center">
                    {show ? dayNum : ''}
                  </span>
                );
              })}
            </div>
          </div>
        </Card>
      </div>

      {/* 选中日渔获明细与流水 */}
      <Card
        icon={Fish}
        title={t('fishingReport.dayDetail', { day: selectedDay })}
        aside={
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center gap-1.5 text-xs text-text-secondary">
              <Filter className="h-3.5 w-3.5 text-text-muted" />
              <select
                aria-label={t('fishingReport.filterSpecies')}
                value={fishFilter}
                onChange={(event) => {
                  const val = event.target.value;
                  setFishFilter(val);
                  if (val !== 'all') setMetric('catches');
                }}
                className="max-w-44 rounded-lg border border-border bg-bg-primary px-2.5 py-1 text-xs text-text-primary outline-none focus:border-accent"
              >
                <option value="all">{t('fishingReport.allSpecies')}</option>
                {availableSpecies.map(([name, total]) => {
                  const rarity = getFishRarity(name, knownFishRarity[name]);
                  const prefix = rarity === 'gold' ? t('fishingReport.goldMark') : rarity === 'purple' ? t('fishingReport.purpleMark') : '';
                  return (
                  <option key={name} value={name}>
                    {t('fishingReport.speciesOption', { prefix, name, value: formatCompactCount(total) })}
                  </option>
                  );
                })}
              </select>
            </div>
            {fishFilter !== 'all' && (
              <button
                type="button"
                onClick={() => setFishFilter('all')}
                className="rounded-lg border border-border bg-bg-primary px-2 py-1 text-xs text-text-secondary hover:bg-bg-hover"
              >
                {t('fishingReport.clearSpecies')}
              </button>
            )}
          </div>
        }
      >
        <div className="space-y-4 p-4">
          {/* 模式筛选胶囊 */}
          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ['all', t('fishingReport.allModes')],
                ['coastal', t('fishingReport.mode.coastal.short')],
                ['bazaar_bridge', t('fishingReport.mode.bazaar_bridge.short')],
                ['spot', t('fishingReport.mode.spot.short')],
                ['assist', t('fishingReport.mode.assist.short')],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setModeFilter(key)}
                className={clsx(
                  'rounded-full px-2.5 py-1 text-xs transition-colors',
                  modeFilter === key
                    ? 'bg-accent font-medium text-on-accent'
                    : 'bg-bg-primary text-text-secondary hover:bg-bg-hover',
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {/* 当日鱼种标签墙 */}
          {(selectedDayFish.length > 0 || (selectedDoc?.summary?.unidentified_catches ?? 0) > 0) && (
            <div className="rounded-lg border border-border/80 bg-bg-primary/60 p-3">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs font-medium text-text-secondary">
                <div className="flex items-center gap-1.5">
                  <Fish className="h-3.5 w-3.5 text-accent" />
                  <span>{t('fishingReport.daySpecies')}</span>
                </div>
                {(selectedDayRarityCounts.gold > 0 ||
                  selectedDayRarityCounts.purple > 0 ||
                  (selectedDoc?.summary?.radiant_catches ?? 0) > 0) && (
                  <div className="flex items-center gap-1.5 text-[11px] tabular-nums">
                    {(selectedDoc?.summary?.radiant_catches ?? 0) > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-md border border-warning/40 bg-warning/15 px-1.5 py-0.5 font-semibold text-warning">
                        {t('fishingReport.radiantCount', { count: selectedDoc!.summary!.radiant_catches! })}
                      </span>
                    )}
                    {selectedDayRarityCounts.gold > 0 && (
                      <span
                        className={clsx(
                          'inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-semibold',
                          FISH_RARITY_META.gold.badgeClass,
                        )}
                      >
                        {t('fishingReport.goldCount', { count: selectedDayRarityCounts.gold })}
                      </span>
                    )}
                    {selectedDayRarityCounts.purple > 0 && (
                      <span
                        className={clsx(
                          'inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-semibold',
                          FISH_RARITY_META.purple.badgeClass,
                        )}
                      >
                        {t('fishingReport.purpleCount', { count: selectedDayRarityCounts.purple })}
                      </span>
                    )}
                  </div>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {selectedDayFish.map(([name, qty]) => {
                  const active = fishFilter === name;
                  const rarity = getFishRarity(name, selectedDayRarityMap[name]);
                  const rareMeta = rarity !== 'normal' ? FISH_RARITY_META[rarity] : null;
                  return (
                    <button
                      key={name}
                      type="button"
                      onClick={() => {
                        const next = active ? 'all' : name;
                        setFishFilter(next);
                        if (next !== 'all') setMetric('catches');
                      }}
                      className={clsx(
                        'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs tabular-nums transition-colors',
                        rareMeta
                          ? active
                            ? rareMeta.chipActiveClass
                            : rareMeta.chipClass
                          : active
                            ? 'border-accent bg-accent/15 font-medium text-accent'
                            : 'border-border bg-bg-secondary text-text-primary hover:border-accent/50',
                      )}
                    >
                      <FishRarityBadge rarity={rarity} />
                      <span>{name}</span>
                      <RadiantBadge count={selectedDoc?.radiant_fish?.[name] ?? 0} />
                      <span className={rareMeta ? rareMeta.countClass : 'font-semibold text-accent'}>
                        ×{qty.toLocaleString('zh-CN')}
                      </span>
                    </button>
                  );
                })}
                {(selectedDoc?.summary?.unidentified_catches ?? 0) > 0 && (
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-dashed border-border bg-bg-secondary/60 px-2.5 py-1 text-xs tabular-nums text-text-muted">
                    <span>{t('fishingReport.unidentified')}</span>
                    <span>×{selectedDoc!.summary!.unidentified_catches}</span>
                  </span>
                )}
              </div>
            </div>
          )}

          {/* 当日单次钓鱼会话流水 */}
          {loading && !data ? (
            <div className="py-10 text-center text-xs text-text-muted">{t('fishingReport.loading')}</div>
          ) : filteredSessions.length === 0 ? (
            <div className="rounded-lg border border-dashed border-border bg-bg-primary/40 px-4 py-8 text-center text-xs text-text-muted">
              <Sparkles className="mx-auto mb-2 h-6 w-6 text-text-muted/60" />
              <p>
                {selectedDoc?.sessions?.length
                  ? t('fishingReport.noMatch')
                  : t('fishingReport.noDay', { day: selectedDay })}
              </p>
            </div>
          ) : (
            <div className="divide-y divide-border rounded-lg border border-border bg-bg-primary">
              {filteredSessions.map((session) => {
                const modeInfo = MODE_META[session.mode as FishingMode] ?? {
                  label: session.mode,
                  shortLabel: session.mode,
                  desc: '',
                  tone: 'bg-bg-tertiary text-text-secondary',
                };
                const sessionRarityMap = session.fish_rarity
                  ? { ...selectedDayRarityMap, ...session.fish_rarity }
                  : selectedDayRarityMap;
                const sessionRarityCounts = countFishMapByRarity(session.fish, sessionRarityMap);
                const sessionGoldQuality = Math.max(
                  sessionRarityCounts.gold,
                  session.gold_rarity_catches ?? 0,
                );
                const sessionPurpleQuality = Math.max(
                  sessionRarityCounts.purple,
                  session.purple_catches ?? 0,
                );
                const sessionFish = Object.entries(session.fish ?? {})
                  .filter(([, qty]) => qty > 0)
                  .sort((a, b) => {
                    const ra = raritySortRank(getFishRarity(a[0], sessionRarityMap[a[0]]));
                    const rb = raritySortRank(getFishRarity(b[0], sessionRarityMap[b[0]]));
                    if (ra !== rb) return ra - rb;
                    return b[1] - a[1] || a[0].localeCompare(b[0], 'zh-CN');
                  });
                const cph = calcCatchesPerHour(session.catches, session.duration_secs);
                return (
                  <div key={session.id} className="space-y-2 px-4 py-3">
                    <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[11px] tabular-nums text-text-muted">
                            {formatTimeOnly(session.started_at)}
                            {session.ended_at ? ` – ${formatTimeOnly(session.ended_at)}` : ''}
                          </span>
                          <span
                            className={clsx(
                              'rounded px-1.5 py-0.5 text-[11px] font-medium',
                              modeInfo.tone,
                            )}
                          >
                            {modeInfo.shortLabel}
                          </span>
                          <span className="text-sm font-medium text-text-primary tabular-nums">
                            {t('fishingReport.sessionCatches', { count: session.catches })}
                            {session.casts > 0 && session.mode !== 'assist'
                              ? t('fishingReport.sessionCasts', { count: session.casts })
                              : session.mode === 'assist' && session.casts > 0
                                ? t('fishingReport.sessionReels', { count: session.casts })
                                : ''}
                          </span>
                          {session.status === 'running' && (
                            <span className="inline-flex items-center gap-1 rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-medium text-accent">
                              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
                              {t('fishingReport.running')}
                            </span>
                          )}
                          {session.status === 'stopped' && (
                            <span className="rounded bg-bg-tertiary px-1.5 py-0.5 text-[10px] text-text-secondary">
                              {session.stop_reason || t('fishingReport.stopped')}
                            </span>
                          )}
                          {session.status === 'interrupted' && (
                            <span className="rounded bg-warning/15 px-1.5 py-0.5 text-[10px] text-warning">
                              {session.stop_reason || t('fishingReport.interrupted')}
                            </span>
                          )}
                          {session.status === 'completed' && session.stop_reason && (
                            <span className="rounded bg-bg-tertiary px-1.5 py-0.5 text-[10px] text-text-secondary">
                              {session.stop_reason}
                            </span>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs tabular-nums text-text-secondary">
                          <span>{t('fishingReport.sessionTime', { duration: formatDuration(session.duration_secs) })}</span>
                          {cph > 0 && <span>{t('fishingReport.sessionPace', { rate: cph })}</span>}
                          {sessionGoldQuality > 0 && (
                            <span className={clsx('font-medium', FISH_RARITY_META.gold.textClass)}>
                              {t('fishingReport.goldCount', { count: sessionGoldQuality })}
                            </span>
                          )}
                          {sessionPurpleQuality > 0 && (
                            <span className={clsx('font-medium', FISH_RARITY_META.purple.textClass)}>
                              {t('fishingReport.purpleCount', { count: sessionPurpleQuality })}
                            </span>
                          )}
                          {(session.radiant_catches ?? 0) > 0 && (
                            <span className="font-medium text-fuchsia-700 dark:text-fuchsia-300">
                              {t('fishingReport.radiantCount', { count: session.radiant_catches })}
                            </span>
                          )}
                          {session.gold_catches > 0 && (
                            <span className="font-medium text-amber-700 dark:text-amber-300">
                              {t('fishingReport.goldEdgeCount', { count: session.gold_catches })}
                            </span>
                          )}
                          {session.new_catches > 0 && (
                            <span className="text-accent">{t('fishingReport.newDexCount', { count: session.new_catches })}</span>
                          )}
                          {session.eats > 0 && <span>{t('fishingReport.eats', { count: session.eats })}</span>}
                          {session.escaped > 0 && <span>{t('fishingReport.escaped', { count: session.escaped })}</span>}
                          {session.timeouts > 0 && <span>{t('fishingReport.timeouts', { count: session.timeouts })}</span>}
                          {session.record_harvest === false && (
                            <span className="text-text-muted">{t('fishingReport.noNames')}</span>
                          )}
                        </div>
                      </div>
                    </div>
                    {(sessionFish.length > 0 || (session.unidentified_catches ?? 0) > 0) && (
                      <div className="flex flex-wrap items-center gap-1.5">
                        {sessionFish.map(([name, qty]) => {
                          const rarity = getFishRarity(name, sessionRarityMap[name]);
                          const rareMeta = rarity !== 'normal' ? FISH_RARITY_META[rarity] : null;
                          return (
                            <button
                              key={name}
                              type="button"
                              onClick={() => {
                                setFishFilter(name);
                                setMetric('catches');
                              }}
                              className={clsx(
                                'inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium tabular-nums transition-colors',
                                rareMeta
                                  ? rareMeta.chipClass
                                  : 'border-border bg-bg-secondary text-text-secondary hover:border-accent/45 hover:text-text-primary',
                              )}
                            >
                              <FishRarityBadge rarity={rarity} />
                              <span>{name}</span>
                              <RadiantBadge count={session.radiant_fish?.[name] ?? 0} />
                              <span className={rareMeta ? rareMeta.countClass : 'text-accent'}>
                                ×{qty.toLocaleString('zh-CN')}
                              </span>
                            </button>
                          );
                        })}
                        {(session.unidentified_catches ?? 0) > 0 && (
                          <span className="rounded-md border border-dashed border-border bg-bg-secondary px-2 py-0.5 text-xs tabular-nums text-text-muted">
                            {t('fishingReport.unidentifiedCount', { count: session.unidentified_catches })}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          <p className="text-[11px] leading-5 text-text-muted">
            {t('fishingReport.footnote')}
          </p>
        </div>
      </Card>

      <ConfirmDialog
        open={clearConfirmOpen}
        title={t('fishingReport.clearTitle')}
        message={t('fishingReport.clearConfirm')}
        confirmText={t('fishingReport.confirmClear')}
        cancelText={t('fishingReport.cancel')}
        onConfirm={() => {
          setClearConfirmOpen(false);
          void onClear();
        }}
        onCancel={() => setClearConfirmOpen(false)}
      />
    </div>
  );
}
