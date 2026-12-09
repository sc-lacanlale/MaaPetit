import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Loader2 } from 'lucide-react';
import clsx from 'clsx';
import i18n from '@/i18n';
import type { ForecastInput, ForecastResult, ForecastSeries } from '@/services/collectionForecast';
import { Segmented } from './ui/FeaturePage';

export interface RainbowPreset { id: string; label: string; rate: number; note: string }
export interface HistoryPoint { day: string; owned: number }
export const dayAfter = (days: number) => new Date(Date.now() + days * 86400000);
export const dateLabel = (date: Date) => i18n.t('blessingForecast.month', { year: date.getFullYear(), month: date.getMonth() + 1 });
const DAY_MS = 86400000;
const SAVED = 'maapetit.collectionForecast.v1';

function loadSaved() {
  try { return JSON.parse(localStorage.getItem(SAVED) ?? '{}') as Record<string, number | string>; } catch { return {}; }
}

const METRIC_IDS = ['colors', 'bling', 'particles', 'embryos', 'capacity'] as const;
type Metric = (typeof METRIC_IDS)[number];
const metricLabel = (metric: Metric) => i18n.t(`blessingForecast.metric.${metric}`);
const metricUnit = (metric: Metric) => i18n.t(`blessingForecast.unit.${metric}`);

const compact = (value: number) => {
  const rounded = Math.round(value);
  return new Intl.NumberFormat(i18n.language, {
    notation: rounded >= 10000 ? 'compact' : 'standard',
    maximumFractionDigits: rounded >= 1000000 ? 0 : 1,
  }).format(rounded);
};
const fullDate = (date: Date) => i18n.t('blessingForecast.fullDate', {
  year: date.getFullYear(), month: date.getMonth() + 1, day: date.getDate(),
});
const seriesOf = (result: ForecastResult, metric: Metric): ForecastSeries => metric === 'colors' ? result : result.resources[metric];

function ForecastChart({ result, history, metric }: { result: ForecastResult; history: HistoryPoint[]; metric: Metric }) {
  const { t } = useTranslation();
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(720);
  const [hover, setHover] = useState<number | null>(null);
  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(320, entry.contentRect.width)));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const series = seriesOf(result, metric);
  const colors = metric === 'colors';
  const height = 260;
  const margin = { left: 52, right: 14, top: 12, bottom: 26 };
  const past = colors ? history.map((point) => ({ x: Math.round((new Date(point.day).getTime() - Date.now()) / DAY_MS), y: point.owned })) : [];
  const start = Math.min(0, ...past.map((point) => point.x));
  const end = Math.max(1, result.days[result.days.length - 1]);
  const top = colors ? result.total || 1 : Math.max(1, ...series.high) * 1.05;
  const scaleX = (day: number) => margin.left + (day - start) / (end - start) * (width - margin.left - margin.right);
  const scaleY = (value: number) => margin.top + (1 - value / top) * (height - margin.top - margin.bottom);
  const line = (values: number[]) => values.map((value, index) => `${index ? 'L' : 'M'}${scaleX(result.days[index]).toFixed(1)} ${scaleY(value).toFixed(1)}`).join('');
  const band = `${line(series.high)}L${[...series.low].reverse().map((value, index) => `${scaleX(result.days[result.days.length - 1 - index]).toFixed(1)} ${scaleY(value).toFixed(1)}`).join('L')}Z`;
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((share) => top * share);
  const xTicks = useMemo(() => {
    const months = end <= 400 ? 3 : end <= 900 ? 6 : 12;
    const ticks: { day: number; label: string }[] = [];
    const cursor = new Date(); cursor.setDate(1); cursor.setHours(0, 0, 0, 0);
    cursor.setMonth(cursor.getMonth() + months - cursor.getMonth() % months);
    while (ticks.length < 12) {
      const day = (cursor.getTime() - Date.now()) / DAY_MS;
      if (day > end) break;
      ticks.push({ day, label: `${String(cursor.getFullYear()).slice(2)}.${String(cursor.getMonth() + 1).padStart(2, '0')}` });
      cursor.setMonth(cursor.getMonth() + months);
    }
    return ticks;
  }, [end]);
  const hovered = hover === null ? null : result.days.findIndex((day) => day >= hover);
  const pointer = hovered !== null && hovered >= 0 ? hovered : null;
  const currentLabel = metricLabel(metric);
  return <div ref={box} className="relative">
    <svg width={width} height={height} role="img" aria-label={t('blessingForecast.ariaChart', { label: currentLabel, value: compact(series.median[0]) })}
      onMouseMove={(event) => {
        const bounds = event.currentTarget.getBoundingClientRect();
        const day = start + (event.clientX - bounds.left - margin.left) / (width - margin.left - margin.right) * (end - start);
        setHover(day >= 0 && day <= end ? day : null);
      }} onMouseLeave={() => setHover(null)}>
      {yTicks.map((tick) => <g key={tick}>
        <line x1={margin.left} x2={width - margin.right} y1={scaleY(tick)} y2={scaleY(tick)} stroke="var(--color-border)" strokeWidth={1} />
        <text x={margin.left - 6} y={scaleY(tick) + 4} textAnchor="end" fontSize={11} fill="var(--color-text-muted)">{compact(tick)}</text>
      </g>)}
      {xTicks.map((tick) => <text key={tick.label} x={scaleX(tick.day)} y={height - 8} textAnchor="middle" fontSize={11} fill="var(--color-text-muted)">{tick.label}</text>)}
      <path d={band} fill="var(--color-accent)" opacity={0.14} />
      <path d={line(series.median)} fill="none" stroke="var(--color-accent)" strokeWidth={2} strokeLinejoin="round" />
      {past.length > 1 && <path d={past.map((point, index) => `${index ? 'L' : 'M'}${scaleX(point.x).toFixed(1)} ${scaleY(point.y).toFixed(1)}`).join('')} fill="none" stroke="var(--color-text-primary)" strokeWidth={2} strokeLinejoin="round" />}
      <circle cx={scaleX(0)} cy={scaleY(series.median[0])} r={4} fill="var(--color-text-primary)" stroke="var(--color-bg-secondary)" strokeWidth={2} />
      {pointer !== null && <g>
        <line x1={scaleX(result.days[pointer])} x2={scaleX(result.days[pointer])} y1={margin.top} y2={height - margin.bottom} stroke="var(--color-text-muted)" strokeWidth={1} strokeDasharray="3 3" />
        <circle cx={scaleX(result.days[pointer])} cy={scaleY(series.median[pointer])} r={4} fill="var(--color-accent)" stroke="var(--color-bg-secondary)" strokeWidth={2} />
      </g>}
    </svg>
    {pointer !== null && <div className="pointer-events-none absolute top-2 min-w-44 rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs shadow-md"
      style={scaleX(result.days[pointer]) > width / 2 ? { right: width - scaleX(result.days[pointer]) + 10 } : { left: scaleX(result.days[pointer]) + 10 }}>
      <p className="font-medium tabular-nums">{fullDate(dayAfter(result.days[pointer]))}</p>
      <dl className="mt-1 space-y-0.5 tabular-nums">{METRIC_IDS.map((id) => {
        const values = seriesOf(result, id);
        return <div key={id} className={clsx('flex justify-between gap-4', id === metric ? 'font-medium text-text-primary' : 'text-text-secondary')}>
          <dt>{metricLabel(id)}</dt><dd>{t('blessingForecast.aboutValue', { value: compact(values.median[pointer]), unit: metricUnit(id) })}</dd></div>;
      })}</dl>
      <p className="mt-1 tabular-nums text-text-muted">{t('blessingForecast.band', { label: currentLabel, low: compact(series.low[pointer]), high: compact(series.high[pointer]) })}</p>
    </div>}
  </div>;
}

const CONTROL = 'w-full rounded-lg border border-border bg-bg-primary px-2 py-1.5 text-sm tabular-nums outline-none focus:border-accent';

export function BlessingForecast({ input, presets, defaultPreset, history }: {
  input: Omit<ForecastInput, 'rainbow' | 'runsPerDay' | 'blingPerDay' | 'blingPerRun'> & { blingPerRun: number };
  presets: RainbowPreset[]; defaultPreset: string; history: HistoryPoint[];
}) {
  const { t } = useTranslation();
  const saved = useMemo(loadSaved, []);
  const [preset, setPreset] = useState(String(saved.preset ?? ''));
  const [energy, setEnergy] = useState(Number(saved.energy ?? 280));
  const [income, setIncome] = useState(Number(saved.income ?? 76000));
  const [extraBling, setExtraBling] = useState(0);
  const [extraParticles, setExtraParticles] = useState(0);
  const [result, setResult] = useState<ForecastResult | null>(null);
  const [busy, setBusy] = useState(true);
  const [metric, setMetric] = useState<Metric>('colors');
  const chosen = presets.find((item) => item.id === preset) ?? presets.find((item) => item.id === defaultPreset) ?? presets[0];
  const rainbow = chosen?.rate ?? 0.054;
  const key = JSON.stringify({ input, rainbow, energy, income, extraBling, extraParticles });

  useEffect(() => {
    try { localStorage.setItem(SAVED, JSON.stringify({ preset, energy, income })); } catch { /* Convenience only. */ }
  }, [preset, energy, income]);
  useEffect(() => {
    setBusy(true);
    const worker = new Worker(new URL('../services/collectionForecast.worker.ts', import.meta.url), { type: 'module' });
    const timer = setTimeout(() => worker.postMessage({
      ...input, rainbow, runsPerDay: energy / 40, blingPerDay: income,
      bling: input.bling + extraBling, particles: input.particles + extraParticles,
    } satisfies ForecastInput), 150);
    worker.onmessage = (event: MessageEvent<{ result?: ForecastResult }>) => {
      if (event.data.result) setResult(event.data.result);
      setBusy(false);
      worker.terminate();
    };
    worker.onerror = () => { setBusy(false); worker.terminate(); };
    return () => { clearTimeout(timer); worker.terminate(); };
    // The serialized key covers every input to the simulation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const all = result?.milestones.find((item) => item.key === 'all');
  const left = result ? result.total - result.owned : 0;
  return <section className="rounded-xl border border-border bg-bg-secondary p-4" aria-label={t('blessingForecast.section')}>
    <div className="flex flex-wrap items-end gap-x-6 gap-y-2">
      <div>
        <p className="text-xs text-text-secondary">{t('blessingForecast.etaLabel')}</p>
        <p className="mt-1 flex items-center gap-2 text-2xl font-semibold tabular-nums">
          {!left && result ? t('blessingForecast.done') : all?.day != null ? dateLabel(dayAfter(all.day)) : result ? t('blessingForecast.overTenYears') : t('blessingForecast.calculating')}
          {busy && <Loader2 className="h-4 w-4 animate-spin text-text-muted" />}
        </p>
      </div>
      {all?.day != null && <p className="pb-1 text-xs text-text-secondary tabular-nums">{t('blessingForecast.etaRange', { days: all.day, low: all.low, high: all.high })}</p>}
      <div className="ml-auto flex items-center gap-4 pb-1 text-xs text-text-secondary">
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 rounded-lg bg-text-primary" />{t('blessingForecast.actual')}</span>
        <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 rounded-lg bg-accent" />{t('blessingForecast.median')}</span>
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-4 rounded-sm bg-accent/15" />{t('blessingForecast.bandLabel')}</span>
      </div>
    </div>
    <div className="mt-3"><Segmented label={t('blessingForecast.trend')} value={metric} onChange={setMetric} options={METRIC_IDS.map((id) => [id, metricLabel(id)] as const)} /></div>
    <div className="mt-2">{result ? <ForecastChart result={result} history={history} metric={metric} /> : <div className="h-[260px]" />}</div>
    {result && <ol className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-5">{[...result.milestones].sort((a, b) => (a.day ?? Infinity) - (b.day ?? Infinity)).map((item) =>
      <li key={item.key} className="rounded-lg bg-bg-primary px-3 py-2">
        <p className="text-sm font-medium tabular-nums">{item.day === null ? '—' : dateLabel(dayAfter(item.day))}</p>
        <p className="mt-0.5 text-xs leading-5 text-text-secondary">{t(`blessingForecast.milestone.${item.key}`, { defaultValue: item.label })}</p>
      </li>)}</ol>}
    <details className="mt-3 rounded-lg border border-border px-3 py-2">
      <summary className="cursor-pointer text-sm">{t('blessingForecast.assumptions')}</summary>
      <div className="mt-3 space-y-3">
        <div><p className="mb-1.5 text-xs text-text-secondary">{t('blessingForecast.rainbowRate')}</p>
          <div className="flex flex-wrap gap-1.5">{presets.map((item) => <button key={item.id} onClick={() => setPreset(item.id)} aria-pressed={item.id === chosen?.id} title={item.note}
            className={clsx('rounded-lg border px-2.5 py-1 text-xs tabular-nums', item.id === chosen?.id ? 'border-accent bg-accent/10 text-accent' : 'border-border hover:bg-bg-hover')}>
            {item.label} {(item.rate * 100).toFixed(1)}%</button>)}</div>
          {chosen && <p className="mt-1.5 text-xs text-text-muted">{chosen.note}</p>}
        </div>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <label className="space-y-1 text-xs text-text-secondary"><span>{t('blessingForecast.energyPerDay')}</span><input className={CONTROL} type="number" min={40} step={40} value={energy} onChange={(event) => setEnergy(Math.max(40, Number(event.target.value) || 40))} /></label>
          <label className="space-y-1 text-xs text-text-secondary"><span>{t('blessingForecast.blingIncome')}</span><input className={CONTROL} type="number" min={0} step={10000} value={income} onChange={(event) => setIncome(Math.max(0, Number(event.target.value) || 0))} /></label>
          <label className="space-y-1 text-xs text-text-secondary"><span>{t('blessingForecast.extraBling')}</span><input className={CONTROL} type="number" min={0} step={1000000} value={extraBling} onChange={(event) => setExtraBling(Math.max(0, Number(event.target.value) || 0))} /></label>
          <label className="space-y-1 text-xs text-text-secondary"><span>{t('blessingForecast.extraParticles')}</span><input className={CONTROL} type="number" min={0} step={1000} value={extraParticles} onChange={(event) => setExtraParticles(Math.max(0, Number(event.target.value) || 0))} /></label>
        </div>
        <p className="text-xs leading-5 text-text-muted">{t('blessingForecast.simNote')}</p>
      </div>
    </details>
  </section>;
}
