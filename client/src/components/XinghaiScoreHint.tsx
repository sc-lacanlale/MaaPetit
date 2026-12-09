import { useAccountStateStore, gameDay, type AccountView } from '@/stores/accountStateStore';
import type { OptionValue } from '@/types/interface';
import { AlertCircle } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';

/** What a collapsed star-sea task should say: today's reachable score and how many tasks are on. */
export function xinghaiSummary(values: Record<string, OptionValue>, rotation: AccountView['rotation'] | undefined) {
  if (!rotation) return null;
  const selected = (key: string) => {
    const value = values[`XinghaiTask_${key}`];
    return value?.type === 'switch' ? value.value : true;
  };
  const today = gameDay();
  const index = ((Math.floor((Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()) -
    Date.parse(rotation.anchor + 'T00:00:00Z')) / 86400000) % 8) + 8) % 8;
  const adapted = Object.entries(rotation.tasks).filter(([key, task]) => task.adapted && key !== 'crystal').map(([key]) => key);
  const todayTasks = rotation.cycles[index]?.tasks ?? [];
  return {
    reachable: todayTasks.filter((key) => rotation.tasks[key]?.adapted && (key === 'crystal'
      ? values.XinghaiForceCrystal?.type !== 'switch' || values.XinghaiForceCrystal.value : selected(key)))
      .reduce((sum, key) => sum + (rotation.tasks[key].score ?? 0), 0),
    target: rotation.target_score,
    enabled: adapted.filter(selected).length,
    total: adapted.length,
  };
}

export function XinghaiScoreHint({ values, compact = false }: {
  values: Record<string, OptionValue>;
  compact?: boolean;
}) {
  const { t } = useTranslation();
  const rotation = useAccountStateStore((s) => s.data?.rotation);
  const loading = useAccountStateStore((s) => s.loading);
  const error = useAccountStateStore((s) => s.error);
  if (!rotation) return compact ? null : (
    <p className="text-xs text-text-muted" role="status">
      {error ? t('wardrobe.xinghai.loadFail') : loading
        ? t('wardrobe.xinghai.loading') : t('wardrobe.xinghai.missing')}
    </p>
  );
  const selected = (key: string) => {
    const value = values[key === "crystal" ? "XinghaiForceCrystal" : `XinghaiTask_${key}`];
    return value?.type === 'switch' ? value.value : true;
  };
  const today = gameDay();
  const index = ((Math.floor((Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()) -
    Date.parse(rotation.anchor + 'T00:00:00Z')) / 86400000) % 8) + 8) % 8;
  const cycles = rotation.cycles.map((cycle, i) => {
    const adapted = cycle.tasks.filter((key) => rotation.tasks[key]?.adapted);
    const maximum = adapted.filter(selected).reduce((n, key) => n + (rotation.tasks[key].score ?? 0), 0);
    const disabled = adapted.filter((key) => !selected(key)).map((key) => rotation.tasks[key].label);
    const unsupported = cycle.tasks.filter((key) => !rotation.tasks[key]?.adapted)
      .map((key) => rotation.tasks[key]?.label ?? key);
    return { ...cycle, i, maximum, disabled, unsupported, insufficient: maximum < rotation.target_score };
  });
  const warnings = cycles.filter((cycle) => cycle.insufficient);
  if (compact) {
    if (!warnings.length) return null;
    const current = warnings.find((warning) => warning.i === index);
    return (
      <p className="flex items-start gap-1.5 text-xs text-warning" role="status">
        <AlertCircle className="w-3.5 h-3.5 shrink-0" />
        <span>{t('wardrobe.xinghai.compactWarn', {
          count: warnings.length,
          target: rotation.target_score,
          today: current ? t('wardrobe.xinghai.todayMax', { score: current.maximum }) : '',
        })}</span>
      </p>
    );
  }
  return (
    <div className="rounded-lg border border-border bg-bg-secondary overflow-hidden text-xs text-text-secondary">
      <div className="flex items-center justify-between gap-3 border-b border-border px-3 py-2">
        <span className="font-medium text-text-primary">{t('wardrobe.xinghai.rotation')}</span>
        <span className="text-text-muted">{t('wardrobe.xinghai.todayDay', { day: index + 1 })}</span>
      </div>
      <div className="divide-y divide-border" aria-live="polite">
        {cycles.map((cycle) => (
          <div key={cycle.i} className={clsx('px-3 py-2', cycle.insufficient && 'bg-warning/5')}>
            <div className="flex items-start gap-3">
              <div className="w-14 shrink-0 pt-0.5">
                <span className={clsx('font-medium', cycle.insufficient ? 'text-warning' : 'text-text-primary')}>{t('wardrobe.xinghai.day', { day: cycle.i + 1 })}</span>
                {cycle.i === index && <span className="mt-1 block w-fit rounded-lg bg-accent/10 px-1 text-[10px] text-accent">{t('wardrobe.today')}</span>}
              </div>
              <div className="min-w-0 flex-1 space-y-1.5">
                <div className="flex flex-wrap gap-x-2 gap-y-1 leading-5">
                  {cycle.tasks.map((key) => {
                    const task = rotation.tasks[key];
                    const enabled = task?.adapted && selected(key);
                    return <span key={key} className={clsx(enabled ? 'text-text-secondary' : 'text-text-muted', task?.adapted && !enabled && 'line-through')}
                      title={!task?.adapted ? t('wardrobe.xinghai.notAdaptedTitle') : enabled ? t('wardrobe.points', { score: task.score ?? 0 }) : t('wardrobe.xinghai.disabledTitle')}>
                      {task?.label ?? key}{!task?.adapted && <span className="text-[10px]">{t('wardrobe.xinghai.unsupportedMark')}</span>}
                    </span>;
                  })}
                </div>
                {cycle.insufficient && <p className="flex items-start gap-1 text-warning leading-5">
                  <AlertCircle className="mt-0.5 w-3.5 h-3.5 shrink-0" />
                  <span>{t('wardrobe.xinghai.cannotReach', {
                    target: rotation.target_score,
                    details: [
                      cycle.disabled.length ? t('wardrobe.xinghai.disabledList', { names: cycle.disabled.join(t('wardrobe.sep')) }) : '',
                      cycle.unsupported.length ? t('wardrobe.xinghai.unsupportedList', { names: cycle.unsupported.join(t('wardrobe.sep')) }) : '',
                    ].filter(Boolean).join(t('wardrobe.sepSemi')),
                  })}</span>
                </p>}
              </div>
              <span className={clsx('shrink-0 pt-0.5 tabular-nums', cycle.insufficient ? 'text-warning font-medium' : 'text-text-secondary')}
                title={t('wardrobe.xinghai.totalTitle', { score: cycle.maximum, target: rotation.target_score })}>
                {Math.min(cycle.maximum, rotation.target_score)} / {rotation.target_score}
              </span>
            </div>
          </div>
        ))}
      </div>
      <p className="border-t border-border px-3 py-2 text-text-muted">{t('wardrobe.xinghai.footnote')}</p>
    </div>
  );
}
