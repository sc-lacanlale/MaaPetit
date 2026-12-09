import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';
import { Check, Flame, Hammer, Sparkles } from 'lucide-react';
import clsx from 'clsx';
import { useAppStore } from '@/stores/appStore';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { getBlessingProgress } from '@/utils/blessingProgress';
import { realmCollectionEnabled, realmCraftingEnabled } from '@/utils/nikkiOptions';
import type { OptionValue } from '@/types/interface';

/** The realm modes share the weekly step but keep separate settings. */
export function RealmModeSwitch({ instanceId, taskId, values, disabled }: {
  instanceId: string; taskId: string; values: Record<string, OptionValue>; disabled: boolean;
}) {
  const { t } = useTranslation();
  const setTaskOptionValue = useAppStore((state) => state.setTaskOptionValue);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const account = useAccountStateStore((state) => state.data);
  const progress = useMemo(() => getBlessingProgress(account), [account]);
  const collection = realmCollectionEnabled(values);
  const crafting = realmCraftingEnabled(values);
  const activeMode = collection ? 'blessing' : crafting ? 'crafting' : 'daily';
  const decompose = values.CollectionDecompose?.type === 'switch' && values.CollectionDecompose.value;
  const autoBling = values.CollectionBling?.type !== 'switch' || values.CollectionBling.value;
  const modes = [
    { id: 'daily' as const, icon: Flame, title: t('realm.daily'), detail: t('realm.dailyDetail') },
    { id: 'blessing' as const, icon: Sparkles, title: t('realm.blessing'), detail: t('realm.blessingDetail') },
    { id: 'crafting' as const, icon: Hammer, title: t('realm.crafting'), detail: t('realm.craftingDetail') },
  ];
  const steps = [
    ...(progress.known ? [] : [t('realm.stepSort')]),
    t('realm.stepLikely'),
    autoBling ? t('realm.stepBlingOrBase') : t('realm.stepFarmColor'),
    t('realm.stepUpgrade'),
  ];

  function selectMode(mode: 'daily' | 'blessing' | 'crafting') {
    setTaskOptionValue(instanceId, taskId, 'CollectionMode', { type: 'switch', value: mode === 'blessing' });
    setTaskOptionValue(instanceId, taskId, 'CraftingCollectionMode', { type: 'switch', value: mode === 'crafting' });
  }

  return <div className="mb-4 space-y-2">
    <div role="radiogroup" aria-label={t('realm.modeGroup')} className="grid grid-cols-1 gap-2 sm:grid-cols-3">
      {modes.map(({ id, icon: Icon, title, detail }) => {
        const active = activeMode === id;
        return <button key={id} type="button" role="radio" aria-checked={active} disabled={disabled}
          onClick={() => selectMode(id)}
          className={clsx('relative rounded-lg border p-3 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60',
            active ? 'border-accent bg-accent/10' : 'border-border bg-bg-primary hover:bg-bg-hover')}>
          <span className="flex items-center gap-2 text-sm font-semibold">
            <Icon className={clsx('h-4 w-4 shrink-0', active ? 'text-accent' : 'text-text-muted')} />
            <span className="truncate">{title}</span>
            {active && <Check className="ml-auto h-4 w-4 shrink-0 text-accent" />}
          </span>
          <span className="mt-1.5 block text-xs leading-5 text-text-secondary">{detail}</span>
        </button>;
      })}
    </div>
    {collection && <div className="rounded-lg border border-border bg-bg-primary px-3 py-2.5 text-xs">
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-text-secondary">{steps.map((step, index) =>
        <span key={step} className="flex items-center gap-1.5">{index > 0 && <span className="text-text-muted">→</span>}{step}</span>)}</div>
      <p className="mt-1.5 text-text-muted">{progress.known
        ? t('realm.progressKnown', { owned: progress.owned.size, target: progress.target })
        : t('realm.progressUnknown')}</p>
      {decompose && <p className="mt-1.5 text-warning">{t('realm.decomposeWarn')}</p>}
    </div>}
    {crafting && <div className="rounded-lg border border-border bg-bg-primary px-3 py-2.5 text-xs text-text-secondary">
      <p>{t('realm.craftingBody')}</p>
      <button type="button" onClick={() => setCurrentPage('wardrobe')} className="mt-1.5 font-medium text-accent hover:underline">
        {t('realm.openWardrobe')}
      </button>
    </div>}
  </div>;
}
