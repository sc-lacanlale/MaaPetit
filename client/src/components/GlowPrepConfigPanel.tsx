import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Calculator, Check, Plus, RotateCcw, Sparkles, X } from 'lucide-react';
import i18n from '@/i18n';
import clsx from 'clsx';
import { toast } from 'sonner';
import { useAppStore } from '@/stores/appStore';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { loadScoring, saveMaterialPlan } from '@/services/scoring/api';
import type { MaterialsState } from '@/services/scoring/types';

export interface GlowMaterialDef {
  id: string;
  group: 'basic' | 'vortex' | 'chroma';
  drop: number;
  energy: number;
  quickSteps: number[];
}

export const GLOW_MATERIAL_DEFS: GlowMaterialDef[] = [
  { id: '50361309', group: 'basic', drop: 80, energy: 10, quickSteps: [800, 4000] },
  { id: '3448636403', group: 'basic', drop: 150, energy: 10, quickSteps: [1500, 6000] },
  { id: '992617511', group: 'basic', drop: 20000, energy: 10, quickSteps: [160000, 640000] },
  { id: '2431685856', group: 'vortex', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '2299563415', group: 'vortex', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '201359675', group: 'vortex', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '2201002702', group: 'vortex', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '102807154', group: 'vortex', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '530602518', group: 'chroma', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '2628798194', group: 'chroma', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '432042829', group: 'chroma', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '2530246569', group: 'chroma', drop: 50, energy: 40, quickSteps: [100, 300] },
  { id: '333473796', group: 'chroma', drop: 50, energy: 40, quickSteps: [100, 300] },
];

const field = 'rounded-lg border border-border bg-bg-secondary px-2 py-1 text-xs outline-none focus:border-accent';
const num = (v: number) => v.toLocaleString(i18n.language);
const materialName = (id: string) => i18n.t(`glowPrep.mat.${id}.name`);
const quickLabel = (delta: number) => delta >= 10000 && delta % 10000 === 0
  ? i18n.t('glowPrep.plusWan', { n: delta / 10000 })
  : `+${delta}`;
const hasPositiveTargets = (m?: MaterialsState | null) =>
  Object.values(m?.glow_plan?.targets ?? {}).some((v) => Number(v) > 0);

export function GlowPrepConfigPanel({ compact = false, externalMaterials, accountKey: propKey, onChanged }: {
  compact?: boolean;
  externalMaterials?: MaterialsState | null;
  accountKey?: string;
  onChanged?: (next: MaterialsState) => void;
}) {
  const { t } = useTranslation();
  const activeUid = useAccountStateStore((state) => state.data?.uid);
  const setCurrentPage = useAppStore((state) => state.setCurrentPage);
  const [accountKey, setAccountKey] = useState(propKey ?? '');
  const [materials, setMaterials] = useState<MaterialsState>(externalMaterials ?? {});
  const [tab, setTab] = useState<'active' | 'vortex' | 'chroma' | 'basic'>(() =>
    hasPositiveTargets(externalMaterials) ? 'active' : 'vortex',
  );
  const initializedAccountRef = useRef<string | null>(
    propKey && externalMaterials !== undefined ? propKey : null,
  );

  useEffect(() => {
    if (propKey && externalMaterials !== undefined) {
      setAccountKey(propKey);
      setMaterials(externalMaterials ?? {});
      if (initializedAccountRef.current !== propKey) {
        initializedAccountRef.current = propKey;
        setTab(hasPositiveTargets(externalMaterials) ? 'active' : 'vortex');
      }
      return;
    }
    let cancelled = false;
    void loadScoring().then((res) => {
      if (cancelled) return;
      setAccountKey(res.account_key);
      const nextMats = res.materials ?? {};
      setMaterials(nextMats);
      if (initializedAccountRef.current !== res.account_key) {
        initializedAccountRef.current = res.account_key;
        setTab(hasPositiveTargets(nextMats) ? 'active' : 'vortex');
      }
    }).catch(() => {});
    return () => { cancelled = true; };
  }, [activeUid, propKey, externalMaterials]);

  const inventory = materials.inventory ?? {};
  const targets = materials.glow_plan?.targets ?? {};
  const activeDefs = useMemo(() => GLOW_MATERIAL_DEFS.filter((d) => (targets[d.id] ?? 0) > 0), [targets]);

  function saveTargets(nextTargets: Record<string, number>, label?: string) {
    if (!accountKey) {
      toast.error(t('glowPrep.connectFirst'));
      return;
    }
    const cleaned = Object.fromEntries(Object.entries(nextTargets).filter(([, v]) => Number.isFinite(v) && v > 0));
    const hasRemaining = Object.entries(cleaned).some(([id, t]) => t > Number(inventory[id] ?? 0));
    const next: MaterialsState = {
      ...materials,
      glow_plan: Object.keys(cleaned).length ? {
        enabled: true,
        completed: !hasRemaining,
        source_label: label ?? materials.glow_plan?.source_label ?? t('glowPrep.manualTarget'),
        targets: cleaned,
        updated_at: new Date().toISOString(),
      } : null,
    };
    setMaterials(next);
    onChanged?.(next);
    void saveMaterialPlan(accountKey, next).catch((err) => toast.error(String(err)));
  }

  function setTarget(id: string, value: number) {
    const next = { ...targets };
    if (!value || value <= 0) delete next[id];
    else next[id] = Math.round(value);
    saveTargets(next, t('glowPrep.manualTarget'));
  }

  function addTargetDelta(id: string, delta: number) {
    const curStock = Number(inventory[id] ?? 0);
    const curTarget = Number(targets[id] ?? 0);
    const base = Math.max(curStock, curTarget);
    setTarget(id, base + delta);
  }

  const totalEnergy = useMemo(() => activeDefs.reduce((sum, d) => {
    const deficit = Math.max(0, (targets[d.id] ?? 0) - Number(inventory[d.id] ?? 0));
    return sum + Math.ceil(deficit / d.drop) * d.energy;
  }, 0), [activeDefs, targets, inventory]);

  const shownDefs = tab === 'active'
    ? activeDefs
    : GLOW_MATERIAL_DEFS.filter((d) => d.group === tab);

  return (
    <div className={clsx('space-y-3', !compact && 'rounded-xl border border-border bg-bg-secondary p-4')}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-text-primary">
            <Sparkles className="h-3.5 w-3.5 text-accent" />
            {t('glowPrep.title')}
            {activeDefs.length > 0 && (
              <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[11px] text-accent">
                {t('glowPrep.targetSummary', {
                  count: activeDefs.length,
                  status: totalEnergy > 0 ? t('glowPrep.energyLeft', { energy: num(totalEnergy) }) : t('glowPrep.allMet'),
                })}
              </span>
            )}
          </span>
          <p className="mt-0.5 text-[11px] text-text-secondary">
            {t('glowPrep.hint')}
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          {compact && (
            <button type="button" onClick={() => setCurrentPage('wardrobe')}
              className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2 py-1 text-[11px] text-text-secondary hover:bg-bg-hover">
              <Calculator className="h-3 w-3" />{t('glowPrep.importOutfits')}
            </button>
          )}
          {activeDefs.length > 0 && (
            <button type="button" onClick={() => saveTargets({}, '')}
              className="inline-flex items-center gap-1 rounded-lg border border-border bg-bg-secondary px-2 py-1 text-[11px] text-text-secondary hover:bg-bg-hover">
              <RotateCcw className="h-3 w-3" />{t('glowPrep.clearTargets')}
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap gap-1 rounded-lg bg-bg-secondary p-0.5 border border-border">
        {([
          ['active', t('glowPrep.tabActive', { count: activeDefs.length })],
          ['vortex', t('glowPrep.tabVortex')],
          ['chroma', t('glowPrep.tabChroma')],
          ['basic', t('glowPrep.tabBasic')],
        ] as const).map(([id, label]) => (
          <button key={id} type="button" onClick={() => setTab(id)}
            className={clsx('rounded-md px-2.5 py-1 text-xs transition-colors',
              tab === id ? 'bg-accent/15 font-medium text-accent' : 'text-text-secondary hover:text-text-primary')}>
            {label}
          </button>
        ))}
      </div>

      {shownDefs.length === 0 ? (
        <div className="rounded-lg border border-dashed border-border bg-bg-primary px-4 py-5 text-center text-xs text-text-secondary">
          {t('glowPrep.empty')}
        </div>
      ) : (
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        {shownDefs.map((def) => {
          const cur = Number(inventory[def.id] ?? 0);
          const target = Number(targets[def.id] ?? 0);
          const deficit = Math.max(0, target - cur);
          const runs = Math.ceil(deficit / def.drop);
          return (
            <div key={def.id} className={clsx('rounded-lg border p-2.5 text-xs transition-colors',
              target > 0 ? 'border-accent/40 bg-accent/5' : 'border-border bg-bg-primary')}>
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <strong className="text-text-primary">{materialName(def.id)}</strong>
                  <span className="ml-1.5 text-[11px] text-text-muted">{t('glowPrep.stock', { value: num(cur) })}</span>
                </div>
                {target > 0 && (
                  <button type="button" onClick={() => setTarget(def.id, 0)} title={t('glowPrep.clearOne')}
                    className="rounded p-0.5 text-text-muted hover:bg-bg-hover hover:text-text-primary">
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
              <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5">
                <label className="flex items-center gap-1 text-[11px] text-text-secondary">
                  <span>{t('glowPrep.target')}</span>
                  <input aria-label={t('glowPrep.targetStock', { name: materialName(def.id) })} type="number" min="0" placeholder={t('glowPrep.unset')}
                    value={target || ''}
                    onChange={(e) => setTarget(def.id, e.target.value === '' ? 0 : Number(e.target.value))}
                    className={clsx(field, '!w-20 text-center tabular-nums')} />
                </label>
                <div className="flex items-center gap-1">
                  {def.quickSteps.map((delta) => {
                    const label = quickLabel(delta);
                    return (
                    <button key={delta} type="button" onClick={() => addTargetDelta(def.id, delta)}
                      className="inline-flex items-center rounded border border-border bg-bg-secondary px-1.5 py-0.5 text-[11px] text-text-secondary hover:border-accent hover:text-accent"
                      title={t('glowPrep.addOnTop', { amount: label })}>
                      <Plus className="h-2.5 w-2.5" />{label.replace(/^\+/, '')}
                    </button>
                    );
                  })}
                </div>
              </div>
              {target > 0 && (
                <p className="mt-1.5 text-[11px]">
                  {deficit > 0 ? (
                    <span className="text-accent">{t('glowPrep.deficit', { value: num(deficit), runs, energy: runs * def.energy })}</span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-success"><Check className="h-3 w-3" />{t('glowPrep.reached')}</span>
                  )}
                </p>
              )}
            </div>
          );
        })}
      </div>
      )}
    </div>
  );
}
