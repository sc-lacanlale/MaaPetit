import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Check, Hammer, Loader2 } from 'lucide-react';
import clsx from 'clsx';
import { toast } from 'sonner';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { loadScoring, saveMaterialPlan } from '@/services/scoring/api';
import { buildOwnedProfile } from '@/services/scoring/profile';
import { emptySettings, type MaterialsState, type ScoringPayload } from '@/services/scoring/types';
import { GlowPrepConfigPanel } from './GlowPrepConfigPanel';
import { Segmented, Stat } from './ui/FeaturePage';

const field = 'rounded-lg border border-border bg-bg-primary px-2.5 py-1 text-xs outline-none focus:border-accent';
const card = 'rounded-xl border border-border bg-bg-secondary p-4';
const num = (v: number) => v.toLocaleString('zh-CN');

export function WardrobeCraftingPlanner({ refreshToken }: { refreshToken: number }) {
  const { t } = useTranslation();
  const activeUid = useAccountStateStore((state) => state.data?.uid);
  const [payload, setPayload] = useState<ScoringPayload | null>(null);
  const [materials, setMaterials] = useState<MaterialsState>({});
  const [loading, setLoading] = useState(true);
  const [showGlowStock, setShowGlowStock] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void loadScoring().then((next) => {
      if (cancelled) return;
      setPayload(next);
      setMaterials(next.materials ?? {});
    }).catch(() => {}).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [activeUid, refreshToken]);

  const profile = useMemo(() => payload ? buildOwnedProfile(payload, payload.settings ?? emptySettings()) : null, [payload]);
  const ownedIds = useMemo(() => new Set(profile?.items.map((i) => i.id) ?? []), [profile]);
  const scope = materials.crafting_scope ?? 'all';
  const inventory = materials.inventory ?? {};
  const craftingCatalog = payload?.crafting_catalog;

  function persist(next: MaterialsState) {
    setMaterials(next);
    if (payload) void saveMaterialPlan(payload.account_key, next).catch((err) => toast.error(String(err)));
  }

  function setStock(mid: string, val: number) {
    const nextInv = { ...inventory, [mid]: Math.max(0, Math.round(val)) };
    persist({ ...materials, inventory: nextInv, inventory_updated_at: new Date().toISOString() });
  }

  const summary = useMemo(() => {
    if (!craftingCatalog) return null;
    const wbKey = payload?.snapshot ? `${payload.snapshot.updated_at ?? ''}:${payload.snapshot.scanned_count ?? 0}` : '';
    const consumedMap = wbKey && materials.wardrobe_baseline_key === wbKey ? (materials.crafted_consumed ?? {}) : {};
    const activeSketches = craftingCatalog.sketches.filter((s) => scope === 'all' || s.category === 'suit');
    const uncrafted = activeSketches.filter((s) => !ownedIds.has(s.id));
    const required: Record<string, number> = {};
    for (const sketch of uncrafted) {
      for (const [mid, cnt] of Object.entries(sketch.costs)) {
        required[mid] = (required[mid] ?? 0) + cnt;
      }
    }
    const crystals = Object.values(craftingCatalog.materials)
      .filter((m) => m.kind === 'monster_craft')
      .map((meta) => {
        const rawReq = required[meta.id] ?? 0;
        const consumed = Math.max(0, Number(consumedMap[meta.id] ?? 0));
        const req = Math.max(0, rawReq - consumed);
        const cur = Number(inventory[meta.id] ?? 0);
        const deficit = Math.max(0, req - cur);
        const runs = Math.ceil(deficit / (meta.drop ?? 5));
        return { meta, rawReq, consumed, req, cur, deficit, runs, energy: runs * (meta.energy ?? 40) };
      })
      .sort((a, b) => b.deficit - a.deficit || b.req - a.req);

    const worldMats = Object.entries(required)
      .filter(([mid]) => craftingCatalog.materials[mid]?.kind === 'world')
      .map(([mid, req]) => ({ id: mid, name: craftingCatalog.materials[mid]?.name ?? mid, req }))
      .sort((a, b) => b.req - a.req);

    const totalDeficit = crystals.reduce((s, c) => s + c.deficit, 0);
    const totalEnergy = crystals.reduce((s, c) => s + c.energy, 0);
    const totalConsumed = crystals.reduce((s, c) => s + c.consumed, 0);
    return {
      totalSketches: activeSketches.length,
      craftedCount: activeSketches.length - uncrafted.length,
      uncraftedCount: uncrafted.length,
      crystals,
      worldMats,
      totalDeficit,
      totalEnergy,
      totalConsumed,
      days: Math.ceil(totalEnergy / 320),
    };
  }, [craftingCatalog, payload?.snapshot, materials.wardrobe_baseline_key, materials.crafted_consumed, scope, ownedIds, inventory]);

  if (loading) return <div className="flex items-center justify-center gap-2 py-16 text-sm text-text-secondary"><Loader2 className="h-4 w-4 animate-spin" />{t('wardrobe.craft.loading')}</div>;
  if (!payload || !craftingCatalog || !summary) return <p className={clsx(card, 'text-sm text-text-secondary')}>{t('wardrobe.readFirst')}</p>;

  const glowMats = Object.values(craftingCatalog.materials).filter((m) => m.kind === 'monster_glow' || m.kind === 'jihua');

  return <div className="space-y-4">
    <div className="grid grid-cols-3 gap-3">
      <Stat label={t('wardrobe.craft.madeDesigns')} value={<>{summary.craftedCount}<span className="ml-1 text-sm font-normal text-text-muted">/ {summary.totalSketches}</span></>} />
      <Stat label={t('wardrobe.craft.crystalGap')} value={<>{num(summary.totalDeficit)}<span className="ml-1 text-xs font-normal text-text-muted">{t('wardrobe.craft.unit')}</span></>} />
      <Stat label={t('wardrobe.craft.farmTime')} value={summary.totalEnergy ? <>{summary.days}<span className="ml-1 text-xs font-normal text-text-muted">{t('wardrobe.craft.daysEnergy', { energy: num(summary.totalEnergy) })}</span></> : t('wardrobe.complete')} />
    </div>

    <GlowPrepConfigPanel
      externalMaterials={materials}
      accountKey={payload.account_key}
      onChanged={setMaterials}
    />

    <section className={clsx(card, 'space-y-3')}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Hammer className="h-4 w-4 text-accent" />
          <h3 className="text-sm font-semibold">{t('wardrobe.craft.tracker')}</h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Segmented label={t('wardrobe.craft.scope')} value={scope} options={[['all', t('wardrobe.craft.allDesigns')], ['suits', t('wardrobe.craft.suitDesigns')]] as const}
            onChange={(next) => persist({ ...materials, crafting_scope: next })} />
          {summary.totalConsumed > 0 && (
            <button type="button" onClick={() => persist({ ...materials, crafted_consumed: {} })}
              className="rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover"
              title={t('wardrobe.craft.resetTitle')}>
              {t('wardrobe.craft.reset', { amount: num(summary.totalConsumed) })}
            </button>
          )}
          <button type="button" onClick={() => setShowGlowStock((v) => !v)}
            className="rounded-lg border border-border bg-bg-primary px-2.5 py-1.5 text-xs text-text-secondary hover:bg-bg-hover">
            {showGlowStock ? t('wardrobe.craft.hideStock') : t('wardrobe.craft.manageStock')}
          </button>
        </div>
      </div>
      <p className="text-xs text-text-secondary">
        {t('wardrobe.craft.note')}
      </p>

      <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
        {summary.crystals.map(({ meta, consumed, req, cur, deficit, runs }) => {
          const pct = req > 0 ? Math.min(100, Math.round(cur / req * 100)) : 100;
          return (
            <div key={meta.id} className="rounded-xl border border-border bg-bg-primary p-3 text-xs">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <strong className="text-sm text-text-primary">{meta.name}</strong>
                  <span className="ml-2 text-text-muted">{t('wardrobe.craft.trialLevel', { level: meta.level })}</span>
                </div>
                <label className="flex items-center gap-1.5 text-text-secondary">
                  <span>{t('wardrobe.craft.stock')}</span>
                  <input type="number" min="0" value={cur} onChange={(e) => setStock(meta.id, Number(e.target.value))}
                    className={clsx(field, '!w-20 text-center tabular-nums')} />
                </label>
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-border">
                <div className={clsx('h-full rounded-full', deficit === 0 ? 'bg-success' : 'bg-accent')} style={{ width: `${pct}%` }} />
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px] text-text-muted">
                <span>
                  {t('wardrobe.craft.netNeed', { amount: num(req) })}
                  {consumed > 0 && <span className="ml-1 text-text-secondary">{t('wardrobe.craft.writtenOff', { amount: num(consumed) })}</span>}
                </span>
                {deficit > 0 ? (
                  <span className="font-medium text-accent">{t('wardrobe.craft.short', { deficit: num(deficit), runs, energy: runs * 40 })}</span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-success"><Check className="h-3 w-3" />{t('wardrobe.complete')}</span>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {showGlowStock && (
        <div className="border-t border-border pt-3">
          <p className="mb-2 text-xs font-medium text-text-secondary">{t('wardrobe.craft.glowStock')}</p>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {glowMats.map((m) => (
              <label key={m.id} className="space-y-1 rounded-lg border border-border bg-bg-primary p-2 text-xs">
                <span className="block truncate text-text-secondary">{m.name}</span>
                <input type="number" min="0" value={Number(inventory[m.id] ?? 0)}
                  onChange={(e) => setStock(m.id, Number(e.target.value))}
                  className={clsx(field, 'w-full tabular-nums')} />
              </label>
            ))}
          </div>
        </div>
      )}
    </section>

    <details className={card}>
      <summary className="cursor-pointer text-sm font-medium">
        {t('wardrobe.craft.worldTitle')} <span className="ml-1 text-xs font-normal text-text-muted">{t('wardrobe.craft.materialKinds', { count: summary.worldMats.length })}</span>
      </summary>
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4 text-xs">
        {summary.worldMats.slice(0, 60).map((m) => (
          <div key={m.id} className="flex items-center justify-between rounded-lg bg-bg-primary px-3 py-2">
            <span className="truncate text-text-secondary">{m.name}</span>
            <strong className="ml-2 tabular-nums text-text-primary">{num(m.req)}</strong>
          </div>
        ))}
      </div>
    </details>
  </div>;
}
