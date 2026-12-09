import { useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Check, Loader2, Search } from 'lucide-react';
import clsx from 'clsx';
import { useAccountStateStore } from '@/stores/accountStateStore';
import i18n from '@/i18n';
import { loadScoring, saveScoring } from '@/services/scoring/api';
import { tagLabel } from '@/services/scoring/diagnostics';
import { buildOwnedProfile } from '@/services/scoring/profile';
import { ATTRIBUTES, emptySettings, type Match, type OutfitResult, type ScoringPayload, type ScoringSettings } from '@/services/scoring/types';
import { buildPieceEntries, buildSuitEntries, type SuitBrowserEntry } from '@/services/scoring/wardrobeBrowserData';
import { Segmented, Stat } from './ui/FeaturePage';
import { ImageIcon, WardrobePhotoCardModal } from './WardrobePhotoCardModal';

const field = 'rounded-lg border border-border bg-bg-primary px-3 py-1.5 text-xs outline-none focus:border-accent';
const card = 'rounded-xl border border-border bg-bg-secondary p-4';
const PAGE_SIZE = 36;

function LevelBadgeInput({ value, inferred, onChange }: { value: number | null; inferred?: string | null; onChange: (level: number | null) => void }) {
  const { t } = useTranslation();
  if (inferred) return <span className="shrink-0 rounded-lg bg-accent/10 px-2 py-0.5 text-[11px] text-accent">{t('wardrobe.radiant')}</span>;
  return <input aria-label={t('wardrobe.browser.levelAria')} type="number" min="0" max="11" placeholder={t('wardrobe.browser.levelPlaceholder')} value={value ?? ''}
    className={clsx(field, '!w-14 shrink-0 !px-1.5 !py-0.5 text-center tabular-nums')}
    onChange={(e) => {
      const raw = e.target.value;
      const lv = Number(raw);
      if (raw === '') onChange(null);
      else if (Number.isInteger(lv) && lv >= 0 && lv <= 11) onChange(lv);
    }} />;
}

export function WardrobeBrowser({ refreshToken }: { refreshToken: number }) {
  const { t } = useTranslation();
  const activeUid = useAccountStateStore((state) => state.data?.uid);
  const [payload, setPayload] = useState<ScoringPayload | null>(null);
  const [settings, setSettings] = useState<ScoringSettings>(emptySettings);
  const [loading, setLoading] = useState(true);
  const [view, setView] = useState<'suits' | 'pieces'>('suits');
  const [statusFilter, setStatusFilter] = useState('all');
  const [qualityFilter, setQualityFilter] = useState('all');
  const [majorFilter, setMajorFilter] = useState('all');
  const [tagFilter, setTagFilter] = useState('all');
  const [partFilter, setPartFilter] = useState('all');
  const [search, setSearch] = useState('');
  const [limit, setLimit] = useState(PAGE_SIZE);
  const [sharingSuit, setSharingSuit] = useState<SuitBrowserEntry | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void loadScoring().then((next) => {
      if (cancelled) return;
      setPayload(next);
      setSettings(next.settings ?? emptySettings());
    }).catch(() => {}).finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [activeUid, refreshToken]);

  useEffect(() => { setLimit(PAGE_SIZE); }, [view, statusFilter, qualityFilter, majorFilter, tagFilter, partFilter, search]);

  const profile = useMemo(() => payload ? buildOwnedProfile(payload, settings) : null, [payload, settings]);
  const suits = useMemo(() => payload && profile ? buildSuitEntries(payload, profile) : [], [payload, profile]);
  const pieces = useMemo(() => payload && profile ? buildPieceEntries(payload, profile) : [], [payload, profile]);

  function updateLevel(groupId: string, level: number | null) {
    if (!payload) return;
    const levels = { ...settings.levels };
    if (level === null) delete levels[groupId]; else levels[groupId] = level;
    const next = { ...settings, levels };
    setSettings(next);
    void saveScoring(payload.account_key, next).catch(() => {});
  }

  if (loading) return <div className="flex items-center justify-center gap-2 py-16 text-sm text-text-secondary"><Loader2 className="h-4 w-4 animate-spin" />{t('wardrobe.browser.loading')}</div>;
  if (!payload || !profile) return <p className={clsx(card, 'text-sm text-text-secondary')}>{t('wardrobe.readFirst')}</p>;

  const q = search.trim();
  const tagEntries = Object.entries(payload.catalog.tag_names ?? {}).sort((a, b) => Number(a[0]) - Number(b[0]));
  const filteredSuits = suits.filter((s) =>
    (qualityFilter === 'all' || String(s.quality) === qualityFilter)
    && (majorFilter === 'all' || String(s.major) === majorFilter)
    && (tagFilter === 'all' || s.tags.includes(Number(tagFilter)))
    && (statusFilter === 'all'
      || statusFilter === 'complete' && s.complete
      || statusFilter === 'incomplete' && !s.complete && s.obtainedCount > 0
      || statusFilter === 'near' && (s.missingCount === 1 || s.missingCount === 2)
      || statusFilter === 'unowned' && s.obtainedCount === 0)
    && (!q || s.name.includes(q) || s.parts.some((p) => p.name.includes(q))));

  const filteredPieces = pieces.filter((p) => {
    const lv = p.inferred ? 11 : p.groupId ? (settings.levels[p.groupId] ?? null) : null;
    return (qualityFilter === 'all' || String(p.quality) === qualityFilter)
      && (majorFilter === 'all' || String(p.major) === majorFilter)
      && (tagFilter === 'all' || p.tags.includes(Number(tagFilter)))
      && (partFilter === 'all' || String(p.partCode) === partFilter)
      && (statusFilter === 'all'
        || statusFilter === 'owned' && p.owned
        || statusFilter === 'unowned' && !p.owned
        || statusFilter === 'refreshed' && p.owned && lv === 11
        || statusFilter === 'unknown_lv' && p.owned && lv === null
        || statusFilter === 'chest_missing' && !p.owned && (p.source ?? '').includes(i18n.t('wardrobe.data.chest', { lng: 'zh-CN' })))
      && (!q || p.name.includes(q) || (p.suitName ?? '').includes(q) || (p.source ?? '').includes(q));
  });

  const completeSuitsCount = suits.filter((s) => s.complete).length;
  const ownedPiecesCount = pieces.filter((p) => p.owned).length;
  const refreshedGroupsCount = profile.groups.filter((g) => g.level === 11).length;

  return <div className="space-y-4">
    <div className="grid grid-cols-3 gap-3">
      <Stat label={t('wardrobe.browser.completeSuits')} value={<>{completeSuitsCount}<span className="ml-1 text-sm font-normal text-text-muted">/ {suits.length}</span></>} />
      <Stat label={t('wardrobe.browser.ownedPieces')} value={<>{ownedPiecesCount}<span className="ml-1 text-sm font-normal text-text-muted">/ {pieces.length}</span></>} />
      <Stat label={t('wardrobe.browser.radiantGroups')} value={<>{refreshedGroupsCount}<span className="ml-1 text-sm font-normal text-text-muted">/ {profile.groups.length}</span></>} />
    </div>

    <section className={clsx(card, 'space-y-3')}>
      <div className="flex flex-wrap items-center gap-2">
        <Segmented label={t('wardrobe.browser.view')} value={view} options={[['suits', t('wardrobe.browser.bySuit')], ['pieces', t('wardrobe.browser.byPiece')]] as const} onChange={(v) => { setView(v); setStatusFilter('all'); }} />
        <select aria-label={t('wardrobe.browser.status')} className={field} value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
          {view === 'suits' ? <>
            <option value="all">{t('wardrobe.browser.allStatus')}</option><option value="complete">{t('wardrobe.complete')}</option><option value="near">{t('wardrobe.browser.near')}</option><option value="incomplete">{t('wardrobe.browser.inProgress')}</option><option value="unowned">{t('wardrobe.browser.notYet')}</option>
          </> : <>
            <option value="all">{t('wardrobe.browser.allOwned')}</option><option value="owned">{t('wardrobe.owned')}</option><option value="unowned">{t('wardrobe.notOwned')}</option><option value="chest_missing">{t('wardrobe.browser.chestMissing')}</option><option value="refreshed">{t('wardrobe.radiantLv11')}</option><option value="unknown_lv">{t('wardrobe.browser.ownedUnknown')}</option>
          </>}
        </select>
        <select aria-label={t('wardrobe.browser.starFilter')} className={field} value={qualityFilter} onChange={(e) => setQualityFilter(e.target.value)}>
          <option value="all">{t('wardrobe.browser.allStars')}</option><option value="5">{t('wardrobe.starN', { n: 5 })}</option><option value="4">{t('wardrobe.starN', { n: 4 })}</option><option value="3">{t('wardrobe.starN', { n: 3 })}</option>
        </select>
        <select aria-label={t('wardrobe.browser.majorFilter')} className={field} value={majorFilter} onChange={(e) => setMajorFilter(e.target.value)}>
          <option value="all">{t('wardrobe.browser.allMajors')}</option>{ATTRIBUTES.map((name, idx) => <option key={name} value={idx}>{name}</option>)}
        </select>
        {!!tagEntries.length && (
          <select aria-label={t('wardrobe.browser.tagFilter')} className={field} value={tagFilter} onChange={(e) => setTagFilter(e.target.value)}>
            <option value="all">{t('wardrobe.browser.allTags')}</option>
            {tagEntries.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
          </select>
        )}
        {view === 'pieces' && (
          <select aria-label={t('wardrobe.browser.partFilter')} className={field} value={partFilter} onChange={(e) => setPartFilter(e.target.value)}>
            <option value="all">{t('wardrobe.browser.allParts')}</option>
            {Object.entries(payload.catalog.part_names).filter(([k]) => Number(k) < 200).map(([k, name]) => <option key={k} value={k}>{name}</option>)}
          </select>
        )}
        <label className="flex min-w-44 flex-1 items-center gap-1.5"><Search className="h-3.5 w-3.5 text-text-muted" />
          <input className={clsx(field, 'w-full')} placeholder={t('wardrobe.browser.search')} value={search} onChange={(e) => setSearch(e.target.value)} />
        </label>
      </div>
    </section>

    {view === 'suits' ? (
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {filteredSuits.slice(0, limit).map((suit) => (
          <details key={suit.id} className={clsx(card, 'group !p-3.5')}>
            <summary className="flex cursor-pointer list-none items-center justify-between gap-2">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[11px] font-medium text-accent">{suit.quality}★ · {ATTRIBUTES[suit.major] ?? t('wardrobe.overall')}</span>
                  <strong className="truncate text-sm">{suit.name}</strong>
                  {suit.tags.map((t) => (
                    <span key={t} className="rounded bg-bg-primary px-1.5 py-0.2 text-[10px] text-text-muted">
                      {tagLabel(payload.catalog, t)}
                    </span>
                  ))}
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-border">
                  <div className={clsx('h-full rounded-full', suit.complete ? 'bg-success' : 'bg-accent')} style={{ width: `${suit.obtainedCount / suit.totalCount * 100}%` }} />
                </div>
              </div>
              <span className={clsx('shrink-0 text-xs font-semibold tabular-nums', suit.complete ? 'text-success' : 'text-text-secondary')}>
                {suit.obtainedCount} / {suit.totalCount}
              </span>
            </summary>
            <div className="mt-3 divide-y divide-border border-t border-border pt-2 text-xs">
              {suit.parts.map((part) => (
                <div key={part.id} className="flex items-center justify-between gap-2 py-1.5">
                  <span className="w-14 shrink-0 truncate text-text-muted">{part.partName}</span>
                  <span className={clsx('min-w-0 flex-1 truncate', part.owned ? 'text-text-primary' : 'text-text-muted')}>
                    {part.name}
                    {part.source && <span className="ml-1.5 text-[11px] text-text-muted">· {part.source}</span>}
                  </span>
                  {part.owned && part.groupId && (
                    <LevelBadgeInput value={settings.levels[part.groupId] ?? null} inferred={part.inferred} onChange={(lv) => updateLevel(part.groupId!, lv)} />
                  )}
                  <span className={clsx('w-12 shrink-0 text-right text-[11px]', part.owned ? 'text-success' : 'text-text-muted')}>
                    {part.owned ? t('wardrobe.owned') : t('wardrobe.notObtained')}
                  </span>
                </div>
              ))}
              <div className="flex justify-end pt-2">
                <button type="button" onClick={() => setSharingSuit(suit)}
                  className="inline-flex items-center gap-1 text-xs text-text-secondary hover:text-accent">
                  <ImageIcon className="h-3.5 w-3.5" />{t('wardrobe.browser.shareSuit')}
                </button>
              </div>
            </div>
          </details>
        ))}
      </div>
    ) : (
      <div className="overflow-hidden rounded-xl border border-border bg-bg-secondary divide-y divide-border">
        {filteredPieces.slice(0, limit).map((piece) => (
          <div key={piece.id} className="flex flex-wrap items-center gap-3 px-4 py-2.5 text-xs">
            <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[11px] font-medium text-accent">{piece.quality}★ {ATTRIBUTES[piece.major] ?? ''}</span>
            <span className="w-24 shrink-0 truncate text-text-muted">{piece.partName}</span>
            <div className="min-w-0 flex-1">
              <span className={clsx('font-medium', piece.owned ? 'text-text-primary' : 'text-text-muted')}>{piece.name}</span>
              {piece.tags.map((t) => (
                <span key={t} className="ml-1.5 rounded bg-bg-primary px-1.5 py-0.2 text-[10px] text-text-muted">
                  {tagLabel(payload.catalog, t)}
                </span>
              ))}
              {piece.suitName && <span className="ml-2 text-text-muted">[{piece.suitName}]</span>}
              {piece.source && <span className="ml-2 text-text-muted">· {piece.source}</span>}
              {piece.colorCount > 1 && <span className="ml-2 text-text-muted">{t('wardrobe.browser.colors', { count: piece.colorCount })}</span>}
            </div>
            {piece.owned && piece.groupId && (
              <LevelBadgeInput value={settings.levels[piece.groupId] ?? null} inferred={piece.inferred} onChange={(lv) => updateLevel(piece.groupId!, lv)} />
            )}
            <span className={clsx('inline-flex w-14 shrink-0 items-center justify-end gap-1', piece.owned ? 'text-success' : 'text-text-muted')}>
              {piece.owned && <Check className="h-3.5 w-3.5" />}{piece.owned ? t('wardrobe.owned') : t('wardrobe.notObtained')}
            </span>
          </div>
        ))}
      </div>
    )}

    {(view === 'suits' ? filteredSuits.length : filteredPieces.length) > limit && (
      <button type="button" onClick={() => setLimit((prev) => prev + PAGE_SIZE)}
        className="w-full rounded-xl border border-border bg-bg-secondary py-2 text-xs text-text-secondary hover:bg-bg-hover">
        {t('wardrobe.browser.loadMore', { shown: limit, total: view === 'suits' ? filteredSuits.length : filteredPieces.length })}
      </button>
    )}
    {sharingSuit && (
      <WardrobePhotoCardModal
        open={true}
        onClose={() => setSharingSuit(null)}
        outfit={{
          score: sharingSuit.obtainedCount,
          globalScore: 0,
          stars: [],
          cost: {},
          unknownCostGroups: [],
          choice: null,
          exact: true,
          targetMet: sharingSuit.complete,
          pieces: sharingSuit.parts.map((p) => ({
            item: { id: p.id, name: p.name, group: p.groupId, level: p.inferred ? 11 : p.groupId ? (settings.levels[p.groupId] ?? null) : null },
            type: payload.catalog.items[p.id]?.type ?? 1,
            from: null,
            level: p.inferred ? 11 : p.groupId ? (settings.levels[p.groupId] ?? 0) : 0,
            score: p.owned ? 1 : 0,
            attributeScores: [0, 0, 0, 0, 0],
            grownAttributes: [0, 0, 0, 0, 0],
            tagScore: 0,
            multiplier: 1,
            cost: {},
          })),
        } satisfies OutfitResult}
        match={{
          name: sharingSuit.name,
          group: t('wardrobe.browser.suitCollection', { quality: sharingSuit.quality }),
          area: 1,
          weights: [0, 0, 0, 0, 0],
          tags: {},
          eurekaTags: {},
          tagBase: 0,
          dressMultiplier: 1,
          bonuses: [],
          choices: [],
          stars: [],
        } satisfies Match}
        catalog={payload.catalog}
        modeLabel={ATTRIBUTES[sharingSuit.major] ?? t('wardrobe.overall')}
        customHeadline={t('wardrobe.browser.collected', { owned: sharingSuit.obtainedCount, total: sharingSuit.totalCount })}
      />
    )}
  </div>;
}
