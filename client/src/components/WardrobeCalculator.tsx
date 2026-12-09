import { useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, ArrowUpRight, Ban, Calculator, Check, ClipboardCopy, Loader2, RefreshCw, RotateCcw, Search, Sparkles, Square, Star, X } from 'lucide-react';
import clsx from 'clsx';
import { openUrl } from '@tauri-apps/plugin-opener';
import i18n from '@/i18n';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { isTauri } from '@/utils/paths';
import { loadScoring, saveScoring } from '@/services/scoring/api';
import { scorePiece } from '@/services/scoring/math';
import { analyzeUnmetStars, buildMinimumStarUpgradePlan, starRequiredGroupBadges, tagLabel } from '@/services/scoring/diagnostics';
import { buildOwnedProfile } from '@/services/scoring/profile';
import { ATTRIBUTES, emptySettings } from '@/services/scoring/types';
import type { CalculationResult, FieldBonus, Match, OutfitResult, OwnedProfile, ScoringCatalog, ScoringPayload, ScoringSettings } from '@/services/scoring/types';
import { WardrobeHeartEditor } from './WardrobeHeartEditor';
import { WardrobeMatchPicker } from './WardrobeMatchPicker';
import { WardrobeBatchPlanView, WardrobeMaterialList } from './WardrobeMaterialActions';
import { ImageIcon, WardrobePhotoCardModal } from './WardrobePhotoCardModal';

const field = 'w-full rounded-lg border border-border bg-bg-primary px-3 py-2 text-sm outline-none focus:border-accent';
const card = 'rounded-xl border border-border bg-bg-secondary p-4';
const number = (value: number) => value.toLocaleString('zh-CN', { maximumFractionDigits: 2 });
const levelLabel = (level: number | null) => level === null ? i18n.t('wardrobe.levelUnknown') : level === 11 ? i18n.t('wardrobe.radiant') : i18n.t('wardrobe.level', { level });
const bonusLabel = (bonus: FieldBonus) => bonus.description.replaceAll('{1}', String(bonus.value ?? bonus.multiplier));
const rankName = (rank: number) => rank === 2 ? i18n.t('wardrobe.rankNormal') : rank === 4 ? i18n.t('wardrobe.rankGreat') : rank === 5 ? i18n.t('wardrobe.rankPerfect') : i18n.t('wardrobe.rankNamed', { rank });
const starLabel = (match: Match, index: number) => match.stars[index].description || match.stars[index].groups.map((group) =>
  group.map((rule) => rule.kind === 'rank' ? i18n.t('wardrobe.calc.earnRank', { rank: rankName(rule.rank) }) : rule.kind === 'suit' ? i18n.t('wardrobe.calc.meetSuit') : i18n.t('wardrobe.calc.wearPieces', { count: rule.count })).join(i18n.t('wardrobe.sepComma'))).join(i18n.t('wardrobe.sepOr'));
const ranksIn = (match: Match | undefined) => [...new Set(match?.stars.flatMap((star) =>
  star.groups.flatMap((group) => group.flatMap((rule) => rule.kind === 'rank' ? [rule.rank] : []))) ?? [])].sort((a, b) => a - b);
const LEVEL_PAGE = 60;

/** Type 0-10, or 11 for refreshed; clearing the field marks the level unknown. */
function LevelInput({ value, onChange, inferred }: { value: number | null; onChange: (level: number | null) => void; inferred?: string | null }) {
  const { t } = useTranslation();
  if (inferred) return <span className="shrink-0 rounded-lg bg-accent/10 px-2 py-1 text-xs text-accent">{t('wardrobe.radiant')}</span>;
  return <input aria-label={t('wardrobe.calc.levelAria')} type="number" min="0" max="11" placeholder={t('wardrobe.unknown')} value={value ?? ''}
    className={clsx(field, '!w-16 shrink-0 !px-2 !py-1 text-center !text-xs tabular-nums')}
    onChange={(event) => {
      const raw = event.target.value;
      const level = Number(raw);
      if (raw === '') onChange(null);
      else if (Number.isInteger(level) && level >= 0 && level <= 11) onChange(level);
    }} />;
}

function Stars({ outfit, match }: { outfit: OutfitResult; match: Match }) {
  const { t } = useTranslation();
  if (!outfit.stars.length) return null;
  return <div className="flex gap-1.5" aria-label={t('wardrobe.calc.starResults')}>{outfit.stars.map((passed, index) =>
    <span key={index} title={t('wardrobe.calc.starTitle', { label: starLabel(match, index), status: passed === null ? t('wardrobe.calc.scoreUnset') : passed ? t('wardrobe.calc.met') : t('wardrobe.calc.unmet') })}>
      <Star className={clsx('h-4 w-4', passed === true ? 'fill-accent text-accent' : passed === null ? 'text-text-muted' : 'text-text-muted/40')} />
    </span>)}</div>;
}

function MatchBrief({ match, catalog }: { match: Match; catalog: ScoringCatalog }) {
  const { t } = useTranslation();
  const strongest = Math.max(...match.weights);
  const tagEntries = Object.entries(match.tags);
  return <section className={card}>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div>
        <p className="text-xs text-text-muted">{match.group}</p>
        <h3 className="mt-1 text-base font-semibold">{match.name}</h3>
      </div>
      {match.thresholds?.['5'] && (
        <div className="text-right text-[11px] text-text-muted">
          <span className="rounded-md bg-accent/10 px-2 py-0.5 font-medium text-accent">
            {t('wardrobe.calc.perfectLine', { score: number(match.thresholds['5']) })}
          </span>
          {match.max_score && <span className="ml-1.5">{t('wardrobe.calc.fullSlots', { score: number(match.max_score) })}</span>}
        </div>
      )}
    </div>
    <div className="mt-3 grid grid-cols-5 gap-2">{ATTRIBUTES.map((name, index) => <div key={name}>
      <p className={clsx('text-xs', match.weights[index] === strongest ? 'font-semibold text-accent' : 'text-text-muted')}>{name}</p>
      <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-border"><div className={clsx('h-full rounded-full', match.weights[index] === strongest ? 'bg-accent' : 'bg-text-muted/40')}
        style={{ width: `${match.weights[index] / strongest * 100}%` }} /></div>
      <p className="mt-1 text-[11px] tabular-nums text-text-muted">×{number(match.weights[index])}</p>
    </div>)}</div>
    {(!!tagEntries.length || !!match.bonuses.length) && (
      <div className="mt-3 flex flex-wrap gap-1.5">
        {tagEntries.map(([tagId, weights]) => (
          <span key={`tag-${tagId}`} className="rounded-lg border border-accent/30 bg-accent/5 px-2 py-0.5 text-xs text-accent">
            {t('wardrobe.calc.tagLine', { name: tagLabel(catalog, tagId), weights: weights.join('/') })}
          </span>
        ))}
        {match.bonuses.map((bonus, index) => (
          <span key={index} className="rounded-lg bg-accent/10 px-2 py-0.5 text-xs text-accent">{bonusLabel(bonus)}</span>
        ))}
      </div>
    )}
    {!!match.stars.length && <ul className="mt-3 space-y-1 text-xs text-text-secondary">{match.stars.map((_, index) =>
      <li key={index} className="flex gap-1.5"><Star className="mt-0.5 h-3 w-3 shrink-0 text-text-muted" />{starLabel(match, index)}</li>)}</ul>}
  </section>;
}

function UnmetStarsPanel({
  outfit,
  potentialOutfit,
  payload,
  profile,
  settings,
  matchId,
  match,
  potential,
  setLevel,
  setLevelsBatch,
  onMaterialsChange,
}: {
  outfit: OutfitResult;
  potentialOutfit: OutfitResult | null;
  payload: ScoringPayload;
  profile: OwnedProfile;
  settings: ScoringSettings;
  matchId: string;
  match: Match;
  potential: boolean;
  setLevel: (group: string, level: number | null) => void;
  setLevelsBatch: (updates: Record<string, number | null>, autoRun?: boolean) => void;
  onMaterialsChange: (next: ScoringPayload['materials']) => void;
}) {
  const { t } = useTranslation();
  const diagnostics = useMemo(
    () => analyzeUnmetStars(payload.catalog, profile, settings, matchId, match, outfit),
    [payload.catalog, profile, settings, matchId, match, outfit],
  );
  const minPlan = useMemo(
    () =>
      !potential
        ? buildMinimumStarUpgradePlan(
            payload.catalog,
            settings,
            matchId,
            match,
            outfit,
            potentialOutfit,
          )
        : null,
    [payload.catalog, settings, matchId, match, outfit, potentialOutfit, potential],
  );
  if (!diagnostics.length) return null;

  return (
    <section className="rounded-xl border border-warning/40 bg-warning/5 p-4 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="flex items-center gap-1.5 text-sm font-semibold text-warning">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {t('wardrobe.calc.unmetTitle', { mode: potential ? t('wardrobe.afterRadiant') : t('wardrobe.knownLevels') })}
        </h3>
        <span className="text-xs text-text-muted">{t('wardrobe.calc.starsLeft', { count: diagnostics.length })}</span>
      </div>

      {minPlan && (
        <div className="rounded-xl border border-accent/40 bg-accent/5 p-3.5 space-y-3 text-xs">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1 rounded-md bg-accent px-2 py-0.5 text-xs font-semibold text-on-accent">
                  <Sparkles className="h-3 w-3" />
                  {t('wardrobe.calc.minPlan')}
                </span>
                <strong className="text-sm text-text-primary">
                  {minPlan.upgradeItems.length > 0
                    ? t('wardrobe.calc.upgradeMin', {
                        count: minPlan.upgradeItems.length,
                        suffix: minPlan.mandatorySuitName && minPlan.upgradeItems.every((i) => i.mandatorySuitRefresh)
                          ? t('wardrobe.calc.upgradeSuitSuffix', { name: minPlan.mandatorySuitName })
                          : '',
                      })
                    : t('wardrobe.calc.noUpgrade')}
                </strong>
              </div>
              <p className="leading-5 text-text-secondary">
                {minPlan.mandatorySuitName && minPlan.upgradeItems.every((i) => i.mandatorySuitRefresh)
                  ? t('wardrobe.calc.mandatorySuit', { name: minPlan.mandatorySuitName, count: minPlan.upgradeItems.length })
                  : minPlan.upgradeItems.length > 0
                    ? t('wardrobe.calc.valueUpgrade', { count: minPlan.upgradeItems.length })
                    : t('wardrobe.calc.zeroWear')}{' '}
                {t('wardrobe.calc.expectedTotal', {
                  score: number(minPlan.achievedScore),
                  perfect: minPlan.targetScore !== undefined ? t('wardrobe.calc.perfectParen', { score: number(minPlan.targetScore) }) : '',
                  stars: minPlan.targetStars,
                })}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {minPlan.upgradeItems.some((i) => i.fromLevel === null) && (
                <button
                  type="button"
                  onClick={() => {
                    const updates: Record<string, number | null> = {};
                    for (const item of minPlan.upgradeItems) {
                      if (item.fromLevel === null) updates[item.groupId] = 0;
                    }
                    for (const item of minPlan.zeroLevelWearItems) {
                      updates[item.groupId] = 0;
                    }
                    setLevelsBatch(updates, true);
                  }}
                  className="rounded-lg border border-border bg-bg-secondary px-2.5 py-1 text-xs font-medium text-text-primary hover:border-accent hover:text-accent"
                >
                  {t('wardrobe.setBlankZeroRerun')}
                </button>
              )}
              {(minPlan.upgradeItems.length > 0 || minPlan.zeroLevelWearItems.length > 0) && (
                <button
                  type="button"
                  onClick={() => {
                    const updates: Record<string, number | null> = {};
                    for (const item of minPlan.upgradeItems) {
                      updates[item.groupId] = item.toLevel;
                    }
                    for (const item of minPlan.zeroLevelWearItems) {
                      if (settings.levels[item.groupId] === undefined) updates[item.groupId] = 0;
                    }
                    setLevelsBatch(updates, true);
                  }}
                  className="rounded-lg bg-accent px-2.5 py-1 text-xs font-medium text-on-accent hover:bg-accent-hover"
                >
                  {minPlan.upgradeItems.length > 0
                    ? t('wardrobe.calc.markReached', { count: minPlan.upgradeItems.length })
                    : t('wardrobe.calc.markZero')}
                </button>
              )}
            </div>
          </div>

          {!!minPlan.upgradeItems.length && (
            <div className="rounded-lg border border-border bg-bg-secondary divide-y divide-border">
              {minPlan.upgradeItems.map((item, idx) => (
                <div key={item.groupId} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-accent/15 text-[10px] font-semibold text-accent">
                        {idx + 1}
                      </span>
                      <span className="text-text-muted">{item.partName}</span>
                      <strong className="text-text-primary">{item.name}</strong>
                      <span
                        className={clsx(
                          'rounded px-1.5 py-0.2 text-[10px] font-medium',
                          item.mandatorySuitRefresh
                            ? 'bg-warning/15 text-warning'
                            : 'bg-accent/10 text-accent',
                        )}
                      >
                        {item.reason}
                      </span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-text-muted">
                      {t('wardrobe.calc.nowLevel', { level: item.fromLevel === null ? t('wardrobe.levelAsZero') : levelLabel(item.fromLevel) })}{' '}
                      → <strong className="text-accent">{t('wardrobe.calc.needLevel', { level: levelLabel(item.toLevel) })}</strong>
                      {' · '}{t('wardrobe.calc.pieceScore', { from: number(item.scoreAtFrom), to: number(item.scoreAtTo) })}{' '}
                      <span className="font-medium text-accent">(+{number(item.gain)})</span>
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] text-text-muted">{t('wardrobe.currentLevel')}</span>
                    <LevelInput
                      value={settings.levels[item.groupId] ?? null}
                      onChange={(lvl) => setLevel(item.groupId, lvl)}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}

          {!!minPlan.zeroLevelWearItems.length && (
            <div className="rounded-lg border border-border bg-bg-secondary p-2.5 space-y-1.5">
              <p className="font-medium text-text-primary">
                {t('wardrobe.calc.zeroWearMore', { count: minPlan.zeroLevelWearItems.length })}
              </p>
              <div className="divide-y divide-border/60">
                {minPlan.zeroLevelWearItems.map((item) => (
                  <div key={item.groupId} className="flex items-center justify-between gap-2 py-1.5">
                    <div>
                      <span className="text-text-muted">{item.partName} · </span>
                      <strong className="text-text-primary">{item.name}</strong>
                      <span className="ml-2 text-[11px] text-accent">{item.reason}</span>
                    </div>
                    <LevelInput
                      value={settings.levels[item.groupId] ?? null}
                      onChange={(lvl) => setLevel(item.groupId, lvl)}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {Object.keys(minPlan.totalCost).length > 0 && (
            <div className="rounded-lg border border-border bg-bg-secondary p-3 space-y-2">
              <p className="font-medium text-text-primary">
                {t('wardrobe.calc.materialEstimate', { count: minPlan.upgradeItems.length })}
              </p>
              <WardrobeMaterialList
                cost={minPlan.totalCost}
                catalog={payload.catalog}
                accountKey={payload.account_key}
                materials={payload.materials}
                sourceLabel={t('wardrobe.calc.sourceMin', { group: match.group, name: match.name })}
                onMaterialsChange={onMaterialsChange}
              />
            </div>
          )}
        </div>
      )}

      <div className="space-y-3">
        {diagnostics.map((star) => (
          <div key={star.starIndex} className="rounded-lg border border-border bg-bg-secondary p-3 space-y-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="font-medium text-text-primary">
                {t('wardrobe.calc.starN', { n: star.starIndex, desc: star.description })}
              </span>
              <span className="shrink-0 rounded bg-warning/15 px-1.5 py-0.5 text-[11px] text-warning">
                {star.status === null ? t('wardrobe.calc.pendingLine') : t('wardrobe.calc.notReached')}
              </span>
            </div>

            {star.rules.map((rule, rIdx) => {
              if (rule.kind === 'rank') {
                if (rule.satisfied === true) {
                  return (
                    <p key={rIdx} className="flex items-center gap-1.5 text-success">
                      <Check className="h-3.5 w-3.5 shrink-0" />
                      {t('wardrobe.calc.rankMet', { rank: rule.rankLabel, current: number(rule.currentScore), target: number(rule.targetScore ?? 0) })}
                    </p>
                  );
                }
                const potentialBeats =
                  !potential &&
                  potentialOutfit &&
                  rule.targetScore !== undefined &&
                  potentialOutfit.score >= rule.targetScore;
                return (
                  <div key={rIdx} className="space-y-1.5 text-text-secondary">
                    <p>
                      <span className="font-medium text-text-primary">{t('wardrobe.calc.scoreGapLabel')}</span>
                      {rule.targetScore !== undefined ? (
                        t('wardrobe.calc.scoreGap', {
                          current: number(rule.currentScore),
                          kind: rule.isCustom ? t('wardrobe.calc.kindCustom') : t('wardrobe.calc.kindRef'),
                          rank: rule.rankLabel,
                          target: number(rule.targetScore),
                          deficit: number(rule.deficit ?? 0),
                          max: rule.maxScore ? t('wardrobe.calc.maxSlot', { score: number(rule.maxScore) }) : '',
                        })
                      ) : (
                        t('wardrobe.calc.noThreshold')
                      )}
                    </p>
                    {potentialBeats && (
                      <p className="text-accent">
                        {t('wardrobe.calc.afterRadiantReach', { score: number(potentialOutfit!.score), rank: rule.rankLabel })}
                      </p>
                    )}
                  </div>
                );
              }

              if (rule.kind === 'pieces') {
                return (
                  <div key={rIdx} className="space-y-2 border-t border-border/60 pt-2 first:border-0 first:pt-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-text-secondary">
                        {t('wardrobe.calc.pieceRule', { count: rule.requiredCount, filter: rule.filterLabel })}
                      </span>
                      <span className={clsx('font-medium', rule.satisfied ? 'text-success' : 'text-warning')}>
                        {t('wardrobe.calc.worn', {
                          have: rule.equippedCount,
                          need: rule.requiredCount,
                          met: rule.satisfied ? t('wardrobe.calc.countMet') : '',
                        })}
                      </span>
                    </div>

                    {!!rule.unknownGroups.length && (
                      <div className="rounded-lg border border-accent/30 bg-accent/5 p-2.5 space-y-2">
                        <p className="text-text-secondary">
                          {t('wardrobe.calc.unknownOwned', { count: rule.unknownGroups.length, filter: rule.filterLabel })}
                        </p>
                        <div className="divide-y divide-border/60">
                          {rule.unknownGroups.slice(0, 8).map((group) => (
                            <div key={group.id} className="flex items-center justify-between gap-2 py-1.5">
                              <div className="min-w-0 flex-1">
                                <span className="font-medium text-text-primary">{group.name}</span>
                                <span className="ml-2 text-text-muted">{group.part}</span>
                              </div>
                              <LevelInput
                                value={settings.levels[group.id] ?? null}
                                inferred={group.inferred}
                                onChange={(lvl) => setLevel(group.id, lvl)}
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {rule.maxEquipableOwnedCount < rule.requiredCount && (
                      <div className="rounded-lg border border-warning/30 bg-bg-primary/60 p-2.5 space-y-1.5">
                        <p className="text-warning">
                          {t('wardrobe.calc.stockShort', { filter: rule.filterLabel, have: rule.maxEquipableOwnedCount, need: rule.requiredCount })}
                        </p>
                        {!!rule.recommendedUnowned.length && (
                          <>
                            <p className="text-text-secondary">{t('wardrobe.calc.suggestGet')}</p>
                            <ul className="space-y-1 text-text-secondary">
                              {rule.recommendedUnowned.map((rec) => (
                                <li key={rec.id} className="flex flex-wrap items-center justify-between gap-2 rounded bg-bg-secondary px-2 py-1">
                                  <span>
                                    <strong className="text-text-primary">{rec.name}</strong>
                                    <span className="ml-1.5 text-text-muted">{rec.partName} · {rec.quality}★</span>
                                    {rec.slotNeeded && (
                                      <span className="ml-1.5 rounded bg-accent/10 px-1.5 py-0.2 text-[10px] text-accent">{t('wardrobe.calc.emptySlot')}</span>
                                    )}
                                  </span>
                                  <span className="text-[11px] text-text-muted">{rec.source ?? t('wardrobe.calc.defaultSource')}</span>
                                </li>
                              ))}
                            </ul>
                          </>
                        )}
                      </div>
                    )}

                    {rule.satisfied && !!rule.upgradeableEquipped.length && (
                      <p className="text-text-secondary">
                        {t('wardrobe.calc.upgradeHint', {
                          filter: rule.filterLabel,
                          names: rule.upgradeableEquipped.map((p) => t('wardrobe.calc.pieceLevelName', { name: p.item.name, level: levelLabel(p.level) })).join(t('wardrobe.sep')),
                        })}
                      </p>
                    )}
                  </div>
                );
              }

              // rule.kind === 'suit'
              return (
                <div key={rIdx} className="space-y-2 border-t border-border/60 pt-2 first:border-0 first:pt-0">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-text-secondary">
                      {t('wardrobe.calc.suitRule', { filter: rule.filterLabel })}
                    </span>
                    <span className={clsx('font-medium', rule.satisfied ? 'text-success' : 'text-warning')}>
                      {rule.satisfied ? t('wardrobe.calc.suitMet') : t('wardrobe.calc.suitUnmet')}
                    </span>
                  </div>

                  {rule.candidates.length ? (
                    <div className="space-y-2">
                      {rule.candidates.map((cand) => {
                        const pendingGroups = [...cand.unrefreshedGroups, ...cand.unknownGroups];
                        return (
                          <div key={cand.suitId} className="rounded-lg border border-border bg-bg-primary/60 p-2.5 space-y-2">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-medium text-text-primary">
                                {cand.suitName} <span className="text-text-muted">({cand.quality}★)</span>
                              </span>
                              <div className="flex flex-wrap items-center gap-2">
                                {cand.complete && (
                                  <span className="text-[11px] text-text-secondary">
                                    {t('wardrobe.calc.readyCount', { ready: cand.readyCount, need: cand.requiredCount })}
                                    {pendingGroups.length > 0 && (
                                      <span className="ml-1 text-warning">{t('wardrobe.calc.pendingMore', { count: pendingGroups.length })}</span>
                                    )}
                                  </span>
                                )}
                                <span className={clsx('text-[11px] font-medium', cand.complete ? 'text-success' : 'text-warning')}>
                                  {t('wardrobe.calc.collectedCount', { owned: cand.ownedCount, total: cand.totalCount })}
                                </span>
                              </div>
                            </div>

                            {cand.complete && !!pendingGroups.length && (
                              <div className="space-y-1.5">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <p className="text-text-secondary">
                                    {rule.refreshed
                                      ? t('wardrobe.calc.suitNeedRadiant', { count: cand.requiredCount, pending: pendingGroups.length })
                                      : t('wardrobe.calc.suitNeedLevel', { pending: pendingGroups.length })}
                                  </p>
                                  <div className="flex items-center gap-1.5">
                                    {!!cand.unknownGroups.length && (
                                      <button
                                        type="button"
                                        onClick={() => {
                                          const updates: Record<string, number | null> = {};
                                          for (const g of cand.unknownGroups) updates[g.id] = 0;
                                          setLevelsBatch(updates, true);
                                        }}
                                        className="rounded border border-border bg-bg-secondary px-2 py-0.5 text-[11px] text-text-secondary hover:border-accent hover:text-accent"
                                      >
                                        {t('wardrobe.setBlankZero')}
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      onClick={() => {
                                        const updates: Record<string, number | null> = {};
                                        for (const g of pendingGroups) updates[g.id] = rule.refreshed ? 11 : 0;
                                        setLevelsBatch(updates, true);
                                      }}
                                      className="rounded bg-accent/15 px-2 py-0.5 text-[11px] font-medium text-accent hover:bg-accent/25"
                                    >
                                      {rule.refreshed ? t('wardrobe.calc.markRadiant') : t('wardrobe.calc.markSuitZero')}
                                    </button>
                                  </div>
                                </div>
                                <div className="divide-y divide-border/60">
                                  {pendingGroups.map((g) => (
                                    <div key={g.id} className="flex items-center justify-between gap-2 py-1">
                                      <span>
                                        <strong className="text-text-primary">{g.name}</strong>{' '}
                                        <span className="text-text-muted">
                                          {t('wardrobe.calc.levelNow', {
                                            part: g.part,
                                            level: levelLabel(g.level),
                                            need: rule.refreshed ? t('wardrobe.calc.needRadiant') : '',
                                          })}
                                        </span>
                                      </span>
                                      <LevelInput
                                        value={settings.levels[g.id] ?? null}
                                        inferred={g.inferred}
                                        onChange={(lvl) => setLevel(g.id, lvl)}
                                      />
                                    </div>
                                  ))}
                                </div>
                              </div>
                            )}

                            {!cand.complete && !!cand.missingParts.length && (
                              <div className="space-y-1">
                                <p className="text-text-secondary">{t('wardrobe.calc.missingParts', { count: cand.missingParts.length })}</p>
                                <ul className="space-y-1">
                                  {cand.missingParts.slice(0, 5).map((mp) => (
                                    <li key={mp.id} className="flex flex-wrap items-center justify-between gap-2 text-text-secondary">
                                      <span><strong className="text-text-primary">{mp.name}</strong> · {mp.partName}</span>
                                      <span className="text-[11px] text-text-muted">{mp.source ?? t('wardrobe.calc.suitSource')}</span>
                                    </li>
                                  ))}
                                </ul>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <p className="text-text-muted">{t('wardrobe.calc.noSuitRecord')}</p>
                  )}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </section>
  );
}

function OutfitView({ outfit, potentialOutfit, payload, profile, settings, matchId, match, potential, setLevel, setLevelsBatch, excludedIds, onToggleExclude, onMaterialsChange }: {
  outfit: OutfitResult | null; potentialOutfit: OutfitResult | null; payload: ScoringPayload; profile: OwnedProfile; settings: ScoringSettings; matchId: string; match: Match; potential: boolean;
  setLevel: (group: string, level: number | null) => void;
  setLevelsBatch: (updates: Record<string, number | null>, autoRun?: boolean) => void;
  excludedIds: string[];
  onToggleExclude: (id: string) => void;
  onMaterialsChange: (next: ScoringPayload['materials']) => void;
}) {
  const { t } = useTranslation();
  if (!outfit) return <div className={clsx(card, 'py-9 text-center text-sm text-text-secondary')}>
    {potential ? t('wardrobe.calc.noOutfitPotential') : t('wardrobe.calc.noOutfitCurrent')}
  </div>;
  const { catalog } = payload;
  const top = Math.max(...outfit.pieces.map((piece) => piece.score), 1);
  const upgrades = potential ? outfit.pieces.filter((piece) => piece.gain).sort((a, b) => (b.gain ?? 0) - (a.gain ?? 0)) : [];
  return <div className="space-y-3">
    <UnmetStarsPanel
      outfit={outfit}
      potentialOutfit={potentialOutfit}
      payload={payload}
      profile={profile}
      settings={settings}
      matchId={matchId}
      match={match}
      potential={potential}
      setLevel={setLevel}
      setLevelsBatch={setLevelsBatch}
      onMaterialsChange={onMaterialsChange}
    />
    <section className="overflow-hidden rounded-xl border border-border bg-bg-secondary">
      {!outfit.exact && <p className="border-b border-border px-4 py-2 text-xs text-text-secondary">{t('wardrobe.calc.searchTimeout')}</p>}
      {outfit.choice !== null && <p className="border-b border-border px-4 py-2 text-xs text-text-secondary">{t('wardrobe.calc.fieldBonusValue', { bonus: bonusLabel(match.choices[outfit.choice]) })}</p>}
      {outfit.pieces.map((piece) => {
        const isExcluded = excludedIds.includes(piece.item.id);
        const itemTags = catalog.items[piece.item.id]?.visibleTags ?? [];
        return <details key={`${piece.item.id}:${piece.item.group ?? ''}`} className="group border-b border-border last:border-0">
          <summary className="flex cursor-pointer list-none items-center gap-3 px-4 py-2.5 hover:bg-bg-hover">
            <span className="w-16 shrink-0 truncate text-xs text-text-muted">{(catalog.part_names[piece.type] ?? String(piece.type)).split(' / ').pop()}</span>
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <p className={clsx('truncate text-sm', isExcluded && 'line-through opacity-60')}>{piece.item.name}</p>
                {itemTags.map((t) => (
                  <span key={t} className="shrink-0 rounded bg-bg-primary px-1.5 py-0.2 text-[10px] text-text-muted">
                    {tagLabel(catalog, t)}
                  </span>
                ))}
              </div>
              <div className="mt-1 flex items-center gap-2"><div className="h-1 flex-1 overflow-hidden rounded-full bg-border"><div className="h-full rounded-full bg-accent/60" style={{ width: `${piece.score / top * 100}%` }} /></div>
                <span className="shrink-0 text-[11px] text-text-muted">{potential && piece.from !== piece.level ? `${levelLabel(piece.from)} → ${levelLabel(piece.level)}` : levelLabel(piece.level)}</span></div></div>
            <strong className="w-16 text-right text-sm font-semibold tabular-nums">{number(piece.score)}</strong>
          </summary>
          <div className="space-y-3 border-t border-border bg-bg-primary/50 px-4 py-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              {piece.item.group ? (
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-text-secondary">{t('wardrobe.calc.sharedLevel', { evidence: piece.item.evidence ? t('wardrobe.calc.evidence', { text: piece.item.evidence }) : '' })}</span>
                  <LevelInput value={settings.levels[piece.item.group] ?? null} inferred={piece.item.refreshReward}
                    onChange={(level) => setLevel(piece.item.group!, level)} />
                </div>
              ) : <span className="text-text-secondary">{piece.item.evidence || t('wardrobe.eureka')}</span>}
              <button type="button" onClick={() => onToggleExclude(piece.item.id)}
                className={clsx('inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-xs transition-colors',
                  isExcluded
                    ? 'border-accent bg-accent/10 text-accent'
                    : 'border-border bg-bg-secondary text-text-secondary hover:border-warning hover:text-warning')}>
                <Ban className="h-3 w-3" />{isExcluded ? t('wardrobe.calc.excluded') : t('wardrobe.calc.exclude')}
              </button>
            </div>
            <div className="grid grid-cols-5 gap-2">{ATTRIBUTES.map((name, index) => <div key={name}>
              <p className="text-text-muted">{name}</p><p className="mt-1 tabular-nums">{number(piece.attributeScores[index])}</p>
              <p className="mt-1 text-text-muted">{t('wardrobe.calc.attrValue', { value: number(piece.grownAttributes[index]) })}</p>
            </div>)}</div>
            <p className="leading-5 text-text-secondary">{t('wardrobe.calc.tagMath', { tag: number(piece.tagScore), mult: number(piece.multiplier) })}</p>
          </div>
        </details>;
      })}
      {outfit.globalScore !== 0 && <p className="px-4 py-3 text-xs text-text-secondary">{t('wardrobe.calc.globalScore', { score: number(outfit.globalScore) })}</p>}
    </section>
    {potential && <section className={card}><h3 className="text-sm font-medium">{t('wardrobe.calc.upgradeWhich')}</h3>
      {upgrades.length ? <ol className="mt-3 space-y-2 text-xs">{upgrades.slice(0, 8).map((piece) =>
        <li key={`${piece.item.id}:${piece.item.group ?? ''}`} className="flex items-center gap-2"><ArrowUpRight className="h-3.5 w-3.5 shrink-0 text-accent" />
          <span className="min-w-0 flex-1 truncate">{piece.item.name}<span className="ml-2 text-text-muted">{levelLabel(piece.from)} → {levelLabel(piece.level)}</span></span>
          <strong className="tabular-nums text-accent">+{number(piece.gain!)}</strong></li>)}</ol>
        : <p className="mt-2 text-xs text-text-secondary">{t('wardrobe.calc.allInPlace')}</p>}
      <h3 className="mt-4 text-sm font-medium">{t('wardrobe.calc.materialGap')}</h3>
      <WardrobeMaterialList
        cost={outfit.cost}
        catalog={catalog}
        accountKey={payload.account_key}
        materials={payload.materials}
        sourceLabel={`${match.group} · ${match.name}`}
        onMaterialsChange={onMaterialsChange}
      />
      {!!outfit.unknownCostGroups.length && <p className="mt-3 text-xs text-text-secondary">{t('wardrobe.calc.unknownCost', { count: outfit.unknownCostGroups.length })}</p>}
    </section>}
  </div>;
}

export function WardrobeCalculator({ refreshToken, onOpenRead }: { refreshToken: number; onOpenRead: () => void }) {
  const { t } = useTranslation();
  const activeUid = useAccountStateStore((state) => state.data?.uid);
  const [payload, setPayload] = useState<ScoringPayload | null>(null);
  const [settings, setSettings] = useState<ScoringSettings>(emptySettings);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [saved, setSaved] = useState('');
  const [saving, setSaving] = useState(false);
  const [matchId, setMatchId] = useState('');
  const [choice, setChoice] = useState<number | null>(null);
  const [goal, setGoal] = useState<'score' | 'stars'>('stars');
  const [planScope, setPlanScope] = useState<'single' | 'series'>('single');
  const [excludedIds, setExcludedIds] = useState<string[]>([]);
  const [query, setQuery] = useState('');
  const [levelFilter, setLevelFilter] = useState<'all' | 'unknown' | 'used'>('unknown');
  const [levelLimit, setLevelLimit] = useState(LEVEL_PAGE);
  const [completed, setCompleted] = useState<{ value: CalculationResult; key: object; matchId: string } | null>(null);
  const [mode, setMode] = useState<'current' | 'potential'>('potential');
  const [stage, setStage] = useState('');
  const [copied, setCopied] = useState(false);
  const [shareOpen, setShareOpen] = useState(false);
  const worker = useRef<Worker | null>(null);
  const draftRef = useRef({ settings, saved });
  const payloadRef = useRef(payload);
  const contextKey = useMemo(() => ({}), [payload, settings, matchId, choice, goal, planScope, excludedIds]);
  const result = completed?.value ?? null;
  const stale = !!completed && completed.key !== contextKey;
  draftRef.current = { settings, saved };
  payloadRef.current = payload;

  useEffect(() => {
    let cancelled = false;
    const previousKey = payloadRef.current?.account_key;
    const previousDraft = draftRef.current;
    setLoading(true); setPayload(null); setError(''); setSaved('');
    void loadScoring().then((next) => {
      if (cancelled) return;
      setPayload(next);
      const preserveDraft = previousKey === next.account_key && JSON.stringify(previousDraft.settings) !== previousDraft.saved;
      setSettings(preserveDraft ? previousDraft.settings : next.settings ?? emptySettings());
      setSaved(preserveDraft ? previousDraft.saved : JSON.stringify(next.settings ?? emptySettings()));
      const matches = Object.entries(next.catalog.matches);
      // Prefer the newest dated peak contest available in the bundled data.
      const latest = matches.filter(([, match]) => match.group.includes(i18n.t('wardrobe.data.peak', { lng: 'zh-CN' }))).sort((a, b) => b[1].group.localeCompare(a[1].group));
      setMatchId((previous) => previousKey === next.account_key && next.catalog.matches[previous] ? previous : ([...latest, ...matches][0] ?? [''])[0]);
      if (previousKey !== next.account_key) { setChoice(null); setCompleted(null); }
    }).catch((cause: unknown) => { if (!cancelled) setError(String(cause)); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [activeUid, refreshToken]);

  useEffect(() => {
    worker.current?.terminate(); worker.current = null;
    setStage('');
  }, [settings, payload, matchId, choice, goal, planScope, excludedIds]);
  useEffect(() => () => { worker.current?.terminate(); }, []);
  useEffect(() => { setLevelLimit(LEVEL_PAGE); }, [query, levelFilter, matchId]);

  const dirty = !!payload && JSON.stringify(settings) !== saved;
  // Levels and bonuses save themselves; the indicator reports the outcome.
  useEffect(() => {
    if (!dirty || !payload) return;
    const key = payload.account_key;
    const draft = settings;
    const timer = setTimeout(() => {
      setSaving(true);
      void saveScoring(key, draft).then(() => {
        if (payloadRef.current?.account_key === key) setSaved(JSON.stringify(draft));
      }).catch((cause: unknown) => {
        if (payloadRef.current?.account_key === key) setError(String(cause));
      }).finally(() => setSaving(false));
    }, 800);
    return () => clearTimeout(timer);
  }, [dirty, payload, settings]);

  const profile = useMemo(() => payload ? buildOwnedProfile(payload, settings) : null, [payload, settings]);
  const match = payload?.catalog.matches[matchId];
  const seriesMatchIds = useMemo(() => {
    if (!payload || !match) return [];
    const stageNumber = (name: string) => Number(/第(\d+)场/.exec(name)?.[1] ?? Infinity);
    return Object.entries(payload.catalog.matches)
      .filter(([, m]) => m.group === match.group)
      .sort((a, b) => stageNumber(a[1].name) - stageNumber(b[1].name))
      .map(([id]) => id);
  }, [payload, match]);
  const resultMatch = completed ? payload?.catalog.matches[completed.matchId] : undefined;
  const used = useMemo(() => new Set([
    ...(result?.[mode]?.pieces.flatMap((piece) => piece.item.group ? [piece.item.group] : []) ?? []),
    ...(result?.batch?.upgrades.map((up) => up.groupId) ?? []),
  ]), [result, mode]);
  // Best potential score for this match: the most useful levels come first.
  const groupValue = useMemo(() => {
    const values = new Map<string, number>();
    if (!payload || !profile || !match) return values;
    const context = { counts: {}, suits: new Set<string>() };
    for (const item of profile.items) {
      if (!item.group) continue;
      const record = payload.catalog.items[item.id];
      const score = scorePiece(payload.catalog, item, payload.catalog.curves[record.curve].ratios.length - 1, match,
        settings.heart, match.bonuses, context).score;
      values.set(item.group, Math.max(values.get(item.group) ?? 0, score));
    }
    return values;
  }, [payload, profile, match, settings.heart]);
  const starBadges = useMemo(
    () => (payload && match ? starRequiredGroupBadges(payload.catalog, match) : new Map<string, string[]>()),
    [payload, match],
  );
  const matching = useMemo(() => (profile?.groups ?? []).filter((group) =>
    `${group.name} ${group.part}`.includes(query)
    && (levelFilter === 'all' || levelFilter === 'unknown' && group.level === null || levelFilter === 'used' && used.has(group.id)))
    .sort((a, b) => {
      const aStar = starBadges.has(a.id) ? 1 : 0;
      const bStar = starBadges.has(b.id) ? 1 : 0;
      if (aStar !== bStar) return bStar - aStar;
      return (groupValue.get(b.id) ?? 0) - (groupValue.get(a.id) ?? 0);
    }), [profile, query, levelFilter, used, groupValue, starBadges]);
  const unknownCount = profile?.groups.filter((group) => group.level === null).length ?? 0;

  function changeSettings(update: (previous: ScoringSettings) => ScoringSettings) {
    setSettings(update); setError('');
  }
  function setLevel(group: string, level: number | null) {
    changeSettings((previous) => {
      const levels = { ...previous.levels };
      if (level === null) delete levels[group]; else levels[group] = level;
      return { ...previous, levels };
    });
  }
  const pendingAutoRunRef = useRef(false);
  function setLevelsBatch(updates: Record<string, number | null>, autoRun = false) {
    if (autoRun) pendingAutoRunRef.current = true;
    changeSettings((previous) => {
      const levels = { ...previous.levels };
      for (const [group, level] of Object.entries(updates)) {
        if (level === null) delete levels[group]; else levels[group] = level;
      }
      return { ...previous, levels };
    });
  }
  useEffect(() => {
    if (!pendingAutoRunRef.current) return;
    pendingAutoRunRef.current = false;
    run();
  }, [settings]);
  function run(overrideExcluded?: string[]) {
    if (!payload || !profile || !match) return;
    const activeExcluded = overrideExcluded ?? excludedIds;
    worker.current?.terminate();
    const task = new Worker(new URL('../services/scoring/calculator.worker.ts', import.meta.url), { type: 'module' });
    worker.current = task; setError(''); setStage(t('wardrobe.calc.preparing'));
    const key = contextKey;
    const target = matchId;
    task.onmessage = (event: MessageEvent<{ stage?: string; result?: CalculationResult; error?: string }>) => {
      if (worker.current !== task) return;
      if (event.data.stage) setStage(event.data.stage);
      if (event.data.result) setCompleted({ value: event.data.result, key, matchId: target });
      if (event.data.error) setError(event.data.error);
      if (event.data.result || event.data.error) { setStage(''); task.terminate(); worker.current = null; }
    };
    task.onerror = (event) => {
      if (worker.current !== task) return;
      setError(event.message || t('wardrobe.calc.workerFail')); setStage(''); task.terminate(); worker.current = null;
    };
    task.postMessage({
      catalog: payload.catalog,
      owned: profile.items,
      settings,
      matchId,
      matchIds: planScope === 'series' && seriesMatchIds.length > 1 ? seriesMatchIds : undefined,
      excludedIds: activeExcluded,
      choice,
      goal,
    });
  }
  function toggleExclude(id: string) {
    setExcludedIds((prev) => {
      const next = prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id];
      setTimeout(() => run(next), 0);
      return next;
    });
  }
  async function copyOutfit() {
    const outfit = result?.[mode];
    if (!outfit || !resultMatch || !payload) return;
    const lines = [`${resultMatch.group} · ${resultMatch.name}`, t('wardrobe.calc.copyScore', { mode: mode === 'current' ? t('wardrobe.knownLevels') : t('wardrobe.radiantPotential'), score: number(outfit.score) }),
      ...outfit.pieces.map((piece) => t('wardrobe.calc.copyPiece', { part: (payload.catalog.part_names[piece.type] ?? '').split(' / ').pop(), name: piece.item.name, level: levelLabel(piece.level) }))];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      setCopied(true); setTimeout(() => setCopied(false), 1500);
    } catch (cause) { setError(String(cause)); }
  }

  if (loading) return <div className="flex items-center justify-center gap-2 py-16 text-sm text-text-secondary"><Loader2 className="h-4 w-4 animate-spin" />{t('wardrobe.calc.loading')}</div>;
  if (!payload || !profile) return <p className={clsx(card, 'text-sm text-warning')} role="alert">{error || t('wardrobe.calc.readFirstShort')}</p>;

  return <div className="space-y-4">
    <WardrobeMatchPicker matches={payload.catalog.matches} value={matchId} onChange={(id) => { setMatchId(id); setChoice(null); }} />
    <div className="grid items-start gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
    <aside className="space-y-3 lg:sticky lg:top-0">
      <section className={clsx(card, 'space-y-3')}>
        <label className="block space-y-1.5 text-xs text-text-secondary"><span>{t('wardrobe.calc.goal')}</span>
          <select className={field} value={goal} onChange={(event) => setGoal(event.target.value as typeof goal)}><option value="stars">{t('wardrobe.calc.goalStars')}</option><option value="score">{t('wardrobe.calc.goalScore')}</option></select></label>
        {seriesMatchIds.length > 1 && (
          <label className="block space-y-1.5 text-xs text-text-secondary"><span>{t('wardrobe.calc.scope')}</span>
            <select className={field} value={planScope} onChange={(event) => setPlanScope(event.target.value as typeof planScope)}>
              <option value="single">{t('wardrobe.calc.scopeSingle')}</option>
              <option value="series">{t('wardrobe.calc.scopeSeries', { count: seriesMatchIds.length })}</option>
            </select>
          </label>
        )}
        {!!match?.choices.length && <label className="block space-y-1.5 text-xs text-text-secondary"><span>{t('wardrobe.fieldBonus')}</span>
          <select className={field} value={choice ?? ''} onChange={(event) => setChoice(event.target.value === '' ? null : Number(event.target.value))}>
            <option value="">{t('wardrobe.calc.autoChoice')}</option>
            {match.choices.map((bonus, index) => <option value={index} key={index}>{bonusLabel(bonus)}</option>)}
          </select></label>}
        {!!ranksIn(match).length && <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-text-secondary">{t('wardrobe.calc.thresholds')} <span className="text-text-muted">{t('wardrobe.calc.thresholdsHint')}</span></span>
            {!!Object.keys(settings.rank_thresholds[matchId] ?? {}).length && (
              <button type="button" className="text-[11px] text-accent hover:underline" onClick={() => changeSettings((previous) => {
                const next = { ...previous.rank_thresholds };
                delete next[matchId];
                return { ...previous, rank_thresholds: next };
              })}>{t('wardrobe.calc.restore')}</button>
            )}
          </div>
          <div className="grid grid-cols-3 gap-2">{ranksIn(match).map((rank) => <label key={rank} className="space-y-1 text-[11px] text-text-muted"><span>{rankName(rank)}</span>
            <input type="number" min="0" className={clsx(field, '!px-2 !py-1.5 !text-xs')} placeholder={String(match?.thresholds?.[rank] ?? t('wardrobe.calc.thresholdPlaceholder'))} value={settings.rank_thresholds[matchId]?.[rank] ?? ''} onChange={(event) => {
              const raw = event.target.value;
              const value = Number(raw);
              if (raw !== '' && (!Number.isFinite(value) || value < 0)) return;
              changeSettings((previous) => {
                const thresholds = { ...previous.rank_thresholds[matchId] };
                if (raw === '') delete thresholds[rank]; else thresholds[rank] = value;
                return { ...previous, rank_thresholds: { ...previous.rank_thresholds, [matchId]: thresholds } };
              });
            }} />
          </label>)}</div></div>}
        <button onClick={stage ? () => { worker.current?.terminate(); worker.current = null; setStage(''); } : () => run()} disabled={!profile.items.length || !match}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-5 py-2.5 text-sm font-medium text-on-accent hover:bg-accent-hover disabled:opacity-40">
          {stage ? <Square className="h-4 w-4" /> : stale ? <RefreshCw className="h-4 w-4" /> : <Calculator className="h-4 w-4" />}{stage ? t('wardrobe.calc.stop') : stale ? t('wardrobe.calc.recalc') : planScope === 'series' && seriesMatchIds.length > 1 ? t('wardrobe.calc.runSeries', { count: seriesMatchIds.length }) : t('wardrobe.calc.run')}</button>
        {stage && <p className="flex items-center gap-1.5 text-xs text-text-secondary"><Loader2 className="h-3.5 w-3.5 animate-spin" />{stage}</p>}
        {error && <p className="flex items-start gap-1.5 text-xs text-warning" role="alert"><AlertCircle className="h-4 w-4 shrink-0" />{error}</p>}
      </section>
      <section className={clsx(card, 'space-y-2 text-xs text-text-secondary')}>
        <div className="flex justify-between"><span>{t('wardrobe.calc.usable')}</span><strong className="text-text-primary tabular-nums">{t('wardrobe.calc.usableCount', { count: profile.aligned })}</strong></div>
        <div className="flex justify-between"><span>{t('wardrobe.levelUnknown')}</span><strong className={clsx('tabular-nums', unknownCount ? 'text-warning' : 'text-text-primary')}>{t('wardrobe.calc.unknownGroups', { count: unknownCount })}</strong></div>
        <div className="flex justify-between"><span>{t('wardrobe.calc.eurekaRead')}</span><strong className="text-text-primary tabular-nums">{t('wardrobe.calc.eurekaCount', { count: profile.items.filter((item) => !item.group).length })}</strong></div>
        {(!payload.snapshot || !payload.snapshot.complete) && <button onClick={onOpenRead} className="text-accent hover:underline">{payload.snapshot ? t('wardrobe.calc.scanResume') : t('wardrobe.calc.scanNone')}</button>}
        {!!profile.skipped.length && <details><summary className="cursor-pointer">{t('wardrobe.calc.pendingId', { count: profile.skipped.length })}</summary>
          <div className="mt-2 max-h-32 space-y-1 overflow-auto">{profile.skipped.map((item, index) => <p key={index}>{item.part} · {item.name} · {item.reason}</p>)}</div></details>}
        <p className="border-t border-border pt-2 text-[11px] text-text-muted">{saving ? t('wardrobe.calc.saving') : dirty ? t('wardrobe.calc.pendingSave') : t('wardrobe.calc.saved')} · {t('wardrobe.calc.dataVersion', { version: payload.catalog.version })} · <a className="hover:underline" href={payload.catalog.source.url} target="_blank" rel="noreferrer" onClick={(event) => {
          if (!isTauri()) return;
          event.preventDefault();
          void openUrl(payload.catalog.source.url).catch((cause: unknown) => setError(String(cause)));
        }}>{payload.catalog.source.name}</a></p>
      </section>
    </aside>

    <div className="min-w-0 space-y-3">
      {match && <MatchBrief match={match} catalog={payload.catalog} />}
      {!!excludedIds.length && (
        <section className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warning/30 bg-warning/5 px-3.5 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-warning">{t('wardrobe.calc.excludedBanner', { count: excludedIds.length })}</span>
            {excludedIds.map((id) => {
              const name = payload.catalog.items[id]?.name ?? id;
              return (
                <button key={id} type="button" onClick={() => toggleExclude(id)}
                  className="inline-flex items-center gap-1 rounded-md border border-border bg-bg-secondary px-2 py-0.5 text-text-primary hover:border-accent"
                  title={t('wardrobe.calc.restoreOne')}>
                  {name}<X className="h-3 w-3 text-text-muted" />
                </button>
              );
            })}
          </div>
          <button type="button" onClick={() => { setExcludedIds([]); setTimeout(() => run([]), 0); }}
            className="inline-flex items-center gap-1 text-text-secondary hover:text-text-primary">
            <RotateCcw className="h-3 w-3" />{t('wardrobe.calc.restoreAll')}
          </button>
        </section>
      )}
      {result && resultMatch ? <>
        {stale && <p className="flex items-center gap-1.5 rounded-lg bg-warning/10 px-3 py-2 text-xs text-warning"><AlertCircle className="h-3.5 w-3.5" />{t('wardrobe.calc.stale', { which: completed!.matchId !== matchId ? t('wardrobe.calc.staleWhich', { name: resultMatch.name }) : '' })}</p>}
        {result.batch && (
          <WardrobeBatchPlanView
            batch={result.batch}
            catalog={payload.catalog}
            activeMatchId={matchId}
            onSelectStage={(id) => { setMatchId(id); setChoice(null); }}
            accountKey={payload.account_key}
            materials={payload.materials}
            sourceLabel={t('wardrobe.calc.seriesSource', { group: resultMatch.group, count: result.batch.stages.length })}
            onMaterialsChange={(next) => setPayload((prev) => prev ? { ...prev, materials: next } : prev)}
          />
        )}
        <div className={clsx('grid grid-cols-2 gap-2', stale && 'opacity-60')} role="tablist">{(['current', 'potential'] as const).map((key) => {
          const outfit = result[key];
          return <button key={key} role="tab" aria-selected={mode === key} onClick={() => setMode(key)}
            className={clsx('rounded-xl border p-3 text-left', mode === key ? 'border-accent bg-accent/10' : 'border-border bg-bg-secondary hover:bg-bg-hover')}>
            <span className="flex items-center gap-1.5 text-xs text-text-secondary">{key === 'potential' && <Sparkles className="h-3.5 w-3.5 text-accent" />}{key === 'current' ? t('wardrobe.knownLevels') : t('wardrobe.afterRadiant')}</span>
            <span className="mt-1.5 flex items-center gap-3"><strong className={clsx('text-2xl font-semibold tabular-nums', mode === key && 'text-accent')}>{outfit ? number(outfit.score) : '—'}</strong>{outfit && <Stars outfit={outfit} match={resultMatch} />}</span>
            {key === 'potential' && outfit && result.current && <span className="mt-1 block text-xs text-text-muted">{t('wardrobe.calc.aboveKnown', { score: number(outfit.score - result.current.score) })}</span>}
          </button>;
        })}</div>
        <div className="flex items-center justify-between text-xs text-text-muted"><span>{t('wardrobe.calc.elapsed', { time: result.elapsedMs < 100 ? t('wardrobe.calc.underTenth') : (result.elapsedMs / 1000).toFixed(1) })}</span>
          <div className="flex items-center gap-3">
            <button type="button" onClick={() => setShareOpen(true)} disabled={!result[mode]} className="flex items-center gap-1 hover:text-text-primary disabled:opacity-40"><ImageIcon className="h-3.5 w-3.5" />{t('wardrobe.calc.shareImage')}</button>
            <button onClick={() => void copyOutfit()} disabled={!result[mode]} className="flex items-center gap-1 hover:text-text-primary disabled:opacity-40">{copied ? <Check className="h-3.5 w-3.5" /> : <ClipboardCopy className="h-3.5 w-3.5" />}{copied ? t('wardrobe.copied') : t('wardrobe.calc.copyOutfit')}</button>
          </div>
        </div>
        {result[mode] && (
          <WardrobePhotoCardModal
            open={shareOpen}
            onClose={() => setShareOpen(false)}
            outfit={result[mode]!}
            match={resultMatch}
            catalog={payload.catalog}
            modeLabel={mode === 'current' ? t('wardrobe.knownLevels') : t('wardrobe.afterRadiant')}
          />
        )}
        <div className={clsx(stale && 'opacity-60')}><OutfitView outfit={result[mode]} potentialOutfit={result.potential} payload={payload} profile={profile} settings={settings} matchId={completed?.matchId ?? matchId} match={resultMatch} potential={mode === 'potential'} setLevel={setLevel} setLevelsBatch={setLevelsBatch} excludedIds={excludedIds} onToggleExclude={toggleExclude} onMaterialsChange={(next) => setPayload((prev) => prev ? { ...prev, materials: next } : prev)} /></div>
      </> : <div className={clsx(card, 'py-10 text-center text-sm text-text-secondary')}>{profile.items.length ? t('wardrobe.calc.pickStage') : t('wardrobe.calc.needScan')}</div>}

      <details className={card} open={unknownCount > 0 && !result}><summary className="cursor-pointer text-sm font-medium">{t('wardrobe.calc.fillLevels')} <span className="ml-1 text-xs font-normal text-text-muted">{t('wardrobe.calc.fillSummary', { groups: profile.groups.length, unknown: unknownCount })}</span></summary>
        <p className="mt-3 text-xs leading-5 text-text-secondary">{t('wardrobe.calc.fillHelp')}</p>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <div className="flex gap-1 rounded-lg bg-bg-primary p-0.5">{([['unknown', t('wardrobe.unknown')], ['used', t('wardrobe.calc.filterUsed')], ['all', t('wardrobe.all')]] as const).map(([id, label]) =>
            <button key={id} onClick={() => setLevelFilter(id)} className={clsx('rounded-lg px-2.5 py-1 text-xs', levelFilter === id ? 'bg-accent/10 font-medium text-accent' : 'text-text-secondary hover:text-text-primary')}>{label}</button>)}</div>
          <label className="flex min-w-40 flex-1 items-center gap-2"><Search className="h-4 w-4 shrink-0 text-text-muted" /><input className={clsx(field, '!py-1.5 !text-xs')} placeholder={t('wardrobe.calc.searchPieces')} aria-label={t('wardrobe.calc.searchGroups')} value={query} onChange={(event) => setQuery(event.target.value)} /></label>
        </div>
        <div className="mt-3 divide-y divide-border">{matching.slice(0, levelLimit).map((group) => {
          const badges = starBadges.get(group.id);
          return <div key={group.id} className="flex items-center gap-3 py-2">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-1.5">
                <p className="truncate text-sm">{group.name}</p>
                {badges?.map((b) => (
                  <span key={b} className="rounded bg-warning/15 px-1.5 py-0.2 text-[10px] font-medium text-warning">
                    {b}
                  </span>
                ))}
              </div>
              <p className="mt-0.5 truncate text-xs text-text-muted">{t('wardrobe.calc.ownedColors', { part: group.part, count: group.owned, gift: group.inferred ? t('wardrobe.calc.radiantGift', { name: group.inferred }) : '' })}</p>
            </div>
            <span className="shrink-0 text-xs tabular-nums text-text-muted">{number(groupValue.get(group.id) ?? 0)}</span>
            <LevelInput value={settings.levels[group.id] ?? null} inferred={group.inferred} onChange={(level) => setLevel(group.id, level)} />
          </div>;
        })}
        {!matching.length && <p className="py-4 text-center text-xs text-text-muted">{levelFilter === 'used' && !result ? t('wardrobe.calc.usedEmpty') : t('wardrobe.calc.noneMatch')}</p>}</div>
        {matching.length > levelLimit && <button onClick={() => setLevelLimit((previous) => previous + LEVEL_PAGE)} className="mt-2 w-full rounded-lg border border-border py-1.5 text-xs hover:bg-bg-hover">{t('wardrobe.calc.showMore', { count: Math.min(LEVEL_PAGE, matching.length - levelLimit), total: matching.length })}</button>}
      </details>

      <WardrobeHeartEditor
        heart={settings.heart}
        onChange={(updater) => changeSettings((previous) => ({ ...previous, heart: updater(previous.heart) }))}
      />
    </div>
    </div>
  </div>;
}
