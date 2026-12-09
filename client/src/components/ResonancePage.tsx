import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import i18n from '@/i18n';
import { AlertCircle, BookOpen, Download, Loader2, RefreshCw, Search } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'sonner';
import clsx from 'clsx';
import { refreshResonance, type ResonanceHistory, useResonanceStore } from '@/services/resonanceService';
import { activeBanners, collectionOutfits, historyRows, resonanceSummary } from '@/services/resonanceData';
import { isTauri } from '@/utils/paths';
import { ResonanceControl, resonanceStatusText } from './ResonanceControl';
import { FeaturePage, primaryButton, secondaryButton, Segmented, StatusBar } from './ui/FeaturePage';

function timeLabel(value: number | null | undefined) {
  return value ? new Date(value * 1000).toLocaleString(i18n.language, { hour12: false }) : i18n.t('resonance.neverSynced');
}
function pullTime(value: string) {
  if (/^\d+$/.test(value)) return timeLabel(Number(value) / (value.length > 10 ? 1000 : 1));
  return value;
}
const selectStyle = 'max-w-full rounded-lg border border-border bg-bg-secondary px-3 py-2 text-xs outline-none focus:border-accent';

export function ResonancePage({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const { status, connectionError } = useResonanceStore();
  const [selected, setSelected] = useState('');
  const [data, setData] = useState<ResonanceHistory | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [action, setAction] = useState(false);
  const [login, setLogin] = useState(false);
  const [banner, setBanner] = useState('all');
  const [rarity, setRarity] = useState('all');
  const [search, setSearch] = useState('');
  const [view, setView] = useState<'records' | 'outfits'>('outfits');
  const [completion, setCompletion] = useState('all');
  const [page, setPage] = useState(0);
  const [hoverBar, setHoverBar] = useState<{ pulls: number; count: number } | null>(null);
  const revision = useRef(0);
  const accountKey = selected || status.active_account || status.accounts[0]?.key || '';
  const account = status.accounts.find((item) => item.key === accountKey);
  const refreshHistory = useCallback(async () => {
    const request = ++revision.current;
    if (!accountKey || !account) { setData(null); setLoading(false); return; }
    setLoading(true);
    try {
      const value = await invoke<ResonanceHistory>('resonance_history', { accountKey });
      if (revision.current === request) { setData(value); setError(''); }
    } catch (reason) {
      if (revision.current === request) { setData(null); setError(String(reason)); }
    } finally { if (revision.current === request) setLoading(false); }
  }, [accountKey, account?.total, account?.notebook_total, account?.last_success, status.busy]);

  useEffect(() => { void refreshHistory(); return () => { revision.current++; }; }, [refreshHistory]);
  useEffect(() => { setPage(0); }, [accountKey, banner, rarity, search, view, completion]);
  useEffect(() => { setBanner('all'); setRarity('all'); }, [accountKey, view]);
  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false;
    const update = async () => {
      try {
        const result = await invoke<{ has_login: boolean }>('pearpal_status');
        if (!disposed) setLogin(result.has_login);
      } catch { /* Login actions report connection errors. */ }
    };
    void update();
    const subscription = listen('pearpal-login-changed', () => { void update(); void refreshResonance(); });
    return () => { disposed = true; void subscription.then((unlisten) => unlisten()).catch(() => {}); };
  }, []);

  // Keep a previous account's response out of the newly selected account view.
  const current = data?.history.account_key === accountKey ? data : null;
  const banners = useMemo(() => new Map(current?.banners.map((item) => [item.id, item]) ?? []), [current]);
  const knownBanners = useMemo(() => {
    if (!current) return [];
    return (view === 'records'
      ? Object.entries(current.history.banners).filter(([, entry]) => entry.pulls.length).map(([id]) => id)
      : Object.keys(current.history.notebook.pulls)).sort((a, b) => Number(b) - Number(a));
  }, [current, view]);
  const allOutfits = useMemo(() => current ? collectionOutfits(current, 'all') : [], [current]);
  const outfits = useMemo(() => current ? collectionOutfits(current, banner).filter((outfit) =>
    (rarity === 'all' || String(outfit.rarity) === rarity)
    && (completion === 'all' || (completion === 'complete' ? outfit.obtained === outfit.items.length : outfit.obtained < outfit.items.length))
    && (outfit.name + ' ' + outfit.parts.map((part) => part.name).join(' ')).includes(search.trim())) : [],
  [current, banner, rarity, completion, search]);
  const rows = useMemo(() => current ? historyRows(current).filter((row) =>
    (banner === 'all' || row.bannerId === banner) && (rarity === 'all' || String(row.rarity) === rarity)
    && (row.name + ' ' + row.item + ' ' + (banners.get(row.bannerId)?.name || row.bannerId)).includes(search.trim())) : [],
  [current, banner, rarity, search, banners]);
  const summary = useMemo(() => current ? resonanceSummary(current) : null, [current]);
  const active = useMemo(() => current ? activeBanners(current, allOutfits) : [], [current, allOutfits]);
  const distribution = summary?.distribution ?? [];
  const peak = Math.max(1, ...distribution.map((bar) => bar.count));
  const completeOutfits = allOutfits.filter((outfit) => outfit.obtained === outfit.items.length).length;
  const possibleGap = current && Object.values(current.history.banners).some((entry) => entry.possible_gap);
  const size = view === 'records' ? 50 : 12;
  const count = view === 'records' ? rows.length : outfits.length;
  const pages = Math.max(1, Math.ceil(count / size));
  const currentPage = Math.min(page, pages - 1);

  async function run(command: 'pearpal_open_login' | 'resonance_sync') {
    setAction(true);
    try { await invoke(command); await refreshResonance(); }
    catch (reason) { toast.error(String(reason)); }
    finally { setAction(false); }
  }
  async function exportHistory() {
    if (!accountKey || !current) return;
    setAction(true);
    try {
      const { save } = await import('@tauri-apps/plugin-dialog');
      const path = await save({ defaultPath: t('resonance.exportFile', { uid: current.history.uid, date: new Date().toISOString().slice(0, 10) }),
        filters: [{ name: 'JSON', extensions: ['json'] }] });
      if (!path) return;
      const content = await invoke<string>('resonance_export', { accountKey });
      const { writeTextFile } = await import('@tauri-apps/plugin-fs');
      await writeTextFile(path, content);
      toast.success(t('resonance.exported'));
    } catch (reason) { toast.error(String(reason)); }
    finally { setAction(false); }
  }

  const best = [...distribution].sort((a, b) => b.count - a.count)[0];
  const syncDetail = status.busy
    ? (status.banner
      ? (status.page ? t('resonance.bannerPage', { banner: status.banner, page: status.page }) : status.banner)
      : t('resonance.verifying'))
    : (status.enabled && !!status.next_sync && !status.auth_paused
      ? t('resonance.lastSyncNext', { time: timeLabel(account?.last_success), next: timeLabel(status.next_sync) })
      : t('resonance.lastSync', { time: timeLabel(account?.last_success) }));
  const bannerName = (id: string) => banners.get(id)?.name || t('resonance.bannerName', { id });
  return <FeaturePage icon={BookOpen} title={t('resonance.title')} onBack={onClose} actions={<>
      <select value={accountKey} onChange={(event) => setSelected(event.target.value)} aria-label={t('resonance.accountLabel')} className={clsx(selectStyle, '!py-1.5')}>
        {!status.accounts.length && <option value="">{t('resonance.noAccounts')}</option>}
        {status.accounts.map((item) => <option key={item.key} value={item.key}>UID {item.uid}</option>)}
      </select>
      <button disabled={!current || action} onClick={() => void exportHistory()} title={t('resonance.exportJson')} aria-label={t('resonance.exportJson')} className="rounded-lg p-2 hover:bg-bg-hover disabled:opacity-40"><Download className="h-4 w-4" /></button>
      <ResonanceControl />
    </>}>
        <StatusBar tone={status.error || connectionError ? 'warn' : status.busy ? 'busy' : status.enabled ? 'ok' : 'idle'} title={resonanceStatusText(status)}
          detail={syncDetail}>
          <button disabled={!isTauri() || action} onClick={() => void run('pearpal_open_login')} className={secondaryButton}>{login ? t('resonance.switchAccount') : t('resonance.login')}</button>
          <button disabled={!isTauri() || action || status.busy} onClick={() => void run('resonance_sync')} className={primaryButton}><RefreshCw className={clsx('h-3.5 w-3.5', status.busy && 'animate-spin')} />{t('resonance.syncNow')}</button>
        </StatusBar>
        {(status.error || connectionError || error) && <p role="alert" className="flex items-center gap-2 rounded-xl border border-error/25 bg-error/5 p-3 text-sm text-error"><AlertCircle className="h-4 w-4 shrink-0" />{connectionError || error || status.error}</p>}

        {summary && <section className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)]">
          <div className="rounded-xl border border-border bg-bg-secondary p-4">
            <p className="text-xs text-text-secondary">{t('resonance.totalPulls')}</p>
            <p className="mt-1 flex items-baseline gap-2"><strong className="text-4xl font-semibold tabular-nums">{summary.total.toLocaleString(i18n.language)}</strong><span className="text-sm text-text-secondary">{t('resonance.pullsUnit')}</span>
              <span className="ml-auto text-right text-xs text-text-secondary">{t('resonance.collected')} <strong className="text-base font-semibold tabular-nums text-text-primary">{completeOutfits}</strong> / {allOutfits.length} {t('resonance.sets')}</span></p>
            <div className="mt-4 grid grid-cols-3 gap-2">{[
              { label: t('resonance.limitedFive'), value: summary.limitedFive.count, detail: t('resonance.perItem', { average: summary.limitedFive.average.toFixed(1) }) },
              { label: t('resonance.standardFive'), value: summary.standardFive.count, detail: t('resonance.perItem', { average: summary.standardFive.average.toFixed(1) }) },
              { label: t('resonance.limitedFour'), value: summary.limitedFour.count, detail: t('resonance.perItem', { average: summary.limitedFour.average.toFixed(1) }) },
            ].map((item) => <div key={item.label} className="rounded-lg bg-bg-primary px-3 py-2.5">
              <p className="text-xs text-text-secondary">{item.label}</p>
              <p className="mt-1 text-xl font-semibold tabular-nums">{item.value}</p>
              <p className="mt-0.5 text-xs tabular-nums text-text-muted">{item.detail}</p>
            </div>)}</div>
            <p className="mt-3 text-xs leading-5 text-text-secondary">{summary.earlyShare > 0 && t('resonance.earlyShare', { percent: (summary.earlyShare * 100).toFixed(0) })}{t('resonance.hardShare', { percent: (summary.hardShare * 100).toFixed(0) })}</p>
          </div>
          <div className="rounded-xl border border-border bg-bg-secondary p-4">
            <div className="flex items-baseline gap-2"><h2 className="text-sm font-semibold">{t('resonance.fiveStarChart')}</h2><span className="text-xs tabular-nums text-text-muted">{t('resonance.averagePulls', { average: summary.fiveAverage.toFixed(1) })}</span>
              <span className="ml-auto h-4 text-xs tabular-nums text-text-secondary">{hoverBar ? t('resonance.pullCount', { pulls: hoverBar.pulls, count: hoverBar.count }) : best?.count ? t('resonance.mostCommon', { pulls: best.pulls, count: best.count }) : ''}</span></div>
            <div className="mt-3 flex h-36 items-end gap-0.5" role="img" aria-label={distribution.map((bar) => t('resonance.distributionItem', { pulls: bar.pulls, count: bar.count })).join(t('resonance.listSep'))} onMouseLeave={() => setHoverBar(null)}>
              {distribution.map((bar) => <div key={bar.pulls} onMouseEnter={() => setHoverBar(bar)} className="flex h-full min-w-0 flex-1 flex-col justify-end">
                <div className={clsx('rounded-t transition-colors', hoverBar?.pulls === bar.pulls ? 'bg-accent' : 'bg-accent/70')} style={{ height: `${bar.count / peak * 100}%`, minHeight: bar.count ? 2 : 0 }} />
              </div>)}
            </div>
            <div className="mt-1 flex gap-0.5 border-t border-border pt-1 text-[10px] tabular-nums text-text-muted">{distribution.map((bar) => <span key={bar.pulls} className="min-w-0 flex-1 text-center">{bar.pulls % 5 === 0 || bar.pulls === 1 ? bar.pulls : ''}</span>)}</div>
          </div>
        </section>}

        {!!active.length && <section aria-label={t('resonance.currentBanners')}>
          <h2 className="mb-2 text-sm font-semibold">{t('resonance.currentBanners')}</h2>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">{active.map((item) => <button key={item.id} onClick={() => { setView('outfits'); setBanner(item.id); }}
            className="rounded-xl border border-border bg-bg-secondary p-4 text-left transition-colors hover:border-accent/60">
            <div className="flex items-baseline gap-2"><h3 className="min-w-0 flex-1 truncate text-sm font-medium">{item.name}</h3><span className="shrink-0 text-xs tabular-nums text-text-muted">{t('resonance.daysLeft', { count: item.left })}</span></div>
            <p className="mt-2 text-xl font-semibold tabular-nums">{item.missing ? t('resonance.missingPieces', { count: item.missing }) : t('resonance.allCollected')}</p>
            <p className="mt-0.5 text-xs leading-5 text-text-secondary">{item.missing ? t('resonance.estimatedPulls', { count: item.need }) : t('resonance.skipBanner')}{item.since > 0 && t('resonance.sinceLastFive', { count: item.since })}</p>
          </button>)}</div>
        </section>}

        <section className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            <Segmented label={t('resonance.viewLabel')} value={view} onChange={setView} options={[['outfits', t('resonance.outfitView')], ['records', t('resonance.recordView')]] as const} />
            <select value={banner} onChange={(event) => setBanner(event.target.value)} aria-label={t('resonance.bannerLabel')} className={clsx(selectStyle, '!py-1.5 max-w-44')}><option value="all">{t('resonance.allBanners')}</option>{knownBanners.map((id) => <option key={id} value={id}>{bannerName(id)}</option>)}</select>
            <select value={rarity} onChange={(event) => setRarity(event.target.value)} aria-label={t('resonance.rarityLabel')} className={clsx(selectStyle, '!py-1.5')}><option value="all">{t('resonance.allRarities')}</option><option value="5">{t('resonance.fiveStar')}</option><option value="4">{t('resonance.fourStar')}</option>{view === 'records' && <option value="3">{t('resonance.threeStar')}</option>}</select>
            {view === 'outfits' && <select value={completion} onChange={(event) => setCompletion(event.target.value)} aria-label={t('resonance.completionLabel')} className={clsx(selectStyle, '!py-1.5')}><option value="all">{t('resonance.allProgress')}</option><option value="incomplete">{t('resonance.incomplete')}</option><option value="complete">{t('resonance.complete')}</option></select>}
            <label className="flex min-w-36 flex-1 items-center gap-2 rounded-lg border border-border bg-bg-secondary px-3 focus-within:border-accent"><Search className="h-3.5 w-3.5 text-text-muted" /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder={view === 'outfits' ? t('resonance.searchOutfits') : t('resonance.searchRecords')} aria-label={t('resonance.searchLabel')} className="min-w-0 flex-1 bg-transparent py-1.5 text-xs outline-none" /></label>
          </div>
          {possibleGap && view === 'records' && <p className="rounded-lg bg-warning/5 px-3 py-2 text-xs text-warning">{t('resonance.possibleGap')}</p>}
          {loading && !current ? <div className="flex items-center justify-center gap-2 p-16 text-sm text-text-muted"><Loader2 className="h-4 w-4 animate-spin" />{t('resonance.loadingRecords')}</div>
            : !count ? <div className="flex flex-col items-center gap-3 rounded-xl border border-border bg-bg-secondary px-4 py-16 text-text-muted"><BookOpen className="h-8 w-8 opacity-40" /><p className="text-sm">{current ? t('resonance.noMatches') : t('resonance.loginPrompt')}</p></div>
            : view === 'outfits' ? <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-2">{outfits.slice(currentPage * size, currentPage * size + size).map((outfit) => {
              const full = outfit.obtained === outfit.items.length;
              const low = Math.min(...outfit.parts.flatMap((part) => part.pity));
              return <article key={outfit.id} className="rounded-xl border border-border bg-bg-secondary p-4">
                <div className="flex items-start gap-3">
                  <div className="min-w-0 flex-1">
                    <h3 className="truncate text-sm font-semibold" title={outfit.name}>{outfit.name}</h3>
                    <p className="mt-0.5 truncate text-xs text-text-muted"><span className={clsx('mr-1.5 tracking-tight', outfit.rarity === 5 ? 'text-warning' : 'text-accent')} aria-label={t('resonance.starAria', { count: outfit.rarity })}>{'★'.repeat(outfit.rarity)}</span>{outfit.banner}</p>
                  </div>
                  <div className="shrink-0 text-right">
                    <p className="text-sm font-semibold tabular-nums">{full ? (outfit.copies > 1 ? t('resonance.copies', { count: outfit.copies }) : t('resonance.complete')) : `${outfit.obtained} / ${outfit.items.length}`}</p>
                    <p className="mt-0.5 text-xs tabular-nums text-text-muted">{outfit.spent ? t('resonance.spentAverage', { spent: outfit.spent, average: outfit.average.toFixed(1) }) : t('resonance.notPulled')}</p>
                  </div>
                </div>
                <ul className="mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-3">{outfit.parts.map((part) => {
                  const lucky = part.count > 0 && part.pity[0] === low && low <= (outfit.rarity === 5 ? 10 : 5);
                  return <li key={part.item} title={part.name + (part.count ? t('resonance.partOwned', { pulls: part.pity.join(t('resonance.pullSep')) }) : t('resonance.partMissing'))}
                    className={clsx('flex min-w-0 items-center gap-1.5 rounded-lg px-2 py-1.5 text-xs', part.count ? 'bg-bg-primary' : 'border border-dashed border-border-strong text-text-muted')}>
                    <span className="min-w-0 flex-1 truncate">{part.name}</span>
                    {part.count > 1 && <span className="shrink-0 tabular-nums text-text-muted">×{part.count}</span>}
                    {part.count > 0 && <strong className={clsx('shrink-0 font-semibold tabular-nums', lucky && 'text-accent')}>{part.pity[0]}</strong>}
                  </li>;
                })}</ul>
              </article>;
            })}</div>
            : <div className="overflow-auto rounded-xl border border-border bg-bg-secondary"><table className="w-full text-xs"><thead className="text-left text-text-muted"><tr><th className="px-4 py-2.5 font-normal">{t('resonance.colTime')}</th><th className="px-4 py-2.5 font-normal">{t('resonance.colResult')}</th><th className="px-4 py-2.5 font-normal">{t('resonance.colBanner')}</th></tr></thead><tbody>{rows.slice(currentPage * size, currentPage * size + size).map((row) => <tr key={row.key} className={clsx('border-t border-border/60 hover:bg-bg-hover/50', row.rarity === 5 && 'bg-warning/5')}><td className="whitespace-nowrap px-4 py-2.5 tabular-nums text-text-secondary">{pullTime(row.time)}</td><td className="px-4 py-2.5"><span className={clsx('mr-2 text-[11px] tabular-nums', row.rarity === 5 ? 'font-semibold text-warning' : row.rarity === 4 ? 'text-accent' : 'text-text-muted')}>{row.rarity || '—'}★</span><span title={row.item} className={clsx(row.rarity === 5 && 'font-medium')}>{row.name}</span></td><td className="px-4 py-2.5 text-text-secondary">{bannerName(row.bannerId)}</td></tr>)}</tbody></table></div>}
          {count > size && <div className="flex items-center gap-3 text-xs text-text-secondary"><span className="mr-auto">{t('resonance.pageSummary', { count, unit: view === 'records' ? t('resonance.recordUnit') : t('resonance.setUnit'), page: currentPage + 1, pages })}</span><button disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)} className="rounded-lg border border-border px-2.5 py-1 hover:bg-bg-hover disabled:opacity-30">{t('aggregator.previousPage')}</button><button disabled={currentPage + 1 >= pages} onClick={() => setPage(currentPage + 1)} className="rounded-lg border border-border px-2.5 py-1 hover:bg-bg-hover disabled:opacity-30">{t('aggregator.nextPage')}</button></div>}
        </section>
        <p className="px-1 text-[11px] leading-5 text-text-muted">{t('resonance.footer', { uid: current?.history.uid || '<UID>', updated: status.catalog_updated_at || '—' })}</p>
  </FeaturePage>;
}
