import { BookOpen, Calculator, Check, Clock, Hammer, RefreshCw, Play, Square, Shirt } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import { useEffect, useState } from 'react';
import { useAccountStateStore } from '@/stores/accountStateStore';
import { useWardrobeStore, startWardrobeRead, stopWardrobeRead, wardrobeLabels } from '@/services/wardrobeService';
import i18n from '@/i18n';
import { isTauri } from '@/utils/paths';
import { LogsPanel } from './LogsPanel';
import { Card, FeaturePage, primaryButton, secondaryButton, Stat, StatusBar } from './ui/FeaturePage';
import { WARDROBE_INSTANCE_ID } from '@/services/wardrobeService';
import { WardrobeBrowser } from './WardrobeBrowser';
import { WardrobeCalculator } from './WardrobeCalculator';
import { WardrobeCraftingPlanner } from './WardrobeCraftingPlanner';

export function WardrobePage({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const { data, error: accountError, refresh, loading } = useAccountStateStore();
  const { status, error } = useWardrobeStore();
  const [tab, setTab] = useState<'read' | 'browse' | 'crafting' | 'calculate'>('read');
  const [browserOpened, setBrowserOpened] = useState(false);
  const [craftingOpened, setCraftingOpened] = useState(false);
  const [calculatorOpened, setCalculatorOpened] = useState(false);
  const [refreshToken, setRefreshToken] = useState(0);
  const busy = ['starting', 'reading', 'stopping'].includes(status);
  const scan = data?.wardrobe?.last_scan ?? data?.wardrobe?.inventory;
  const parts = Object.entries(scan?.parts ?? {});
  useEffect(() => { void refresh().catch(() => {}); }, [refresh]);
  const tone = error || accountError ? 'warn' : busy ? 'busy' : scan?.complete ? 'ok' : 'idle';
  const tabs = [
    ['read', Shirt, t('wardrobe.page.scan'), t('wardrobe.page.scanDetail')],
    ['browse', BookOpen, t('wardrobe.page.browse'), t('wardrobe.page.browseDetail')],
    ['crafting', Hammer, t('wardrobe.page.craft'), t('wardrobe.page.craftDetail')],
    ['calculate', Calculator, t('wardrobe.page.calc'), t('wardrobe.page.calcDetail')],
  ] as const;
  return <FeaturePage icon={Shirt} title={t('wardrobe.page.title')} onBack={onClose} actions={<>
    {data?.uid && <span className="text-xs tabular-nums text-text-muted">UID {data.uid}</span>}
    <button onClick={() => void refresh().then(() => setRefreshToken((previous) => previous + 1)).catch(() => {})} disabled={loading} title={t('wardrobe.page.refresh')} aria-label={t('wardrobe.page.refresh')} className="rounded-lg p-2 hover:bg-bg-hover disabled:opacity-40"><RefreshCw className={clsx('h-4 w-4', loading && 'animate-spin')} /></button>
  </>}>
    <div role="tablist" aria-label={t('wardrobe.page.tabs')} className="grid grid-cols-2 gap-2 sm:grid-cols-4">
      {tabs.map(([id, Icon, label, detail]) =>
        <button key={id} type="button" role="tab" aria-selected={tab === id} onClick={() => {
          setTab(id);
          if (id === 'browse') setBrowserOpened(true);
          if (id === 'crafting') setCraftingOpened(true);
          if (id === 'calculate') setCalculatorOpened(true);
        }}
          className={clsx('rounded-xl border p-3 text-left transition-colors', tab === id ? 'border-accent bg-accent/10' : 'border-border bg-bg-secondary hover:bg-bg-hover')}>
          <span className="flex items-center gap-2 text-sm font-semibold"><Icon className={clsx('h-4 w-4', tab === id ? 'text-accent' : 'text-text-muted')} />{label}</span>
          <span className="mt-1 block text-xs text-text-secondary">{detail}</span>
        </button>)}
    </div>
    <div className={clsx('space-y-4', tab !== 'read' && 'hidden')}>
      <StatusBar tone={tone} title={wardrobeLabels[status]} detail={error || accountError || t('wardrobe.page.scanHint')}>
        <button disabled={!isTauri() || status === 'stopping'} onClick={() => busy ? stopWardrobeRead() : void startWardrobeRead()} className={busy ? secondaryButton : primaryButton}>
          {busy ? <Square className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}{busy ? t('wardrobe.page.stop') : scan ? scan.complete ? t('wardrobe.page.update') : t('wardrobe.page.resume') : t('wardrobe.page.start')}
        </button>
      </StatusBar>
      <div className="grid grid-cols-3 gap-3">
        <Stat label={t('wardrobe.page.scanned')} value={scan?.scanned_count ?? '—'} />
        <Stat label={t('wardrobe.page.partsDone')} value={<>{scan?.completed_parts ?? '—'}<span className="ml-1 text-sm font-normal text-text-muted">/ {scan?.total_parts ?? 28}</span></>} />
        <Stat label={t('wardrobe.page.ambiguous')} value={scan?.ambiguous_count ?? '—'} />
      </div>
      <Card title={t('wardrobe.page.partStats')} aside={<>
        <span className="text-xs text-text-secondary">{scan?.complete ? t('wardrobe.page.allParts') : scan ? t('wardrobe.page.thisProgress') : t('wardrobe.page.noRecord')}</span>
        {scan?.updated_at && <span className="text-xs text-text-muted">{new Date(scan.updated_at).toLocaleString(i18n.language, { hour12: false })}</span>}
      </>}>
        {parts.length ? <div className="grid grid-cols-2 gap-px bg-border/50 sm:grid-cols-4">{parts.map(([id, part]) =>
          <div key={id} className="flex items-center gap-2 bg-bg-secondary px-4 py-3"><span className="min-w-0 flex-1 truncate text-xs">{part.name}</span><strong className="text-sm font-semibold tabular-nums">{part.scanned_count}</strong>{part.complete ? <Check className="h-3.5 w-3.5 text-success" /> : <Clock className="h-3.5 w-3.5 text-text-muted" />}</div>)}</div>
          : <div className="flex flex-col items-center gap-2 px-5 py-10 text-text-muted"><Shirt className="mb-1 h-8 w-8 opacity-50" /><p className="text-sm">{t('wardrobe.page.empty')}</p></div>}
        {scan?.reason && <p className="border-t border-border px-4 py-3 text-xs leading-5 text-text-secondary">{scan.reason}</p>}
        {!!scan?.unconfirmed_count && <p className="border-t border-border px-4 py-3 text-xs leading-5 text-text-secondary">{t('wardrobe.page.unconfirmed', { count: scan.unconfirmed_count })}</p>}
      </Card>
      <Card><div className="h-52"><LogsPanel instanceId={WARDROBE_INSTANCE_ID} /></div></Card>
    </div>
    {browserOpened && <div className={clsx(tab !== 'browse' && 'hidden')}><WardrobeBrowser refreshToken={refreshToken} /></div>}
    {craftingOpened && <div className={clsx(tab !== 'crafting' && 'hidden')}><WardrobeCraftingPlanner refreshToken={refreshToken} /></div>}
    {calculatorOpened && <div className={clsx(tab !== 'calculate' && 'hidden')}><WardrobeCalculator refreshToken={refreshToken} onOpenRead={() => setTab('read')} /></div>}
  </FeaturePage>;
}
