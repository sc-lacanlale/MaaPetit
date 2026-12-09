import { useTranslation } from 'react-i18next';
import { Compass, Fish, Hand, Loader2, MapPin, Play, Square } from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import { EXPLORATION_INSTANCE_ID, explorationFeatures } from '@/types/exploration';
import { setExplorationEnabled, useExplorationStore } from '@/services/explorationService';
import { isTauri } from '@/utils/paths';
import { startFishing, stopFishing, useFishingStore } from '@/services/fishingService';
import { OptionEditor } from './OptionEditor';
import { Card, FeaturePage, primaryButton, secondaryButton, StatusBar } from './ui/FeaturePage';
import { MapMaskSection } from './settings/MapMaskSection';
import { LogsPanel } from './LogsPanel';
import { SwitchTrack } from './ui/SwitchTrack';

function FeatureRows({ features }: { features: readonly (typeof explorationFeatures)[number][] }) {
  const { t } = useTranslation();
  const settings = useAppStore((state) => state.explorationSettings);
  const setFeature = useAppStore((state) => state.setExplorationFeature);
  return <div className="divide-y divide-border">
    {features.map(({ key }) => <label key={key} className="relative flex cursor-pointer items-center gap-5 px-4 py-3 hover:bg-bg-hover/50">
      <div className="flex-1 space-y-0.5"><span className="text-sm font-medium">{t(`explorationPage.feature.${key}.label`)}</span><p className="text-xs leading-5 text-text-secondary">{t(`explorationPage.feature.${key}.description`)}</p></div>
      <input type="checkbox" role="switch" className="peer sr-only" checked={settings[key]} onChange={(event) => setFeature(key, event.target.checked)} />
      <SwitchTrack checked={settings[key]} />
    </label>)}
  </div>;
}

function FishingCard() {
  const { t } = useTranslation();
  const status = useFishingStore((state) => state.status);
  const busy = status !== 'idle';
  return <Card icon={Fish} title={t('explorationPage.fishingHere')} aside={<button type="button" disabled={!isTauri() || status === 'stopping'}
    onClick={() => busy ? stopFishing() : void startFishing()} className={busy ? secondaryButton : primaryButton}>
    {status === 'starting' || status === 'stopping' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : busy ? <Square className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
    {status === 'stopping' ? t('explorationPage.stopping') : busy ? t('explorationPage.stopFishing') : t('explorationPage.startFishing')}
  </button>}>
    <div className="space-y-3 px-4 py-3">
      <p className="text-xs leading-5 text-text-secondary">{t('explorationPage.fishingHint')}</p>
      {['FishingCastCount', 'FishingAbilityPlan', 'FishingRhythms'].map((key) => <OptionEditor key={key} optionKey={key} globalScope disabled={busy} />)}
    </div>
  </Card>;
}

export function ExplorationPage({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation();
  const { enabled, status, error } = useExplorationStore();
  return <FeaturePage icon={Compass} title={t('explorationPage.title')} onBack={onClose}>
    <StatusBar tone={status === 'error' ? 'warn' : status === 'running' ? 'ok' : status === 'off' ? 'idle' : 'busy'} title={t(`explorationPage.status.${status}`)}
      detail={error || t('explorationPage.statusDetail')}>
      <label className="relative flex cursor-pointer items-center gap-2 text-xs text-text-secondary">
        {t('explorationPage.enable')}
        <input type="checkbox" role="switch" className="peer sr-only" disabled={!isTauri()} checked={enabled} onChange={(event) => setExplorationEnabled(event.target.checked)} />
        <SwitchTrack checked={enabled} />
      </label>
    </StatusBar>
    <div className="grid items-start gap-4 lg:grid-cols-2">
      <div className="space-y-4">
        <Card icon={Hand} title={t('explorationPage.interaction')}>
          <FeatureRows features={explorationFeatures.slice(0, 4)} />
          <p className="border-t border-border px-4 py-3 text-xs leading-5 text-text-muted">{t('explorationPage.interactionNote')}</p>
        </Card>
      </div>
      <div className="space-y-4">
        <FishingCard />
        <Card icon={MapPin} title={t('explorationPage.mapMarkers')}><FeatureRows features={explorationFeatures.slice(4)} /></Card>
        <MapMaskSection />
      </div>
    </div>
    <Card><div className="h-52"><LogsPanel instanceId={EXPLORATION_INSTANCE_ID} /></div></Card>
  </FeaturePage>;
}
