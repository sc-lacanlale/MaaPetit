import { useTranslation } from 'react-i18next';
import i18n from '@/i18n';
import { setResonanceEnabled, useResonanceStore, type ResonanceStatus } from '@/services/resonanceService';
import { isTauri } from '@/utils/paths';
import { Tooltip } from './ui/Tooltip';
import { SwitchTrack } from './ui/SwitchTrack';

export function resonanceStatusText(status: ResonanceStatus): string {
  if (status.busy) return i18n.t('resonance.syncing');
  if (status.auth_paused) return i18n.t('resonance.waitingLogin');
  if (status.error) return i18n.t('resonance.syncError');
  return status.enabled ? i18n.t('resonance.autoOn') : i18n.t('resonance.autoOff');
}

/** The automatic sync switch on the resonance page. */
export function ResonanceControl() {
  const { t } = useTranslation();
  const { status, ready, changing } = useResonanceStore();
  return <div role="group" aria-label={t('resonance.title')} className="flex shrink-0 items-center text-text-secondary">
    <span className="pl-2 text-sm">{status.enabled ? t('resonance.enabled') : t('resonance.disabled')}</span>
    <Tooltip side="bottom" content={isTauri() ? (status.enabled ? t('resonance.toggleOff') : t('resonance.toggleOn')) : t('resonance.desktopOnly')}>
      <button type="button" role="switch" aria-checked={status.enabled} aria-label={t('resonance.autoSync')}
        disabled={!isTauri() || !ready || changing} onClick={() => void setResonanceEnabled(!status.enabled)}
        className="flex items-center rounded-lg px-1.5 py-2 transition-colors hover:bg-bg-hover focus-visible:outline-2 focus-visible:outline-accent disabled:opacity-50">
        <SwitchTrack checked={status.enabled} compact />
      </button>
    </Tooltip>
    <span className="sr-only" role="status">{t('resonance.statusLine', { label: resonanceStatusText(status) })}</span>
  </div>;
}
