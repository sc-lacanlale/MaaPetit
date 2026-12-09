import { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Card, primaryButton, secondaryButton } from '@/components/ui/FeaturePage';
import { invoke } from '@tauri-apps/api/core';
import { isTauri } from '@/utils/windowUtils';

type Status = {
  has_login?: boolean;
  authenticated?: boolean;
  star_collected?: number;
  dewdrop_collected?: number;
  box_collected?: number;
  error?: string;
};

export function MapMaskSection() {
  const { t } = useTranslation();
  const [status, setStatus] = useState<Status>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const refresh = useCallback(async () => {
    try {
      setStatus(await invoke<Status>('pearpal_status'));
    } catch (reason) {
      setError(String(reason));
    }
  }, []);

  useEffect(() => {
    if (!isTauri()) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void import('@tauri-apps/api/event').then(async ({ listen }) => {
      const off = await listen<string>('pearpal-login-error', ({ payload }) => setError(payload));
      if (disposed) off();
      else unlisten = off;
    }).catch(() => {});
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => {
      disposed = true;
      unlisten?.();
      window.clearInterval(timer);
    };
  }, [refresh]);

  if (!isTauri()) return null;

  async function run(command: string) {
    setBusy(true);
    setError('');
    try {
      await invoke(command);
      await refresh();
    } catch (reason) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title={t('mapMask.title')} aside={<span className="text-xs text-text-secondary">{status.has_login
      ? status.authenticated ? t('mapMask.loggedIn') : t('mapMask.savedLogin') : t('mapMask.notLoggedIn')}</span>}>
      <div className="space-y-3 px-4 py-3">
        <p className="text-xs leading-5 text-text-secondary">
          {t('mapMask.description')}
        </p>
        {status.has_login && status.authenticated && (
          <p className="text-xs tabular-nums text-text-secondary">{t('mapMask.collected', { stars: status.star_collected ?? '—', dew: status.dewdrop_collected ?? '—', boxes: status.box_collected ?? '—' })}</p>
        )}
        {(error || (status.has_login && status.error)) && (
          <p role="status" className="text-xs text-error">{error || status.error}</p>
        )}
        <div className="flex gap-2">
          <button type="button" className={primaryButton} disabled={busy} onClick={() => void run('pearpal_open_login')}>
            {status.has_login ? t('mapMask.relogin') : t('resonance.login')}
          </button>
          {status.has_login && (
            <button type="button" className={secondaryButton} disabled={busy} onClick={() => void run('pearpal_logout')}>{t('mapMask.logout')}</button>
          )}
        </div>
      </div>
    </Card>
  );
}
