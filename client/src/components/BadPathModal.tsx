import { useTranslation } from 'react-i18next';
import { AlertTriangle, Download, FolderOpen, PackageX } from 'lucide-react';
import { exit } from '@tauri-apps/plugin-process';
import { UPDATE_RELEASES_URL as RELEASES_URL } from '@/services/updateSource';

export type BadPathType = 'root' | 'temp' | 'patch' | 'incomplete';

interface BadPathModalProps {
  show: boolean;
  type: BadPathType;
}

export function BadPathModal({ show, type }: BadPathModalProps) {
  const { t } = useTranslation();

  const handleExit = async () => {
    await exit(0);
  };

  const handleOpenReleases = () => {
    void import('@tauri-apps/plugin-opener')
      .then(({ openUrl }) => openUrl(RELEASES_URL))
      .catch(() => {
        window.open(RELEASES_URL, '_blank', 'noopener,noreferrer');
      });
  };

  if (!show) return null;

  const isLinux =
    typeof navigator !== 'undefined' &&
    /linux/i.test(navigator.userAgent) &&
    !/windows|win32|win64/i.test(navigator.userAgent);
  const isPackageIssue = type === 'patch' || type === 'incomplete';
  const showWindowsPackageGuide = isPackageIssue && !(type === 'incomplete' && isLinux);

  const headerTitle =
    type === 'patch'
      ? t('badPath.patchHeader')
      : type === 'incomplete'
        ? t('badPath.incompleteHeader')
        : t('badPath.title');

  const mainTitle =
    type === 'root'
      ? t('badPath.rootTitle')
      : type === 'temp'
        ? t('badPath.tempTitle')
        : type === 'patch'
          ? t('badPath.patchTitle')
          : t('badPath.incompleteTitle');

  const mainDescription =
    type === 'root'
      ? t('badPath.rootDescription')
      : type === 'temp'
        ? t('badPath.tempDescription')
        : type === 'patch'
          ? t('badPath.patchDescription')
          : type === 'incomplete' && isLinux
            ? t('badPath.linuxIncompleteDescription')
            : t('badPath.incompleteDescription');

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="mxu-overlay-surface w-full max-w-md mx-4 bg-bg-secondary rounded-xl shadow-2xl border border-border overflow-hidden animate-in zoom-in-95 duration-200">
        {/* 标题栏 */}
        <div className="flex items-center px-4 py-3 bg-bg-tertiary border-b border-border">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-5 h-5 text-warning" />
            <span className="text-sm font-medium text-text-primary">{headerTitle}</span>
          </div>
        </div>

        {/* 内容区 */}
        <div className="p-5 space-y-4">
          {/* 图标和主要提示 */}
          <div className="flex flex-col items-center text-center space-y-3">
            <div className="w-16 h-16 rounded-full bg-warning/10 flex items-center justify-center">
              {isPackageIssue ? (
                <PackageX className="w-8 h-8 text-warning" />
              ) : (
                <FolderOpen className="w-8 h-8 text-warning" />
              )}
            </div>
            <div className="space-y-2">
              <p className="text-text-primary font-medium">{mainTitle}</p>
              <p className="text-sm text-text-secondary leading-relaxed">{mainDescription}</p>
            </div>
          </div>

          {/* 提示区 */}
          {showWindowsPackageGuide ? (
            <div className="p-3 bg-bg-tertiary rounded-lg space-y-1.5 text-xs">
              <p className="font-medium text-text-primary">
                {t('badPath.packageGuideTitle')}
              </p>
              <p className="text-text-secondary">
                {t('badPath.packageFullLine')}
              </p>
              <p className="text-text-muted">
                {t('badPath.packagePatchLine')}
              </p>
            </div>
          ) : !isPackageIssue ? (
            <div className="p-3 bg-bg-tertiary rounded-lg">
              <p className="text-xs text-text-muted">
                {t('badPath.hint')}
              </p>
            </div>
          ) : null}
        </div>

        {/* 底部按钮 */}
        <div className="flex items-center justify-end gap-2 px-4 py-3 bg-bg-tertiary border-t border-border">
          {showWindowsPackageGuide && (
            <button
              onClick={handleOpenReleases}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors"
            >
              <Download className="w-4 h-4" />
              {t('badPath.downloadFull')}
            </button>
          )}
          <button
            onClick={handleExit}
            className={
              showWindowsPackageGuide
                ? 'px-4 py-2 text-sm bg-bg-secondary text-text-primary border border-border hover:bg-bg-hover rounded-lg transition-colors'
                : 'px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors'
            }
          >
            {t('badPath.exit')}
          </button>
        </div>
      </div>
    </div>
  );
}
