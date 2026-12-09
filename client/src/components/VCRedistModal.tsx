import { useState, useCallback, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { X, AlertTriangle, Loader2, CheckCircle, XCircle } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getCacheDir, joinPath } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import { formatSize, formatSpeed } from './UpdateInfoCard';

const log = loggers.app;

// 根据架构获取最新 v14 VC++ 运行库下载地址和文件名（对应 MSVC 2015–2026）
function getVCRedistInfo(architecture: string): { url: string; filename: string } {
  switch (architecture) {
    case 'x86':
      return {
        url: 'https://aka.ms/vc14/vc_redist.x86.exe',
        filename: 'vc_redist.x86.exe',
      };
    case 'aarch64':
      return {
        url: 'https://aka.ms/vc14/vc_redist.arm64.exe',
        filename: 'vc_redist.arm64.exe',
      };
    case 'x86_64':
    default:
      return {
        url: 'https://aka.ms/vc14/vc_redist.x64.exe',
        filename: 'vc_redist.x64.exe',
      };
  }
}

interface DownloadProgress {
  downloaded_size: number;
  total_size: number;
  speed: number;
  progress: number;
  session_id: number;
}

type Status = 'downloading' | 'download_failed' | 'installing' | 'retrying' | 'success' | 'failed';

interface VCRedistModalProps {
  show: boolean;
  onClose: () => void;
}

export function VCRedistModal({ show, onClose }: VCRedistModalProps) {
  const { t } = useTranslation();
  const [status, setStatus] = useState<Status>('downloading');
  const [downloadProgress, setDownloadProgress] = useState<DownloadProgress | null>(null);
  const [error, setError] = useState<string | null>(null);

  const currentSessionId = useRef<number | null>(null);
  const hasStarted = useRef(false);

  // 自动执行流程
  const runAutoProcess = useCallback(async () => {
    try {
      // 1. 下载
      setStatus('downloading');
      setDownloadProgress(null);
      setError(null);

      // 获取系统架构并选择对应的下载地址
      const architecture = await invoke<string>('get_arch');
      const { url: vcredistUrl, filename: vcredistFilename } = getVCRedistInfo(architecture);
      log.info(`Arch: ${architecture}, download: ${vcredistFilename}`);

      const cacheDir = await getCacheDir();
      const downloadPath = joinPath(cacheDir, vcredistFilename);

      log.info(`Downloading VC++ runtime: ${vcredistUrl} -> ${downloadPath}`);

      const sessionId = await invoke<number>('download_file', {
        url: vcredistUrl,
        savePath: downloadPath,
        totalSize: null,
      });

      currentSessionId.current = sessionId;
      log.info('VC++ runtime download finished');

      // 2. 运行安装程序并等待
      setStatus('installing');
      log.info(`Running installer: ${downloadPath}`);

      const exitCode = await invoke<number>('run_and_wait', { filePath: downloadPath });
      log.info(`Installer exited, code: ${exitCode}`);

      // 3. 重试加载 DLL
      setStatus('retrying');
      log.info('Retrying MaaFramework load...');

      try {
        const version = await invoke<string>('retry_load_maa_library');
        log.info(`MaaFramework loaded, version: ${version}`);
        setStatus('success');
      } catch (retryErr) {
        log.warn('MaaFramework reload failed:', retryErr);
        setStatus('failed');
        setError(t('vcredist.stillFailed'));
      }
    } catch (err) {
      log.error('VC++ runtime install failed:', err);
      setStatus('download_failed');
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [t]);

  // 监听下载进度
  useEffect(() => {
    if (!show) return;

    let unlisten: (() => void) | null = null;

    const setupListener = async () => {
      unlisten = await listen<DownloadProgress>('download-progress', (event) => {
        if (
          currentSessionId.current !== null &&
          event.payload.session_id !== currentSessionId.current
        ) {
          return;
        }
        if (currentSessionId.current === null && status === 'downloading') {
          currentSessionId.current = event.payload.session_id;
        }
        setDownloadProgress(event.payload);
      });
    };

    setupListener();

    return () => {
      if (unlisten) {
        unlisten();
      }
    };
  }, [show, status]);

  // 弹窗显示时自动开始流程
  useEffect(() => {
    if (show && !hasStarted.current) {
      hasStarted.current = true;
      runAutoProcess();
    }
  }, [show, runAutoProcess]);

  // 重置状态当关闭时
  useEffect(() => {
    if (!show) {
      hasStarted.current = false;
      currentSessionId.current = null;
    }
  }, [show]);

  if (!show) return null;

  const isProcessing = status === 'downloading' || status === 'installing' || status === 'retrying';
  const canClose = !isProcessing;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm animate-in fade-in duration-200"
      onClick={canClose ? onClose : undefined}
    >
      <div
        className="mxu-overlay-surface w-full max-w-md mx-4 bg-bg-secondary rounded-xl shadow-2xl border border-border overflow-hidden animate-in zoom-in-95 duration-200"
        onClick={(e) => e.stopPropagation()}
      >
        {/* 标题栏 */}
        <div className="flex items-center justify-between px-4 py-3 bg-bg-tertiary border-b border-border">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-5 h-5 text-warning" />
            <span className="text-sm font-medium text-text-primary">
              {t('vcredist.title')}
            </span>
          </div>
          {canClose && (
            <button
              onClick={onClose}
              className="p-1.5 rounded-lg hover:bg-bg-hover transition-colors"
            >
              <X className="w-4 h-4 text-text-muted" />
            </button>
          )}
        </div>

        {/* 内容区 */}
        <div className="p-4 space-y-4">
          {/* 说明文字 */}
          <div className="text-sm text-text-secondary">
            <p>
              {t('vcredist.description')}
            </p>
          </div>

          {/* 下载中 */}
          {status === 'downloading' && (
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-sm text-text-primary">
                <Loader2 className="w-4 h-4 animate-spin text-accent" />
                <span>{t('vcredist.downloading')}</span>
              </div>
              {downloadProgress && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs text-text-muted">
                    <span>
                      {formatSize(downloadProgress.downloaded_size)} /{' '}
                      {formatSize(downloadProgress.total_size)}
                    </span>
                    <span>{formatSpeed(downloadProgress.speed)}</span>
                  </div>
                  <div className="h-2 bg-bg-tertiary rounded-full overflow-hidden">
                    <div
                      className="h-full bg-accent transition-all duration-300"
                      style={{ width: `${downloadProgress.progress}%` }}
                    />
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 下载失败 */}
          {status === 'download_failed' && error && (
            <div className="space-y-3">
              <div className="flex items-center gap-2 p-3 bg-error/10 text-error rounded-lg">
                <XCircle className="w-5 h-5 shrink-0" />
                <span className="text-sm">{t('vcredist.downloadFailed')}</span>
              </div>
              <p className="text-xs text-text-muted">{error}</p>
            </div>
          )}

          {/* 等待安装 */}
          {status === 'installing' && (
            <div className="flex items-center gap-2 text-sm text-text-primary">
              <Loader2 className="w-4 h-4 animate-spin text-accent" />
              <span>
                {t('vcredist.waitingInstall')}
              </span>
            </div>
          )}

          {/* 重试加载 */}
          {status === 'retrying' && (
            <div className="flex items-center gap-2 text-sm text-text-primary">
              <Loader2 className="w-4 h-4 animate-spin text-accent" />
              <span>{t('vcredist.retrying')}</span>
            </div>
          )}

          {/* 成功 */}
          {status === 'success' && (
            <div className="flex items-center gap-2 p-3 bg-success/10 text-success rounded-lg">
              <CheckCircle className="w-5 h-5" />
              <span className="text-sm">{t('vcredist.success')}</span>
            </div>
          )}

          {/* 最终失败 */}
          {status === 'failed' && (
            <div className="space-y-3">
              <div className="flex items-center gap-2 p-3 bg-warning/10 text-warning rounded-lg">
                <AlertTriangle className="w-5 h-5 shrink-0" />
                <span className="text-sm">{error}</span>
              </div>
              <p className="text-xs text-text-muted">
                {t('vcredist.restartHint')}
              </p>
            </div>
          )}
        </div>

        {/* 底部按钮 */}
        <div className="flex items-center justify-end gap-2 px-4 py-3 bg-bg-tertiary border-t border-border">
          {/* 下载失败 - 重试按钮 */}
          {status === 'download_failed' && (
            <>
              <button
                onClick={onClose}
                className="px-4 py-2 text-sm text-text-secondary hover:bg-bg-hover rounded-lg transition-colors"
              >
                {t('common.close')}
              </button>
              <button
                onClick={() => {
                  hasStarted.current = false;
                  runAutoProcess();
                }}
                className="px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors"
              >
                {t('vcredist.retry')}
              </button>
            </>
          )}

          {/* 成功或最终失败 - 关闭按钮 */}
          {(status === 'success' || status === 'failed') && (
            <button
              onClick={onClose}
              className="px-4 py-2 text-sm bg-accent text-on-accent hover:bg-accent-hover rounded-lg transition-colors"
            >
              {t('common.confirm')}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
