import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

const fixture = vi.hoisted(() => ({
  state: {
    backendOS: 'windows',
    backendArch: 'x86_64',
    mirrorChyanSettings: { channel: 'stable' },
    proxySettings: {},
    projectInterface: {
      name: 'MaaPetit',
      version: '0.2.1',
      github: 'https://github.com/architect9331/MaaPetit',
      mirrorchyan_rid: 'MaaPetit',
    },
  } as Record<string, any>,
  invoke: vi.fn(),
  exists: vi.fn(),
}));

vi.mock('@/stores/appStore', () => ({ useAppStore: { getState: () => fixture.state } }));
vi.mock('@/services/configService', () => ({ backupConfigBeforeUpdate: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: fixture.invoke }));
vi.mock('@tauri-apps/plugin-fs', () => ({ exists: fixture.exists }));

import {
  checkAndPrepareDownload,
  downloadUpdate,
  getPendingUpdateInfo,
  savePendingUpdateInfo,
} from '../src/services/updateService';
import {
  UPDATE_RELEASES_URL,
  UPDATE_REPOSITORY,
  UPDATE_REPOSITORY_SLUG,
  isUpdateReleaseAsset,
} from '../src/services/updateSource';

const FORK_ASSET = 'https://github.com/sc-lacanlale/MaaPetit/releases/download/v0.2.2/MaaPetit-v0.2.2-win-x86_64.zip';
const UPSTREAM_ASSET = 'https://github.com/architect9331/MaaPetit/releases/download/v0.2.2/MaaPetit-v0.2.2-win-x86_64.zip';
const root = new URL('../../', import.meta.url);
const readRepoFile = (path: string) => readFileSync(new URL(path, root), 'utf8');

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) return sourceFiles(path);
    return /\.(ts|tsx)$/.test(name) ? [path] : [];
  });
}

beforeEach(() => {
  vi.clearAllMocks();
  const values = new Map<string, string>();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => values.set(key, value),
    removeItem: (key: string) => values.delete(key),
  });
});

afterEach(() => vi.unstubAllGlobals());

describe('update repository', () => {
  it('is the fork and accepts only its release assets', () => {
    expect(UPDATE_REPOSITORY).toEqual({ owner: 'sc-lacanlale', repo: 'MaaPetit' });
    expect(UPDATE_RELEASES_URL).toBe('https://github.com/sc-lacanlale/MaaPetit/releases');
    expect(isUpdateReleaseAsset(FORK_ASSET)).toBe(true);
    for (const url of [
      UPSTREAM_ASSET,
      'https://github.com/sc-lacanlale/MaaPetit-evil/releases/download/v0.2.2/x.zip',
      'http://github.com/sc-lacanlale/MaaPetit/releases/download/v0.2.2/x.zip',
      `${FORK_ASSET}?redirect=https://example.invalid`,
      'https://download.mirrorchyan.com/MaaPetit/v0.2.2.zip',
      'not a url',
      undefined,
    ]) {
      expect(isUpdateReleaseAsset(url)).toBe(false);
    }
  });

  it('checks only the fork even when interface.json names upstream and MirrorChyan', async () => {
    fixture.invoke.mockImplementation(async (command: string) => {
      if (command === 'get_github_releases') {
        return [{
          tag_name: 'v0.2.2',
          name: 'v0.2.2',
          body: 'notes',
          prerelease: false,
          draft: false,
          assets: [{ name: 'MaaPetit-v0.2.2-win-x86_64.zip', size: 10, browser_download_url: FORK_ASSET }],
        }];
      }
      throw new Error(`unexpected command ${command}`);
    });

    const info = await checkAndPrepareDownload({ currentVersion: '0.2.1', channel: 'stable' });

    expect(fixture.invoke).toHaveBeenCalledTimes(1);
    expect(fixture.invoke).toHaveBeenCalledWith('get_github_releases', expect.objectContaining({
      owner: 'sc-lacanlale',
      repo: 'MaaPetit',
    }));
    expect(info).toMatchObject({ hasUpdate: true, downloadUrl: FORK_ASSET, downloadSource: 'github' });
  });

  it('refuses to download anything that is not a fork release asset', async () => {
    for (const url of [UPSTREAM_ASSET, 'https://download.mirrorchyan.com/MaaPetit/v0.2.2.zip']) {
      const result = await downloadUpdate({ url, savePath: 'cache/update.zip' });
      expect(result.success).toBe(false);
    }
    expect(fixture.invoke).not.toHaveBeenCalledWith('download_file', expect.anything());
  });

  it('drops a pending update that was not downloaded from the fork', async () => {
    fixture.exists.mockResolvedValue(true);
    localStorage.setItem('mxu-pending-update', JSON.stringify({
      versionName: 'v0.2.2',
      releaseNote: '',
      downloadSavePath: 'cache/upstream.zip',
      downloadSource: 'mirrorchyan',
      timestamp: 1,
    }));

    expect(await getPendingUpdateInfo('0.2.1')).toBeNull();
    expect(localStorage.getItem('mxu-pending-update')).toBeNull();
    expect(fixture.invoke).toHaveBeenCalledWith('move_file_to_old', { filePath: 'cache/upstream.zip' });

    savePendingUpdateInfo({
      versionName: 'v0.2.2',
      releaseNote: '',
      downloadSavePath: 'cache/fork.zip',
      downloadSource: 'github',
      timestamp: 2,
    });
    expect(await getPendingUpdateInfo('0.2.1')).toMatchObject({
      downloadSavePath: 'cache/fork.zip',
      repository: UPDATE_REPOSITORY_SLUG,
    });
  });

  it('ships config that points at the fork and has no MirrorChyan resource', () => {
    const projectInterface = JSON.parse(readRepoFile('interface.json'));
    expect(projectInterface.github).toBe(`https://github.com/${UPDATE_REPOSITORY_SLUG}`);
    expect(projectInterface).not.toHaveProperty('mirrorchyan_rid');
    expect(JSON.parse(readRepoFile('build/update-mirrors.json')).repository).toBe(UPDATE_REPOSITORY_SLUG);

    const lib = readRepoFile('client/src-tauri/src/lib.rs');
    expect(lib).not.toContain('check_mirrorchyan_update');
  });

  it('mentions upstream only as attribution, never as a download source', () => {
    const allowed = [join('components', 'settings', 'AboutSection.tsx'), join('i18n', 'locales')];
    const srcDir = new URL('../src', import.meta.url).pathname;
    const offenders = sourceFiles(srcDir)
      .filter((path) => readFileSync(path, 'utf8').includes('architect9331'))
      .filter((path) => !allowed.some((part) => path.includes(part)));
    expect(offenders).toEqual([]);
    for (const path of sourceFiles(srcDir)) {
      expect(readFileSync(path, 'utf8')).not.toContain('check_mirrorchyan_update');
    }
  });
});
