/**
 * Update checks and downloads only ever use this repository's GitHub releases.
 * It is compiled in instead of read from interface.json, so an interface.json copied
 * from another build cannot point the updater at that build's releases.
 */
export const UPDATE_REPOSITORY = { owner: 'sc-lacanlale', repo: 'MaaPetit' } as const;

export const UPDATE_REPOSITORY_SLUG = `${UPDATE_REPOSITORY.owner}/${UPDATE_REPOSITORY.repo}`;

export const UPDATE_RELEASES_URL = `https://github.com/${UPDATE_REPOSITORY_SLUG}/releases`;

const RELEASE_ASSET_PREFIX = `/${UPDATE_REPOSITORY_SLUG}/releases/download/`;

export function isUpdateReleaseAsset(url: string | undefined): boolean {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return (
      parsed.protocol === 'https:'
      && parsed.hostname === 'github.com'
      && !parsed.search
      && !parsed.hash
      && parsed.pathname.startsWith(RELEASE_ASSET_PREFIX)
    );
  } catch {
    return false;
  }
}
