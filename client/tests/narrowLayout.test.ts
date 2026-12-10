import { describe, expect, it } from 'vitest';
import { formatNarrowLogBadge, resolveToolbarStartState } from '@/utils/narrowLayout';

describe('narrowLayout helpers', () => {
  it('formats log count badges cleanly and caps above 99', () => {
    expect(formatNarrowLogBadge(0)).toBeNull();
    expect(formatNarrowLogBadge(-5)).toBeNull();
    expect(formatNarrowLogBadge(Number.NaN)).toBeNull();
    expect(formatNarrowLogBadge(7)).toBe('7');
    expect(formatNarrowLogBadge(99)).toBe('99');
    expect(formatNarrowLogBadge(100)).toBe('99+');
    expect(formatNarrowLogBadge(420)).toBe('99+');
  });

  it('resolves toolbar start/stop button state in priority order', () => {
    const labels = {
      stopping: 'Stopping...',
      stop: 'Stop',
      starting: 'Connecting...',
      start: 'Start',
    };

    expect(
      resolveToolbarStartState({
        isStopping: true,
        isRunning: true,
        isStarting: true,
        isDisabled: false,
        labels,
      }),
    ).toEqual({ tone: 'warning', icon: 'spinner', label: 'Stopping...', disabled: true });

    expect(
      resolveToolbarStartState({
        isStopping: false,
        isRunning: true,
        isStarting: true,
        isDisabled: true,
        labels,
      }),
    ).toEqual({ tone: 'error', icon: 'stop', label: 'Stop', disabled: false });

    expect(
      resolveToolbarStartState({
        isStopping: false,
        isRunning: false,
        isStarting: true,
        isDisabled: false,
        labels,
      }),
    ).toEqual({ tone: 'success', icon: 'spinner', label: 'Connecting...', disabled: true });

    expect(
      resolveToolbarStartState({
        isStopping: false,
        isRunning: false,
        isStarting: false,
        isDisabled: true,
        labels,
      }),
    ).toEqual({ tone: 'disabled', icon: 'play', label: 'Start', disabled: true });

    expect(
      resolveToolbarStartState({
        isStopping: false,
        isRunning: false,
        isStarting: false,
        isDisabled: false,
        labels,
      }),
    ).toEqual({ tone: 'accent', icon: 'play', label: 'Start', disabled: false });
  });
});
