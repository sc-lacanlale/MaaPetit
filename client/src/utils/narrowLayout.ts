export type NarrowPaneTab = 'tasks' | 'logs' | 'assist';

export interface ToolbarStartStateInput {
  isStopping: boolean;
  isRunning: boolean;
  isStarting: boolean;
  isDisabled: boolean;
  labels: {
    stopping: string;
    stop: string;
    starting: string;
    start: string;
  };
}

export interface ToolbarStartState {
  tone: 'warning' | 'error' | 'success' | 'disabled' | 'accent';
  icon: 'spinner' | 'stop' | 'play';
  label: string;
  disabled: boolean;
}

export function formatNarrowLogBadge(count: number): string | null {
  if (!Number.isFinite(count) || count <= 0) return null;
  const normalized = Math.floor(count);
  return normalized > 99 ? '99+' : String(normalized);
}

export function resolveToolbarStartState(input: ToolbarStartStateInput): ToolbarStartState {
  const { isStopping, isRunning, isStarting, isDisabled, labels } = input;
  if (isStopping) {
    return { tone: 'warning', icon: 'spinner', label: labels.stopping, disabled: true };
  }
  if (isRunning) {
    return { tone: 'error', icon: 'stop', label: labels.stop, disabled: false };
  }
  if (isStarting) {
    return { tone: 'success', icon: 'spinner', label: labels.starting, disabled: true };
  }
  if (isDisabled) {
    return { tone: 'disabled', icon: 'play', label: labels.start, disabled: true };
  }
  return { tone: 'accent', icon: 'play', label: labels.start, disabled: false };
}
