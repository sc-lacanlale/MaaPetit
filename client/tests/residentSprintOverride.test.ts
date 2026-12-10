import { describe, expect, it } from 'vitest';
import type { ProjectInterface, SelectedTask } from '@/types/interface';
import { normalizeExplorationSettings } from '@/types/exploration';
import { generateTaskPipelineOverride } from '@/utils/pipelineOverride';

const questInterface: ProjectInterface = {
  interface_version: 2,
  name: 'MaaPetit',
  controller: [{ name: 'petit_windows', type: 'Win32' }],
  resource: [{ name: 'default', path: ['./resource'], controller: ['petit_windows'] }],
  task: [
    { name: 'follow_quest', entry: 'MaaPetit_FollowQuest' },
    { name: 'exploration', entry: 'MaaPetit_Exploration', option: ['AssistAutoSprint'] },
  ],
  option: {
    AssistAutoSprint: {
      type: 'switch',
      default_case: 'No',
      cases: [
        {
          name: 'Yes',
          pipeline_override: { MaaPetit_Assist_AutoSprint: { custom_action_param: { value: true } } },
        },
        {
          name: 'No',
          pipeline_override: { MaaPetit_Assist_AutoSprint: { custom_action_param: { value: false } } },
        },
      ],
    },
  },
};

const task = (taskName: string, optionValues: SelectedTask['optionValues'] = {}): SelectedTask => ({
  id: taskName,
  taskName,
  enabled: true,
  expanded: false,
  optionValues,
});

const sprintValue = (json: string): unknown => {
  const overrides = JSON.parse(json) as Record<string, { custom_action_param?: { value?: unknown } }>[];
  const nodes = overrides.filter((item) => 'MaaPetit_Assist_AutoSprint' in item);
  return nodes.length ? nodes[nodes.length - 1].MaaPetit_Assist_AutoSprint.custom_action_param?.value : undefined;
};

describe('resident Auto-Sprint reaches every task', () => {
  it('sends the resident switch with a task that has no sprint option', () => {
    const on = { ...normalizeExplorationSettings(), AssistAutoSprint: true };
    const off = normalizeExplorationSettings();
    expect(off.AssistAutoSprint).toBe(false);
    const build = (settings?: typeof on) =>
      generateTaskPipelineOverride(task('follow_quest'), questInterface, 'petit_windows', 'default', {}, settings);
    expect(sprintValue(build(on))).toBe(true);
    expect(sprintValue(build(off))).toBe(false);
    expect(sprintValue(build())).toBeUndefined();
  });

  it('keeps the resident assist task option on top', () => {
    const json = generateTaskPipelineOverride(
      task('exploration', { AssistAutoSprint: { type: 'switch', value: true } }),
      questInterface,
      'petit_windows',
      'default',
      {},
      normalizeExplorationSettings(),
    );
    expect(sprintValue(json)).toBe(true);
  });
});
