import type { LucideIcon } from 'lucide-react';
import {
  BookOpen,
  CalendarCheck,
  CalendarDays,
  Camera,
  Compass,
  Fish,
  Flag,
  FlaskConical,
  Footprints,
  Gift,
  Landmark,
  Mail,
  Map,
  Milestone,
  Power,
  PowerOff,
  Repeat,
  Route,
  Store,
  Ticket,
  UtensilsCrossed,
  Waves,
  Wrench,
} from 'lucide-react';

const ICONS: Record<string, LucideIcon> = {
  BookOpen,
  CalendarCheck,
  CalendarDays,
  Camera,
  Compass,
  Fish,
  Flag,
  FlaskConical,
  Footprints,
  Gift,
  Landmark,
  Mail,
  Map,
  Milestone,
  Power,
  PowerOff,
  Repeat,
  Route,
  Store,
  Ticket,
  UtensilsCrossed,
  Waves,
  Wrench,
};

/** Lucide names in interface.json. File paths and URLs stay with the image loader. */
export function piIconName(icon?: string): string | undefined {
  if (!icon || icon.startsWith('$') || /[\\/.:]/.test(icon)) return undefined;
  return ICONS[icon] ? icon : undefined;
}

export function PiIcon({ name, className }: { name?: string; className?: string }) {
  const key = piIconName(name);
  const Icon = key ? ICONS[key] : undefined;
  if (!Icon) return null;
  return <Icon className={className} aria-hidden />;
}
