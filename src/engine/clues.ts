import type { Clue } from './types.ts';

/** Looks a clue up in the bundled tables: calling codes, side of the road, number plates, area codes, territories. */
interface Entry {
  admin1?: string;
  admin2?: string;
  city?: string;
  note?: string;
}
interface Tables {
  callingCodes: Record<string, Array<{ country: string }>>;
  drivingSide: Record<string, { side: 'left' | 'right' }>;
  territories: Record<string, Array<{ name: string; region: string; subregion: string; status: string }>>;
  regionPacks: Record<string, { country: string; plates: Record<string, Entry[]>; areaCodes: Record<string, Entry[]> }>;
}

let tables: Promise<Tables> | null = null;
const load = () =>
  (tables ??= fetch('data/clues_tables.json').then((r) => {
    if (!r.ok) throw new Error('The clue tables could not be loaded.');
    return r.json();
  }));

// names in the tables that differ from the names AutoBolt shows
const SAME: Record<string, string> = {
  usa: 'united states', 'united states of america': 'united states', uk: 'united kingdom', 'great britain': 'united kingdom',
  'republic of korea': 'south korea', korea: 'south korea', turkiye: 'turkey', türkiye: 'turkey', 'czech republic': 'czechia',
  'russian federation': 'russia', 'viet nam': 'vietnam', "cote d'ivoire": 'ivory coast', "côte d'ivoire": 'ivory coast',
  'côte d’ivoire': 'ivory coast', uae: 'united arab emirates', burma: 'myanmar', swaziland: 'eswatini', 'cape verde': 'cabo verde',
  'democratic republic of the congo': 'dr congo', 'congo, democratic republic of the': 'dr congo', 'congo-kinshasa': 'dr congo',
  'republic of the congo': 'congo', 'congo-brazzaville': 'congo', 'east timor': 'timor-leste', macedonia: 'north macedonia',
  'palestinian territories': 'palestine', 'state of palestine': 'palestine', macau: 'macao', 'the bahamas': 'bahamas', 'the gambia': 'gambia',
  holland: 'netherlands', 'the netherlands': 'netherlands', 'lao pdr': 'laos', 'brunei darussalam': 'brunei', 'hong kong sar china': 'hong kong',
};
const plain = (s: string) => {
  const low = s.toLowerCase().replace(/\(.*?\)/g, '').replace(/ & /g, ' and ').replace(/\bst\b\.? /g, 'saint ').replace(/\s+/g, ' ').trim();
  return SAME[low] ?? low;
};

export function codesOf(names: string[], countries: Record<string, string>): string[] {
  const wanted = new Set(names.map(plain));
  return Object.entries(countries).filter(([, name]) => wanted.has(plain(name))).map(([code]) => code);
}

const list = (names: string[], most = 6) => (names.length > most ? `${names.slice(0, most).join(', ')} and ${names.length - most} more` : names.join(', '));
const place = (e: Entry) => [e.city, e.admin2, e.admin1].filter(Boolean).join(', ') || e.note || '';

export function findClues(query: string, t: Tables, countries: Record<string, string>): Clue[] {
  const q = query.trim();
  const low = q.toLowerCase();
  const out: Clue[] = [];
  const side = /^(left|lht|left[- ]hand.*)$/.test(low) ? 'left' : /^(right|rht|right[- ]hand.*)$/.test(low) ? 'right' : null;
  if (side) {
    const codes = codesOf(Object.entries(t.drivingSide).filter(([, v]) => v.side === side).map(([k]) => k), countries);
    out.push({ id: `side-${side}`, title: `Traffic drives on the ${side}`, detail: `${codes.length} countries`, codes });
  }
  if (/^(\+|00)?\s?\d[\d\s-]{0,20}$/.test(q)) {
    const digits = q.replace(/^\s*(\+|00)/, '').replace(/\D/g, '');
    const byDigits = new Map(Object.entries(t.callingCodes).map(([k, v]) => [k.replace(/\D/g, ''), v]));
    // a full number starts with its country's code; the longest code that fits is the right one
    for (let n = Math.min(7, digits.length); n > 0; n--) {
      const hit = byDigits.get(digits.slice(0, n));
      if (!hit?.length) continue;
      const names = hit.map((h) => h.country);
      out.push({ id: `call-${digits.slice(0, n)}`, title: `Phone code +${digits.slice(0, n)}`, detail: list(names), codes: codesOf(names, countries) });
      break;
    }
  }
  for (const [code, pack] of Object.entries(t.regionPacks)) {
    const plate = pack.plates[q] ?? pack.plates[q.toUpperCase()];
    if (plate?.length) out.push({ id: `plate-${code}-${q}`, title: `Number plate ${q}: ${pack.country}`, detail: list(plate.map(place).filter(Boolean), 3), codes: codesOf([pack.country], countries) });
    const area = pack.areaCodes[q];
    if (area?.length) out.push({ id: `area-${code}-${q}`, title: `Area code ${q}: ${pack.country}`, detail: list(area.map(place).filter(Boolean), 3), codes: codesOf([pack.country], countries) });
  }
  if (low.length >= 3) {
    const named = codesOf([q], countries);
    if (named.length) out.push({ id: `country-${named[0]}`, title: countries[named[0]], detail: 'Country', codes: named });
    for (const [owner, items] of Object.entries(t.territories))
      for (const i of items)
        if (i.name.toLowerCase().includes(low))
          out.push({ id: `land-${owner}-${i.name}`, title: `${i.name} (${owner})`, detail: `${i.status}, ${i.subregion || i.region}`, codes: codesOf([i.name, owner], countries) });
  }
  return out.slice(0, 8);
}

export async function searchClues(query: string, countries: Record<string, string>): Promise<Clue[]> {
  return query.trim() ? findClues(query, await load(), countries) : [];
}
