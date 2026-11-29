export type MacroRegionPackId =
  | 'east-asia'
  | 'north-america'
  | 'west-central-eu'
  | 'east-eu-cis'
  | 'latam'
  | 'sea-oceania'
  | 'south-asia'
  | 'mena-africa';

export interface MacroRegionMeta {
  id: MacroRegionPackId;
  label: string;
  shortLabel: string;
  countries: string[];
}

export const MACRO_REGIONS: ReadonlyArray<MacroRegionMeta> = [
  {
    id: 'east-asia',
    label: 'East Asia',
    shortLabel: 'East Asia',
    countries: ['JP', 'KR', 'TW', 'HK', 'MO', 'CN', 'MN'],
  },
  {
    id: 'north-america',
    label: 'North America',
    shortLabel: 'N. America',
    countries: ['US', 'CA', 'GL', 'BM'],
  },
  {
    id: 'west-central-eu',
    label: 'Western & Central Europe',
    shortLabel: 'W/C Europe',
    countries: [
      'FR', 'DE', 'GB', 'IE', 'ES', 'PT', 'IT', 'CH', 'AT', 'NL', 'BE', 'LU',
      'DK', 'NO', 'SE', 'FI', 'IS', 'AD', 'MC', 'LI', 'SM', 'VA', 'MT', 'GI', 'FO', 'AX',
    ],
  },
  {
    id: 'east-eu-cis',
    label: 'Eastern Europe, Balkans & CIS',
    shortLabel: 'E. Europe / CIS',
    countries: [
      'PL', 'CZ', 'SK', 'HU', 'RO', 'BG', 'GR', 'HR', 'SI', 'RS', 'BA', 'ME',
      'MK', 'AL', 'XK', 'EE', 'LV', 'LT', 'UA', 'BY', 'MD', 'RU', 'GE', 'AM',
      'AZ', 'KZ', 'KG', 'UZ', 'TM', 'TJ', 'CY',
    ],
  },
  {
    id: 'latam',
    label: 'Latin America & Caribbean',
    shortLabel: 'LatAm',
    countries: [
      'MX', 'GT', 'BZ', 'HN', 'SV', 'NI', 'CR', 'PA', 'CU', 'JM', 'HT', 'DO',
      'PR', 'TT', 'BB', 'BS', 'BR', 'AR', 'CL', 'CO', 'PE', 'EC', 'BO', 'UY',
      'PY', 'VE', 'GY', 'SR', 'GF',
    ],
  },
  {
    id: 'sea-oceania',
    label: 'SE Asia & Oceania',
    shortLabel: 'SEA & Oceania',
    countries: [
      'TH', 'VN', 'ID', 'MY', 'PH', 'SG', 'KH', 'LA', 'MM', 'BN', 'TL', 'AU',
      'NZ', 'PG', 'FJ', 'WS', 'TO', 'GU', 'AS', 'MP', 'PF', 'NC',
    ],
  },
  {
    id: 'south-asia',
    label: 'South Asia',
    shortLabel: 'South Asia',
    countries: ['IN', 'LK', 'BD', 'NP', 'BT', 'PK', 'MV', 'AF'],
  },
  {
    id: 'mena-africa',
    label: 'MENA & Africa',
    shortLabel: 'MENA & Africa',
    countries: [
      'TR', 'IL', 'PS', 'JO', 'AE', 'SA', 'QA', 'OM', 'KW', 'BH', 'YE', 'LB',
      'SY', 'IQ', 'IR', 'MA', 'TN', 'DZ', 'LY', 'EG', 'SD', 'SS', 'ET', 'ER',
      'DJ', 'SO', 'KE', 'UG', 'TZ', 'RW', 'BI', 'NG', 'GH', 'SN', 'CI', 'CM',
      'ML', 'BF', 'NE', 'TD', 'GM', 'GN', 'SL', 'LR', 'TG', 'BJ', 'GA', 'CG',
      'CD', 'AO', 'ZM', 'ZW', 'MW', 'MZ', 'BW', 'NA', 'ZA', 'SZ', 'LS', 'MG',
      'MU', 'RE', 'CV', 'ST',
    ],
  },
];

const PACK_BY_COUNTRY = new Map<string, MacroRegionPackId>();
for (const region of MACRO_REGIONS) {
  for (const code of region.countries) {
    PACK_BY_COUNTRY.set(code.toUpperCase(), region.id);
  }
}

export function getMacroRegionForCountry(countryCode?: string | null): MacroRegionPackId | null {
  if (!countryCode) return null;
  return PACK_BY_COUNTRY.get(countryCode.trim().toUpperCase()) ?? null;
}

export function getMacroRegionMeta(packId: MacroRegionPackId): MacroRegionMeta {
  return MACRO_REGIONS.find((m) => m.id === packId) ?? MACRO_REGIONS[0];
}
