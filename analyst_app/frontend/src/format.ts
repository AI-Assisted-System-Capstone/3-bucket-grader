// Display-only formatting. The stored values (used for filters and links) are
// never changed; these only make names read properly on screen.

const ACRONYMS = new Set([
  "ADC", "BMP", "BP", "CBC", "CT", "ED", "EHR", "ENT", "GI", "GYN", "HVI", "ICU",
  "ID", "INR", "IV", "LIS", "MAR", "MFM", "MG", "MICU", "MRI", "NCCU", "NICU",
  "NPO", "OB", "OR", "PACU", "PCA", "PCU", "PICU", "POC", "PSCI", "QC", "RN",
  "SICU", "SIMCU", "MIMCU", "PIMCU", "STAT", "UTI",
]);

function fixWord(word: string) {
  const bare = word.replace(/[^A-Za-z]/g, "");
  return ACRONYMS.has(bare.toUpperCase()) ? word.toUpperCase() : word;
}

/** "potassium phosphate" -> "Potassium phosphate". */
export function drugName(name: string) {
  return name ? name[0].toUpperCase() + name.slice(1) : name;
}

/** All-capitals names ("PED GASTROENTEROLOGY") in normal case, keeping
 * abbreviations: "Ped Gastroenterology", "OB GYN". Mixed-case names are
 * left as written. */
export function properName(name: string | null | undefined) {
  if (!name) return name || "";
  if (name !== name.toUpperCase() || !/[A-Z]{4}/.test(name)) return name;
  return name
    .toLowerCase()
    .split(/(\s+|\/|-)/)
    .map((w) => {
      const fixed = fixWord(w);
      if (fixed !== w) return fixed;
      return /^(and|of|the|for|in)$/.test(w) ? w : w.charAt(0).toUpperCase() + w.slice(1);
    })
    .join("");
}

/** Theme names: first letter capital, abbreviations in capitals
 * ("Iv site, line" -> "IV site, line"). */
export function themeName(name: string) {
  const fixed = name
    .split(/(\s+|,|\/)/)
    .map(fixWord)
    .join("");
  return fixed ? fixed[0].toUpperCase() + fixed.slice(1) : fixed;
}
