// One vocabulary for every page. Grade wording follows the PSRS scale in the
// sponsor's data ("E-Harm-Temp (treated/intervened)" etc.).
export const GRADE_NAMES: Record<string, string> = {
  A: "Unsafe condition",
  B1: "Near miss, caught by chance",
  B2: "Near miss, caught on purpose",
  C: "Reached patient, no harm",
  D: "No harm, needed intervention",
  E: "Temporary harm, treated",
  F: "Temporary harm, longer hospital stay",
  G: "Permanent harm",
  H: "Near death",
  I: "Death",
};
export const gradeText = (g?: string | null) =>
  g ? `${g} – ${GRADE_NAMES[g] || "Unknown grade"}` : "Not graded";
export const HARM_GRADES = ["E", "F", "G", "H", "I"];

export const TIER_NAMES: Record<string, string> = {
  immediate: "Review first",
  secondary: "Review next",
  routine: "Routine",
  unscored: "Not scored yet",
};
export const TIER_HELP: Record<string, string> = {
  immediate:
    "Harm is possible: the AI's harm score passed the review cutoff (set to catch 95% of harmed patients), or the report mentions a death or cardiac arrest.",
  secondary:
    "Suggested grade D or higher, but the harm estimate is below the review cutoff and no death or arrest is mentioned.",
  routine: "Suggested grade C or below and below the review cutoff.",
  unscored: "The AI has not finished with this report.",
};

export const EVENT_TYPES: [string, string][] = [
  ["ADR", "Adverse drug reaction"],
  ["C", "Care complication"],
  ["E", "General / laboratory / documentation"],
  ["EQ", "Equipment / product"],
  ["FALL", "Fall"],
  ["I", "Security / violence / administration"],
  ["ME", "Medication error"],
  ["O", "Outcome"],
  ["SH", "Self-harm"],
  ["SI", "Skin integrity"],
  ["T", "Transfusion / blood product"],
];
export const eventTypeName = (code: string) =>
  EVENT_TYPES.find(([c]) => c === code)?.[1] || code;

export const TREND_WORDS: Record<string, string> = {
  emerging: "Rising fast",
  watch: "Rising",
  stable: "Steady",
};
