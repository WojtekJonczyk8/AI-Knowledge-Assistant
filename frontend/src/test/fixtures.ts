// The recorded streams in stage7/fixtures/, shared by the frontend tests and the backend tests.
export interface Fixture {
  name: string;
  events: { event: string; data: unknown }[];
  documents?: unknown[];
}

const files = import.meta.glob<Fixture>("../../../stage7/fixtures/*.json", { eager: true, import: "default" });
export const fixtures: Record<string, Fixture> = Object.fromEntries(Object.values(files).map((f) => [f.name, f]));
export const STREAMS = ["answer", "abstain", "hedged_non_answer", "weak_match_ui", "error_midstream"];
