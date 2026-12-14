// Carry user-entered names across Stop-time speaker renumbering. Store-supplied names yield
// to the fresh final pass because both derive from the same evidence source.

export type Assignment = { seq: number; speakerId: string; speakerLabel: string };
export type LabelledLine = { seq?: number; speakerId?: string };

// Map user-entered names onto newly numbered speakers. `userNameOf` must exclude
// store-supplied names.
export function carryUserLabels(
  assignments: Assignment[],
  lines: LabelledLine[],
  userNameOf: (speakerId: string) => string | undefined
): Map<string, string> {
  const bySeq = new Map<number, Assignment>();
  for (const assignment of assignments) {
    bySeq.set(assignment.seq, assignment);
  }
  // Tallied rather than taken from the first line: a re-cluster can split one old speaker
  // across two new ones and merge two into one, so "which name did most of this speaker's
  // lines carry" is the only question with a stable answer.
  const votes = new Map<string, Map<string, number>>();
  for (const line of lines) {
    if (line.seq === undefined || !line.speakerId) {
      continue;
    }
    const assignment = bySeq.get(line.seq);
    const name = userNameOf(line.speakerId);
    if (!assignment || !name) {
      continue;
    }
    const perName = votes.get(assignment.speakerId) ?? new Map<string, number>();
    perName.set(name, (perName.get(name) ?? 0) + 1);
    votes.set(assignment.speakerId, perName);
  }
  const out = new Map<string, string>();
  for (const [speakerId, perName] of votes) {
    let best: string | undefined;
    let bestCount = 0;
    for (const [name, count] of perName) {
      if (count > bestCount) {
        bestCount = count;
        best = name;
      }
    }
    if (best !== undefined) {
      out.set(speakerId, best);
    }
  }
  return out;
}
