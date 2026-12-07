// Every chat surface remounts its message list on conversation changes. Keep the scroll
// position and follow state in memory so they survive those remounts.
export const scrollMemory = new Map<
  string,
  { scrollTop: number; atBottom: boolean; followPending: boolean; transcriptRevision: number }
>()
