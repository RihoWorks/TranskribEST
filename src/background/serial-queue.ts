// Runs async jobs one at a time, in the order they were queued. For state that is read,
// changed and written back across awaits: two such jobs interleaved each start from the
// same old copy, and the later write drops the earlier one's change.
export class SerialQueue {
  private tail: Promise<unknown> = Promise.resolve();

  run<T>(job: () => Promise<T>): Promise<T> {
    const result = this.tail.then(job, job);
    // A failed job fails its own caller, not the jobs queued after it.
    this.tail = result.catch(() => undefined);
    return result;
  }
}
